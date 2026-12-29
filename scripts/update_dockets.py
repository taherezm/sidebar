#!/usr/bin/env python3
"""Pull new docket entries for active AI/IP cases."""

from __future__ import annotations

import html
import json
import os
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

try:
    from scripts.cl_client import CourtListenerClient, RateLimitExceeded
except ImportError:  # pragma: no cover - direct script execution
    from cl_client import CourtListenerClient, RateLimitExceeded  # type: ignore


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
CASES_PATH = DATA_DIR / "cases.json"
UPDATES_PATH = DATA_DIR / "updates.json"
LAST_RUN_PATH = DATA_DIR / "last_run.json"
COURTLISTENER_BASE = "https://www.courtlistener.com"
DOCKET_ENTRIES_URL = f"{COURTLISTENER_BASE}/api/rest/v4/docket-entries/"
COURTLISTENER_SEARCH_URL = f"{COURTLISTENER_BASE}/api/rest/v4/search/"
DEFAULT_MAX_SUMMARIES_PER_RUN = 100
# Descriptions often reach CourtListener days after the filing itself.
DOCKET_REFETCH_OVERLAP_DAYS = 14
# Set on a case until its whole docket has been read again without a date filter.
FULL_REREAD = "docket_full_reread"
# Records in last_run.json that the one-time backfill has been queued.
FULL_REREAD_QUEUED = "docket_full_reread_queued"
MAILING_RECEIPT = re.compile(r"^\**document mailed\b.*\bplaced in U\.S\. mail\b", re.I)
CHANGE_DETECTION_CHUNK_SIZE = 20

def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except json.JSONDecodeError:
        return default


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    tmp.replace(path)


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        value = " ".join(clean_text(item) for item in value)
    elif isinstance(value, dict):
        value = " ".join(clean_text(item) for item in value.values())
    text = html.unescape(str(value))
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def max_summaries_per_run() -> int:
    value = (os.environ.get("MAX_SUMMARIES_PER_RUN") or "").strip()
    if not value:
        return DEFAULT_MAX_SUMMARIES_PER_RUN
    try:
        parsed = int(value)
    except ValueError:
        print(
            f"Warning: invalid MAX_SUMMARIES_PER_RUN={value!r}; "
            f"using {DEFAULT_MAX_SUMMARIES_PER_RUN}."
        )
        return DEFAULT_MAX_SUMMARIES_PER_RUN
    if parsed < 1:
        print(
            f"Warning: MAX_SUMMARIES_PER_RUN must be positive; "
            f"using {DEFAULT_MAX_SUMMARIES_PER_RUN}."
        )
        return DEFAULT_MAX_SUMMARIES_PER_RUN
    return parsed


def first_value(data: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        value = data.get(key)
        if value not in (None, "", []):
            return value
    return ""


def normalize_entry_number(entry: dict[str, Any]) -> str:
    value = first_value(entry, ("entry_number", "entryNumber", "number", "id"))
    return clean_text(value)


def entry_date(entry: dict[str, Any]) -> str:
    return clean_text(first_value(entry, ("date_filed", "dateFiled", "date_entered", "dateEntered", "date")))


def is_numbered(entry: dict[str, Any]) -> bool:
    return bool(first_value(entry, ("entry_number", "entryNumber", "number")))


def entry_description(entry: dict[str, Any]) -> str:
    return clean_text(first_value(entry, ("description", "entry_text", "entryText", "text", "short_description")))


def entry_text(entry: dict[str, Any]) -> str:
    raw = entry_description(entry)
    # Mailing receipts repeat earlier events and can include home addresses.
    return "" if MAILING_RECEIPT.match(raw) else raw


def main_document_title(entry: dict[str, Any]) -> str:
    """Title of the filing itself. An attachment's title describes a different document."""
    documents = entry.get("recap_documents")
    for document in documents if isinstance(documents, list) else []:
        if isinstance(document, dict) and document.get("attachment_number", "") is None:
            title = clean_text(document.get("description"))
            if title:
                return "" if MAILING_RECEIPT.match(title) else title
    return ""


def publishable_text(entry: dict[str, Any]) -> tuple[str, bool]:
    """Return (text, title_only). Empty text means the entry is not stored."""
    if entry_description(entry):
        return entry_text(entry), False
    title = main_document_title(entry) if is_numbered(entry) else ""
    return title, bool(title)


def fetch_new_entries(
    client: CourtListenerClient,
    docket_id: str,
    since_date: str,
    existing_numbers: set[str],
    budget: int,
    title_only_numbers: set[str] | frozenset[str] = frozenset(),
) -> tuple[list[dict[str, Any]], bool, bool]:
    """Fetch publishable docket entries newer than since_date that are not yet tracked.

    Also returns tracked entries listed in `title_only_numbers` once they have
    a real description.

    Returns (entries, fully_fetched, rate_limited). Pagination stops once
    `budget` entries are collected so one backlogged docket cannot consume
    the whole run's API quota; the case checkpoint must not advance unless
    fully_fetched is True.
    """
    params: dict[str, Any] | None = {
        "docket": docket_id,
        "order_by": "-entry_number",
        "page_size": 50,
    }
    if since_date:
        params["date_filed__gte"] = since_date
    found: dict[str, dict[str, Any]] = {}
    next_url = DOCKET_ENTRIES_URL
    seen_urls: set[str] = set()
    while next_url:
        if next_url in seen_urls:
            raise ValueError("CourtListener returned a repeated page")
        seen_urls.add(next_url)
        try:
            data = client.get_json(next_url, params=params)
        except RateLimitExceeded as exc:
            print(f"Warning: stopped docket update after CourtListener rate limit: {docket_id} ({exc})")
            return list(found.values()), False, True
        results = data.get("results")
        if not isinstance(results, list):
            raise ValueError("CourtListener docket response is missing results")
        if results:
            for item in results:
                if not isinstance(item, dict):
                    continue
                number = normalize_entry_number(item)
                text, title_only = publishable_text(item)
                if not number or not text:
                    continue
                if number in found:
                    # The same number can be listed twice. Prefer the one with a description.
                    if not title_only and publishable_text(found[number])[1]:
                        found[number] = item
                    continue
                if number in existing_numbers:
                    if title_only or number not in title_only_numbers:
                        continue
                elif clean_text(item.get("id")) in existing_numbers:
                    # Stored under its CourtListener ID before the court numbered it.
                    continue
                elif not parse_iso_date(entry_date(item)):
                    # Entries are ordered and validated by date, so this one cannot be published.
                    print(f"Warning: skipped entry {number} on docket {docket_id}: no filing date.")
                    continue
                if len(found) >= budget:
                    return list(found.values()), False, False
                found[number] = item
        next_value = clean_text(data.get("next"))
        if next_value.startswith("/"):
            next_url = f"{COURTLISTENER_BASE}{next_value}"
        else:
            next_url = next_value
        params = None
    return list(found.values()), True, False


def recent_docket_ids(client: CourtListenerClient, cases: list[dict[str, Any]], today: date) -> set[str]:
    """Use indexed RECAP activity only for priority. Never advance a checkpoint here."""
    ids = [str(case["courtlistener_docket_id"]) for case in cases]
    result = set()
    floor = (today - timedelta(days=1)).isoformat()
    # Type r groups documents by docket. Take only one page per group to
    # leave room in the shared budget for direct reads and new-case discovery.
    for start in range(0, len(ids), CHANGE_DETECTION_CHUNK_SIZE):
        chunk = ids[start:start + CHANGE_DETECTION_CHUNK_SIZE]
        params = {"type": "r", "page_size": 20,
                  "q": f"docket_id:({' OR '.join(chunk)}) AND entry_date_filed:[{floor} TO *]"}
        try:
            data = client.get_json(COURTLISTENER_SEARCH_URL, params=params)
        except RateLimitExceeded:
            raise
        except Exception as exc:
            print(f"Warning: recent activity lookup unavailable ({type(exc).__name__}). Using direct polling.")
            break
        rows = data.get("results") if isinstance(data, dict) else None
        if not isinstance(rows, list):
            print("Warning: unexpected activity lookup response. Using direct polling.")
            break
        for row in rows:
            if isinstance(row, dict):
                docket_id = clean_text(first_value(row, ("docket_id", "docketId", "docket")))
                if docket_id in chunk:
                    result.add(docket_id)
    return result


def last_activity(case: dict[str, Any]) -> str:
    dates = [clean_text(e.get("date")) for e in case.get("docket_entries") or [] if isinstance(e, dict)]
    return max([*dates, clean_text(case.get("date_filed"))])


def polling_order(cases, since):
    """Cases never read, then queued rereads by latest activity, then the oldest checkpoints."""
    queued = [c for c in cases if c.get(FULL_REREAD)]
    others = sorted((c for c in cases if not c.get(FULL_REREAD)), key=lambda c: case_since_date(c, since))
    unread = [c for c in others if not parse_iso_date(c.get("docket_last_checked"))]
    checked = [c for c in others if parse_iso_date(c.get("docket_last_checked"))]
    return unread + sorted(queued, key=last_activity, reverse=True) + checked


def daily_batch(cases, recent, limit, since):
    """Give at most half the batch to new activity so quiet dockets still get read."""
    order = polling_order(cases, since)
    if not limit or len(order) <= limit:
        return order
    priority = [c for c in order if c.get("docket_backlog") or str(c["courtlistener_docket_id"]) in recent]
    first = priority[:limit // 2]
    selected = {str(c["courtlistener_docket_id"]) for c in first}
    rest = [c for c in order if str(c["courtlistener_docket_id"]) not in selected]
    return (first + rest)[:limit]


def last_run_date(last_run: dict[str, Any]) -> str:
    value = clean_text(last_run.get("docket_last_run_date")) or clean_text(last_run.get("last_run_date"))
    if value:
        return value
    return (utc_now().date() - timedelta(days=5)).isoformat()


def parse_iso_date(value: Any) -> date | None:
    try:
        return datetime.strptime(clean_text(value), "%Y-%m-%d").date()
    except ValueError:
        return None


def case_since_date(case: dict[str, Any], global_since: str) -> str:
    if case.get(FULL_REREAD):
        return ""
    checked = parse_iso_date(case.get("docket_last_checked"))
    if checked:
        return (checked - timedelta(days=DOCKET_REFETCH_OVERLAP_DAYS)).isoformat()
    if case.get("docket_backlog"):
        # A partial first read has no safe lower bound. Transferred entries
        # can predate the receiving court's filing date.
        return ""
    entries = [entry for entry in case.get("docket_entries", []) if isinstance(entry, dict)]
    if entries:
        return global_since
    return clean_text(case.get("date_filed")) or global_since


def seed_missing_case_checkpoints(cases: list[dict[str, Any]], since: str) -> None:
    for case in cases:
        if (not case.get("docket_backlog") and not parse_iso_date(case.get("docket_last_checked"))
                and case.get("docket_entries")):
            case["docket_last_checked"] = since


def queue_full_reread(cases: list[dict[str, Any]], last_run: dict[str, Any], today: str) -> None:
    """Once only, flag every existing docket so filings skipped in the past are found."""
    if last_run.get(FULL_REREAD_QUEUED):
        return
    for case in cases:
        if clean_text(case.get("courtlistener_docket_id")):
            case[FULL_REREAD] = True
    last_run[FULL_REREAD_QUEUED] = today


def add_description(entry: dict[str, Any], text: str, today: str) -> None:
    """Replace a stored title with the real description and queue a new summary."""
    entry.update(raw_text=text, summary=None, significance=None, added=today)
    for field in ("title_only", "summary_method", "sources"):
        entry.pop(field, None)


def main() -> None:
    load_dotenv()
    cases = load_json(CASES_PATH, [])
    updates = load_json(UPDATES_PATH, [])
    last_run = load_json(LAST_RUN_PATH, {})

    if not isinstance(cases, list):
        cases = []
    if not isinstance(updates, list):
        updates = []
    if not isinstance(last_run, dict):
        last_run = {}

    today = utc_now().date().isoformat()
    queue_full_reread(cases, last_run, today)
    pollable_cases = [
        case
        for case in cases
        if (case.get("status") != "resolved" or case.get("docket_backlog") or case.get(FULL_REREAD))
        and clean_text(case.get("courtlistener_docket_id"))
    ]
    last_run["docket_rotation_remaining"] = 0
    last_run["dockets_checked"] = 0
    last_run["docket_full_rereads_remaining"] = 0
    if not pollable_cases:
        last_run["entries_updated"] = 0
        last_run["docket_update_complete"] = True
        last_run["docket_entry_cap_reached"] = False
        last_run["summaries_deferred"] = 0
        last_run["max_summaries_per_run"] = max_summaries_per_run()
        write_json(LAST_RUN_PATH, last_run)
        print("Updated 0 entries across 0 cases.")
        return

    api_key = (os.environ.get("COURTLISTENER_API_KEY") or "").strip()
    if not api_key:
        raise SystemExit("Missing required environment variable: COURTLISTENER_API_KEY")

    client = CourtListenerClient(api_key)
    since = last_run_date(last_run)
    seed_missing_case_checkpoints(pollable_cases, since)
    summary_cap = max_summaries_per_run()
    new_updates: list[dict[str, Any]] = []
    stored_count = 0
    changed_case_count = 0
    docket_update_complete = True
    courtlistener_rate_limited = False
    docket_entry_cap_reached = False
    now = utc_now().replace(microsecond=0).isoformat().replace("+00:00", "Z")

    # A rolling daily quota is shared with discovery. Even if RECAP has no
    # indexed documents for a case, it stays in the oldest-first rotation.
    limit = max(0, int(os.environ.get("MAX_DIRECT_DOCKETS") or 0))
    total = len(pollable_cases)
    recent = set()
    if limit and total > limit:
        try:
            recent = recent_docket_ids(client, pollable_cases, utc_now().date())
        except RateLimitExceeded:
            courtlistener_rate_limited = True
            docket_update_complete = False
            pollable_cases = []
    pollable_cases = daily_batch(pollable_cases, recent, limit, since)
    remaining = total - len(pollable_cases)
    if remaining:
        docket_update_complete = False
        last_run["docket_rotation_remaining"] = remaining
        print(f"Indexed activity on {len(recent)} dockets. Checking {len(pollable_cases)} of {total} directly.")

    for case in pollable_cases:
        budget = summary_cap - stored_count
        if budget <= 0:
            docket_update_complete = False
            docket_entry_cap_reached = True
            break
        docket_id = clean_text(case.get("courtlistener_docket_id"))
        existing = {
            clean_text(entry.get("entry_number")): entry
            for entry in case.get("docket_entries", [])
            if isinstance(entry, dict) and clean_text(entry.get("entry_number"))
        }
        fetched_entries, fully_fetched, rate_limited = fetch_new_entries(
            client, docket_id, case_since_date(case, since), set(existing), budget,
            {number for number, entry in existing.items() if entry.get("title_only")},
        )
        stored_count += len(fetched_entries)
        for raw_entry in fetched_entries:
            number = normalize_entry_number(raw_entry)
            raw_text, title_only = publishable_text(raw_entry)
            if number in existing:
                # Its activity record already exists and is refreshed with the new summary.
                add_description(existing[number], raw_text, today)
                continue
            new_entry = {
                "entry_number": number,
                "date": entry_date(raw_entry),
                "raw_text": raw_text,
                "summary": None,
                "significance": None,
                "added": today,
            }
            if title_only:
                new_entry["title_only"] = True
            if raw_entry.get("id"):
                new_entry["courtlistener_entry_id"] = str(raw_entry["id"])
            if not is_numbered(raw_entry):
                new_entry["unnumbered"] = True
            case.setdefault("docket_entries", []).append(new_entry)
            new_updates.append(
                {
                    "case_id": case.get("id"),
                    "case_name": case.get("name"),
                    "entry_date": new_entry["date"],
                    "summary": None,
                    "significance": None,
                    "entry_number": number,
                    "logged_at": now,
                }
            )
        if fetched_entries:
            changed_case_count += 1
        # Do not let a closure on the newest page strand older pages behind a cap.
        if fully_fetched:
            case.pop("docket_backlog", None)
            case.pop(FULL_REREAD, None)
        else:
            case["docket_backlog"] = True
        if rate_limited:
            docket_update_complete = False
            courtlistener_rate_limited = True
            break
        if fully_fetched:
            case["docket_last_checked"] = today
            last_run["dockets_checked"] += 1
        else:
            docket_update_complete = False
            docket_entry_cap_reached = True
            break

    updates = new_updates + updates
    write_json(CASES_PATH, cases)
    write_json(UPDATES_PATH, updates)

    rereads_remaining = sum(bool(case.get(FULL_REREAD)) for case in cases)
    last_run["docket_full_rereads_remaining"] = rereads_remaining
    last_run["entries_updated"] = stored_count
    last_run["docket_update_complete"] = docket_update_complete
    last_run["courtlistener_rate_limited"] = bool(last_run.get("courtlistener_rate_limited")) or courtlistener_rate_limited
    last_run["docket_entry_cap_reached"] = docket_entry_cap_reached
    last_run["summaries_deferred"] = 0
    last_run["max_summaries_per_run"] = summary_cap
    write_json(LAST_RUN_PATH, last_run)

    if docket_entry_cap_reached:
        print(
            f"Warning: summary cap reached at {summary_cap}; "
            "remaining dockets resume from their saved checkpoints on the next pass."
        )
    print(f"Completed {last_run['dockets_checked']} direct docket checks.")
    if rereads_remaining:
        print(f"{rereads_remaining} dockets are still queued for a full reread.")
    print(f"Updated {stored_count} entries across {changed_case_count} cases.")


if __name__ == "__main__":
    main()
