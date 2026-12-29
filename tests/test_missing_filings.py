"""Filings CourtListener lists without a description. All data is local and no API is called."""

import json
import os
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import Mock, patch

from scripts import briefs, evidence, summarize
from scripts import update_dockets as poll
from scripts.case_intelligence import refresh_case_intelligence
from scripts.case_transfers import verified_transfers
from scripts.db import records
from scripts.validate_tracker_data import validate_cases

TODAY = "2026-12-30"


def listed(number, title="Motion to Dismiss", date="2026-10-01", description="", **extra):
    """A docket entry as CourtListener returns it."""
    return {"id": 480000000 + (number or 1), "entry_number": number, "date_filed": date, "description": description,
            "recap_documents": [{"attachment_number": 1, "description": "Exhibit A"},
                                {"attachment_number": None, "description": title}], **extra}


def stored(number, raw, date="2026-10-01", **extra):
    return {"entry_number": str(number), "date": date, "raw_text": raw, **extra}


def case(*entries, docket="900", **extra):
    return {"id": f"case-{docket}", "name": f"Example {docket} v. Acme", "court": "District court",
            "docket_number": f"1:25-cv-00{docket}", "status": "active", "courtlistener_docket_id": docket,
            "date_filed": "2025-10-01", "docket_last_checked": "2026-12-28",
            "docket_entries": list(entries), **extra}


def page(*results, next_url=None):
    return {"results": list(results), "next": next_url}


class PollingHarness(unittest.TestCase):
    def poll(self, cases, pages, last_run=None, summarize_too=False, **env):
        """Run one docket pass against canned pages and return the saved files."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = {"CASES_PATH": root / "cases.json", "UPDATES_PATH": root / "updates.json",
                     "LAST_RUN_PATH": root / "last_run.json"}
            paths["CASES_PATH"].write_text(json.dumps(cases))
            paths["LAST_RUN_PATH"].write_text(json.dumps(last_run or {}))
            self.client = Mock()
            self.client.get_json.side_effect = pages
            now = datetime.fromisoformat(TODAY).replace(tzinfo=timezone.utc)
            with (patch.multiple(poll, **paths), patch.multiple(summarize, **paths),
                  patch.dict(os.environ, {"COURTLISTENER_API_KEY": "test", "ANTHROPIC_API_KEY": "", **env}),
                  patch.object(poll, "utc_now", return_value=now), patch.object(summarize, "utc_now", return_value=now),
                  patch.object(summarize, "Anthropic") as model,
                  patch.object(poll, "CourtListenerClient", return_value=self.client)):
                poll.main()
                if summarize_too:
                    summarize.main()
                    model.assert_not_called()
            return tuple(json.loads(p.read_text()) for p in paths.values())

    def params(self, call=0):
        return self.client.get_json.call_args_list[call].kwargs["params"]


DONE = {"docket_full_reread_queued": "2026-12-29"}


class TitleOnlyStorage(PollingHarness):
    def test_only_the_main_document_of_a_numbered_entry_supplies_a_title(self):
        self.assertEqual(poll.publishable_text(listed(4)), ("Motion to Dismiss", True))
        self.assertEqual(poll.publishable_text(listed(4, description="MOTION by Acme")), ("MOTION by Acme", False))
        receipt = "***DOCUMENT MAILED 18 Order placed in U.S. Mail to an address."
        for skipped in (listed(None), listed(4, title=""), listed(4, title=receipt), listed(4, description=receipt),
                        {"entry_number": 4}, {"entry_number": 4, "recap_documents": [{"description": "Unlabeled"}]},
                        {"entry_number": 4, "recap_documents": [{"attachment_number": 2, "description": "Exhibit B"}]}):
            self.assertEqual(poll.publishable_text(skipped), ("", False), skipped)

    def test_title_is_stored_and_published_without_the_model(self):
        cases, updates, last_run = self.poll([case()], [page(listed(4))], DONE, summarize_too=True)
        entry = cases[0]["docket_entries"][0]
        self.assertEqual((entry["raw_text"], entry["title_only"], entry["added"]), ("Motion to Dismiss", True, TODAY))
        self.assertEqual(entry["summary"], "CourtListener lists this filing as “Motion to Dismiss”.")
        self.assertEqual(updates[0]["summary"], entry["summary"])
        self.assertEqual(last_run["entries_updated"], 1)
        self.assertEqual([], validate_cases(cases))

    def test_description_replaces_the_title_and_summary_is_redone(self):
        before = stored(4, "Notice", title_only=True, added="2026-12-20", summary="old", significance="minor_update",
                        summary_method="excerpt")
        text = "NOTICE of Appearance by Jane Doe."
        update = {"case_id": "case-900", "entry_number": "4", "entry_date": "2026-10-01", "summary": "old"}
        cases, updates, last_run = self.poll([case(before)], [page(listed(4, description=text))], DONE)
        entry = cases[0]["docket_entries"][0]
        self.assertEqual(entry, {**stored(4, text), "summary": None, "significance": None, "added": TODAY})
        self.assertEqual((len(cases[0]["docket_entries"]), updates, last_run["entries_updated"]), (1, [], 1))
        with patch.object(summarize, "Anthropic"):
            entry.update(summarize.fallback_summary(entry))
        briefs.refresh_history(cases, [update])
        self.assertIn("Jane Doe", update["summary"])

    def test_known_entries_are_not_rewritten_by_a_title(self):
        entries = [stored(4, "Notice", title_only=True, summary="kept"), stored(5, "ORDER one.", summary="kept")]
        cases, _, _ = self.poll([case(*entries)], [page(listed(4, "Other"), listed(5, description="ORDER two."))], DONE)
        self.assertEqual(cases[0]["docket_entries"], entries)

    def test_reread_does_not_duplicate_or_store_unpublishable_entries(self):
        unnumbered = stored(480000007, "ORDER of the court.", unnumbered=True, summary="kept")
        found = page(listed(7, description="ORDER of the court."), listed(8, date=None),
                     listed(9), listed(9, description="ORDER nine."))
        cases, _, _ = self.poll([case(unnumbered)], [found], DONE)
        self.assertEqual([e["raw_text"] for e in cases[0]["docket_entries"]], ["ORDER of the court.", "ORDER nine."])
        self.assertNotIn("title_only", cases[0]["docket_entries"][1])

    def test_replacements_count_toward_the_summary_cap(self):
        titles = [stored(n, "Notice", title_only=True) for n in (1, 2)]
        found = page(*(listed(n, description=f"ORDER {n}.") for n in (1, 2)))
        cases, _, last_run = self.poll([case(*titles)], [found], DONE, MAX_SUMMARIES_PER_RUN="1")
        self.assertEqual(sum(bool(e.get("title_only")) for e in cases[0]["docket_entries"]), 1)
        self.assertTrue(cases[0]["docket_backlog"])
        self.assertTrue(last_run["docket_entry_cap_reached"])


class FullReread(PollingHarness):
    def test_every_existing_case_is_queued_once_and_read_without_a_date_filter(self):
        closed = case(docket="901", status="resolved")
        cases, _, last_run = self.poll([case(), closed], [page(), page()])
        self.assertEqual(self.client.get_json.call_count, 2)
        for call in (0, 1):
            self.assertNotIn("date_filed__gte", self.params(call))
        self.assertFalse(any(poll.FULL_REREAD in c for c in cases))
        self.assertEqual((last_run["docket_full_reread_queued"], last_run["docket_full_rereads_remaining"]), (TODAY, 0))
        self.poll(cases, [page()], last_run)
        self.assertEqual(self.client.get_json.call_count, 1)
        self.assertEqual(self.params()["date_filed__gte"], "2026-12-16")

    def test_flag_survives_until_every_page_is_read(self):
        limited = poll.RateLimitExceeded("quota")
        first = page(listed(9, description="ORDER nine."), next_url="/page2")
        cases, _, last_run = self.poll([case()], [first, limited])
        self.assertTrue(cases[0][poll.FULL_REREAD])
        self.assertEqual(last_run["docket_full_rereads_remaining"], 1)
        self.assertEqual(cases[0]["docket_last_checked"], "2026-12-28")
        cases, _, last_run = self.poll(cases, [first, page(listed(1, description="ORDER one."))], last_run)
        self.assertNotIn("date_filed__gte", self.params())
        self.assertNotIn(poll.FULL_REREAD, cases[0])
        self.assertEqual([e["entry_number"] for e in cases[0]["docket_entries"]], ["9", "1"])

    def test_flag_survives_the_summary_cap(self):
        found = page(*(listed(n, description=f"ORDER {n}.") for n in (3, 2, 1)))
        cases, _, last_run = self.poll([case()], [found], MAX_SUMMARIES_PER_RUN="2")
        self.assertTrue(cases[0][poll.FULL_REREAD])
        self.assertTrue(last_run["docket_entry_cap_reached"])

    def test_most_recently_active_first_without_starving_new_cases(self):
        def queued(docket, date):
            return case(stored(1, "ORDER", date), docket=docket, docket_full_reread=True)
        cases = [case(docket="1", docket_last_checked="2026-12-01"), queued("2", "2026-03-01"),
                 queued("3", "2026-12-20"), queued("4", "2026-08-01"), case(docket="5", docket_last_checked=None)]
        for limit, expected in ((0, "53421"), (3, "534")):
            batch = poll.daily_batch(cases, set(), limit, "2026-12-01")
            self.assertEqual("".join(c["courtlistener_docket_id"] for c in batch), expected)


class TitleOnlyEvidence(unittest.TestCase):
    def test_titles_never_change_status_or_count_as_rulings(self):
        for title in ("Civil Case Terminated", "ORDER this case is stayed.", "ORDER granting motion to dismiss",
                      "Judgment", "Complaint for patent infringement"):
            with self.subTest(title=title):
                c = case(stored(1, "COMPLAINT filed by Example.", "2026-09-01"), stored(9, title, title_only=True))
                briefs.refresh_history([c], [])
                refresh_case_intelligence(c)
                self.assertEqual((c["status"], c["key_rulings"], c["brief"]["focus"]), ("active", [], "1"))
                self.assertEqual(c["docket_entries"][1]["significance"], "minor_update")
                self.assertNotEqual(records.case_row(c)["ruling_count"], 1)
                self.assertNotIn("decisive", [r["tier"] for r in records.entry_rows(c)])
                self.assertEqual([], validate_cases([c]))

    def test_titles_do_not_lift_a_stay_or_link_a_transfer(self):
        stay = stored(1, "ORDER this case is stayed.")
        self.assertEqual(briefs.replay([stay, stored(2, "Judgment", "2026-11-01", title_only=True)])[0], "stayed")
        for flag in ({}, {"title_only": True}):
            sender = {"courtlistener_docket_id": "11", "court": "District Court, D. Utah",
                      "docket_number": "2:26-cv-00016", "docket_entries": [
                          stored(3, "ORDER transferring this case to the District of Oregon.", **flag)]}
            receiver = {"courtlistener_docket_id": "12", "court": "District Court, D. Oregon",
                        "docket_number": "1:26-cv-12345", "docket_entries": [
                            stored(4, "CASE TRANSFERRED IN from the United States District Court - "
                                      "District of Utah; Case Number: 2:26-cv-00016.")]}
            self.assertEqual(bool(verified_transfers([sender, receiver])), not flag)

    def test_titles_never_reach_the_model(self):
        title = stored(5, "Motion to Dismiss", "2026-09-01", title_only=True)
        order = stored(6, "ORDER denying 5 Motion to Dismiss.")
        c = case(title, order)
        self.assertEqual(evidence.packet(c, order)["earlier"], [])
        with patch.object(summarize, "anthropic_message") as send:
            summarize.summarize_entry(Mock(), c, title)
        send.assert_not_called()

    def test_docket_with_only_titles_is_publishable_across_related_cases(self):
        title = "Report on the Filing or Determination of an Action Regarding a Patent or Trademark"
        cases = [case(stored(1, title, title_only=True), docket=str(n)) for n in range(901, 906)]
        briefs.refresh_history(cases, [])
        for c in cases:
            refresh_case_intelligence(c)
        self.assertEqual([], validate_cases(cases))


class LateFilings(unittest.TestCase):
    def setUp(self):
        self.order = stored(6, "ORDER denying 5 Motion to Dismiss.")
        self.last = stored(9, "NOTICE of Appearance", "2026-11-20")
        self.note = {"through": "2026-11-20", "digest": evidence.fingerprint([self.order, self.last]), "focus": "6",
                     "refs": ["6"], "stage": "significant_ruling", "label": "Reviewed order",
                     "development": "The court denied dismissal.", "effect": "Effect.", "limit": "Limits."}

    def brief(self, *late):
        with patch.dict(briefs.NOTES, {"900": self.note}):
            return briefs.build(case(self.order, self.last, *late))[0]

    def test_earlier_routine_or_title_only_additions_keep_the_review(self):
        for late in (stored(1, "COMPLAINT filed by Example.", "2026-09-01", added=TODAY),
                     stored(7, "Answer", "2026-10-20", title_only=True, added=TODAY),
                     stored(8, "NOTICE of Appearance", "2026-10-21", added=TODAY)):
            brief = self.brief(late)
            self.assertEqual((brief["label"], brief["focus"]), ("Reviewed order", "6"))
            self.assertNotIn("background", brief)

    def test_later_substantive_addition_is_a_newer_development(self):
        for date in ("2026-10-01", "2026-10-20"):
            brief = self.brief(stored(7, "ANSWER filed by Acme.", date, added=TODAY))
            self.assertEqual((brief["label"], brief["focus"]), ("Answer filed", "7"))
            self.assertEqual(brief["background"]["text"], "The court denied dismissal.")

    def test_late_closure_ends_a_reviewed_stay(self):
        self.note.update(stage="stayed", label="Stay ordered")
        c = case(self.order, self.last, stored(4, "Civil Case Terminated.", added=TODAY))
        with patch.dict(briefs.NOTES, {"900": self.note}):
            briefs.refresh_history([c], [])
            refresh_case_intelligence(c)
            self.assertEqual((c["status"], c["brief"]["stage"], c["brief"]["focus"]), ("resolved", "resolved", "6"))
            self.assertEqual([], validate_cases([c]))

    def test_unreviewed_change_without_a_later_date_still_invalidates(self):
        self.assertNotIn("background", self.brief(stored(7, "ANSWER filed by Acme.", "2026-10-20")))
        self.note["reviewed"] = "2027-01-15"
        self.assertNotIn("background", self.brief(stored(7, "ANSWER filed by Acme.", "2026-10-20", added=TODAY)))

    def closure(self, added, *later):
        return case(stored(4, "Civil Case Terminated.", "2026-06-01", **({"added": added} if added else {})), *later)

    def test_old_closure_found_late_does_not_resolve_a_docket_with_later_filings(self):
        for later in (stored(5, "ANSWER filed by Acme.", "2026-06-16"),
                      stored(5, "Answer", "2026-06-16", title_only=True)):
            c = self.closure(TODAY, later)
            briefs.refresh_history([c], [])
            refresh_case_intelligence(c)
            self.assertEqual(c["status"], "active")
            self.assertNotIn(c["brief"]["stage"], {"resolved"})
            self.assertEqual([], validate_cases([c]))
        self.assertEqual(briefs.build(c)[0]["label"], "Closure recorded, later activity")

    def test_other_closures_still_resolve(self):
        answer = stored(5, "ANSWER filed by Acme.", "2026-06-16")
        for c in (self.closure(TODAY), self.closure(TODAY, stored(5, "ANSWER filed by Acme.", "2026-06-15")),
                  self.closure(TODAY, stored(5, "NOTICE of Appearance", "2026-07-16")),
                  self.closure(None, answer), self.closure("2026-06-02", answer)):
            self.assertEqual(briefs.build(c)[1], "resolved")


if __name__ == "__main__":
    unittest.main()
