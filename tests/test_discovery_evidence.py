#!/usr/bin/env python3
"""Regression checks for evidence-aware AI/IP case discovery."""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import date
from pathlib import Path
from typing import Any
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import discover_cases  # noqa: E402


def recap_document(
    snippet: str,
    *,
    description: str = "Complaint",
    short_description: str = "",
    document_id: int = 1,
) -> dict[str, Any]:
    return {
        "id": document_id,
        "document_type": "PACER Document",
        "document_number": "1",
        "attachment_number": None,
        "description": description,
        "short_description": short_description,
        "snippet": snippet,
    }


def recap_result(
    docket_id: int,
    case_name: str,
    documents: list[dict[str, Any]],
    *,
    cause: str = "",
    suit_nature: str = "",
) -> dict[str, Any]:
    return {
        "docketNumber": f"1:26-cv-{docket_id % 100000:05d}",
        "docket_id": docket_id,
        "caseName": case_name,
        "court": "District Court, D. Test",
        "court_id": "testd",
        "dateFiled": "2026-07-29",
        "cause": cause,
        "suitNature": suit_nature,
        "recap_documents": documents,
        "meta": {"more_docs": False},
    }


def candidate_from(result: dict[str, Any], source: str = '"AI" "patent infringement"') -> dict[str, Any]:
    candidate = discover_cases.result_to_candidate(result, source)
    if candidate is None:
        raise AssertionError("valid RECAP fixture did not produce a discovery candidate")
    return candidate


class RecordingCourtListenerClient:
    def __init__(self, response: dict[str, Any] | None = None) -> None:
        self.response = response or {"results": [], "next": None}
        self.calls: list[tuple[str, dict[str, Any] | None]] = []

    def get_json(self, url: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self.calls.append((url, params))
        return self.response


class DiscoveryEvidenceTests(unittest.TestCase):
    def test_company_searches_use_the_same_recap_window(self) -> None:
        client = RecordingCourtListenerClient()
        discover_cases.collect_query_candidates(
            client, "2026-07-20", "2026-07-30", set(), 5, 0  # type: ignore[arg-type]
        )

        searches = [
            params for _, params in client.calls if params and params["q"].startswith("caseName:")
        ]
        self.assertEqual(len(searches), 3)
        for params in searches:
            self.assertEqual(params["type"], "r")
            self.assertEqual(params["filed_after"], "2026-07-20")
            self.assertEqual(params["filed_before"], "2026-07-30")
        for name in ('"Uncharted Labs"', '"Hugging Face"', '"Clearview AI"'):
            self.assertTrue(any(name in params["q"] for params in searches), name)

    def test_company_name_alone_does_not_establish_ai_involvement(self) -> None:
        candidate = candidate_from(
            recap_result(10001, "Author v. Anthropic PBC", [], suit_nature="820 Copyright"),
            source="caseName:Anthropic",
        )
        self.assertFalse(discover_cases.keyword_screen(candidate)["relevant"])

    def test_search_requests_recap_results_with_highlighting(self) -> None:
        client = RecordingCourtListenerClient()

        results, next_url = discover_cases.search_case_page(
            client,  # type: ignore[arg-type]
            '"machine learning" patent infringement',
            "2026-07-20",
            "2026-07-30",
        )

        self.assertEqual(results, [])
        self.assertEqual(next_url, "")
        self.assertEqual(len(client.calls), 1)
        _, params = client.calls[0]
        self.assertIsNotNone(params)
        assert params is not None
        self.assertEqual(params["type"], "r")
        self.assertEqual(params["highlight"], "on")

    def test_nested_recap_documents_are_aggregated_as_candidate_evidence(self) -> None:
        result = recap_result(
            73687886,
            "Gatekeeper Solutions, Inc. v. HornetSecurity, Inc.",
            [
                recap_document(
                    "COMPLAINT FOR PATENT INFRINGEMENT.",
                    description="Complaint",
                    document_id=10,
                ),
                recap_document(
                    "Hornetsecurity's 365 Total Protection enterprise plan includes "
                    "AI Recipient Validation and directly infringes the asserted patent.",
                    description="Complaint attachment",
                    document_id=11,
                ),
            ],
            cause="35:271 Patent Infringement",
        )

        candidate = candidate_from(result)

        self.assertIn("COMPLAINT FOR PATENT INFRINGEMENT", candidate["snippet"])
        self.assertIn("AI Recipient Validation", candidate["snippet"])

    def test_wyoming_machine_learning_patent_is_relevant(self) -> None:
        candidate = candidate_from(
            recap_result(
                73676038,
                "WYOMING TECHNOLOGY LICENSING, LLC v. BMW OF NORTH AMERICA, LLC",
                [
                    recap_document(
                        "The claim chart alleges that BMW's accused vehicle-control "
                        "apparatus uses a machine learning model and infringes the "
                        "asserted U.S. patent.",
                        description="Exhibit L - Patent Claim Chart",
                    )
                ],
                cause="35:271 Patent Infringement",
            ),
            source='"machine learning" patent infringement',
        )

        classification = discover_cases.keyword_screen(candidate)

        self.assertTrue(classification["relevant"])
        self.assertIn("patent infringement", classification["claims"])

    def test_gatekeeper_ai_recipient_validation_patent_is_relevant(self) -> None:
        candidate = candidate_from(
            recap_result(
                73687886,
                "Gatekeeper Solutions, Inc. v. HornetSecurity, Inc.",
                [
                    recap_document(
                        "COMPLAINT FOR PATENT INFRINGEMENT. Hornetsecurity manages "
                        "and provides a 365 Total Protection enterprise plan which "
                        "includes AI Recipient Validation. Hornetsecurity directly "
                        "infringes the system claims of the asserted patent."
                    )
                ],
                cause="35:271 Patent Infringement",
            )
        )

        classification = discover_cases.keyword_screen(candidate)

        self.assertTrue(classification["relevant"])
        self.assertIn("patent infringement", classification["claims"])

    def test_administrative_ai_standing_order_does_not_make_patent_case_relevant(self) -> None:
        candidate = candidate_from(
            recap_result(
                73670001,
                "Conventional Patent Owner LLC v. Device Company, Inc.",
                [
                    recap_document(
                        "Counsel must certify whether generative artificial "
                        "intelligence was used to prepare any court filing.",
                        description=(
                            "Standing Order Regarding the Use of Generative "
                            "Artificial Intelligence"
                        ),
                    )
                ],
                cause="35:271 Patent Infringement",
            ),
            source='"generative AI" patent',
        )

        classification = discover_cases.keyword_screen(candidate)

        self.assertFalse(classification["relevant"])

    def test_administrative_order_is_filtered_without_losing_substantive_ai_evidence(self) -> None:
        candidate = candidate_from(
            recap_result(
                73687886,
                "Gatekeeper Solutions, Inc. v. HornetSecurity, Inc.",
                [
                    recap_document(
                        "Counsel must disclose the use of generative AI in filings.",
                        description="Standing Order Regarding Generative AI",
                        document_id=20,
                    ),
                    recap_document(
                        "COMPLAINT FOR PATENT INFRINGEMENT. The accused email-security "
                        "product includes AI Recipient Validation and directly "
                        "infringes the asserted patent.",
                        description="Complaint",
                        document_id=21,
                    ),
                ],
                cause="35:271 Patent Infringement",
            )
        )

        classification = discover_cases.keyword_screen(candidate)

        self.assertTrue(classification["relevant"])
        self.assertIn("AI Recipient Validation", candidate["snippet"])

    def test_ai_product_liability_and_non_ip_cases_remain_irrelevant(self) -> None:
        fixtures = {
            "tiktok": recap_result(
                73678127,
                "Scholl v. TIKTOK INC.",
                [
                    recap_document(
                        "Plaintiff alleges that engagement algorithms and "
                        "industry-leading AI features harmed minor users."
                    )
                ],
                cause="28:1332 Diversity-Product Liability",
                suit_nature="Personal Injury - Product Liability",
            ),
            "novo": recap_result(
                73683342,
                "BRADLEY v. NOVO NORDISK A/S",
                [
                    recap_document(
                        "Novo allegedly used algorithms and machine learning to "
                        "optimize pharmaceutical marketing."
                    )
                ],
                cause="28:1332 Diversity-Product Liability",
                suit_nature="Personal Injury - Product Liability",
            ),
            "haley": recap_result(
                73674268,
                "Haley v. Matyjakowski",
                [
                    recap_document(
                        "Plaintiff alleges degradation of AI-assisted litigation "
                        "support tools and activity from identified IP addresses."
                    )
                ],
                cause="42:1983 Civil Rights",
                suit_nature="Civil Rights",
            ),
        }

        for label, result in fixtures.items():
            with self.subTest(case=label):
                classification = discover_cases.keyword_screen(
                    candidate_from(result, source='"artificial intelligence"')
                )
                self.assertFalse(classification["relevant"])
                self.assertEqual(classification["claims"], [])

    def test_duplicate_docket_hits_merge_distinct_evidence(self) -> None:
        first = recap_result(
            73687886,
            "Gatekeeper Solutions, Inc. v. HornetSecurity, Inc.",
            [
                recap_document(
                    "COMPLAINT FOR PATENT INFRINGEMENT.",
                    description="Complaint",
                    document_id=30,
                )
            ],
            cause="35:271 Patent Infringement",
        )
        second = recap_result(
            73687886,
            "Gatekeeper Solutions, Inc. v. HornetSecurity, Inc.",
            [
                recap_document(
                    "The accused product includes AI Recipient Validation and "
                    "directly infringes the asserted patent.",
                    description="Complaint",
                    document_id=31,
                )
            ],
            cause="35:271 Patent Infringement",
        )

        def search_page(
            _client: object,
            query: str,
            _after: str,
            _before: str,
            _page_url: str,
        ) -> tuple[list[dict[str, Any]], str]:
            return ([first], "") if query == "generic patent" else ([second], "")

        with patch.object(discover_cases, "search_case_page", side_effect=search_page):
            candidates, cursor, page_url, rate_limited, cap_reached = (
                discover_cases.collect_query_candidates(
                    object(),
                    "2026-07-20",
                    "2026-07-30",
                    set(),
                    5,
                    0,
                    queries=["generic patent", '"AI" "patent infringement"'],
                )
            )

        self.assertEqual(cursor, 2)
        self.assertEqual(page_url, "")
        self.assertFalse(rate_limited)
        self.assertFalse(cap_reached)
        self.assertEqual(list(candidates), ["id:73687886"])
        candidate = candidates["id:73687886"]
        self.assertIn("COMPLAINT FOR PATENT INFRINGEMENT", candidate["snippet"])
        self.assertIn("AI Recipient Validation", candidate["snippet"])
        self.assertTrue(discover_cases.keyword_screen(candidate)["relevant"])

    def test_pending_candidate_round_trip_preserves_aggregated_evidence(self) -> None:
        candidate = candidate_from(
            recap_result(
                73687886,
                "Gatekeeper Solutions, Inc. v. HornetSecurity, Inc.",
                [
                    recap_document(
                        "COMPLAINT FOR PATENT INFRINGEMENT.",
                        document_id=40,
                    ),
                    recap_document(
                        "The 365 Total Protection product includes AI Recipient "
                        "Validation and directly infringes the asserted patent.",
                        description="Complaint attachment",
                        document_id=41,
                    ),
                ],
                cause="35:271 Patent Infringement",
            )
        )

        pending, invalid = discover_cases.normalized_pending_candidate_state([candidate])

        self.assertFalse(invalid)
        self.assertEqual(len(pending), 1)
        self.assertIn("AI Recipient Validation", pending[0]["snippet"])
        self.assertTrue(discover_cases.keyword_screen(pending[0])["relevant"])


class RelevanceReviewTests(unittest.TestCase):
    """Run discovery end to end with canned review answers. No API is called."""

    SENTENCING = recap_result(
        73900001,
        "John Roe, Petitioner v. United States",
        [recap_document(
            "Whether the career offender guideline covers state drug convictions. "
            "See Copyright Office report; a machine learning survey of sentencing data.",
            description="Petition",
        )],
    )
    COPYRIGHT = recap_result(
        73900002,
        "Author v. Model Company",
        [recap_document("COMPLAINT for copyright infringement. Defendant copied books as training data.")],
        cause="17:501 Copyright Infringement",
    )

    def discover(self, result: dict[str, Any], answer: Any) -> tuple[list[Any], dict[str, Any], str, Any]:
        with tempfile.TemporaryDirectory() as tmp:
            cases, last_run = Path(tmp) / "cases.json", Path(tmp) / "last_run.json"
            cases.write_text("[]", encoding="utf-8")
            last_run.write_text(json.dumps({"discovery_last_run_date": "2026-07-28"}), encoding="utf-8")
            reply = {"side_effect": answer} if isinstance(answer, Exception) else {
                "return_value": answer if isinstance(answer, str) else json.dumps(answer)}
            env = {"COURTLISTENER_API_KEY": "test", "ANTHROPIC_API_KEY": "test",
                   "LEGAL_AI_MODEL": "test", "GITHUB_ACTIONS": "true"}
            with (
                patch.multiple(discover_cases, CASES_PATH=cases, LAST_RUN_PATH=last_run, SEARCH_QUERIES=["q0"]),
                patch.object(discover_cases, "CourtListenerClient"),
                patch.object(discover_cases, "Anthropic"),
                patch.object(discover_cases, "utc_today", return_value=date(2026, 7, 30)),
                patch.object(discover_cases, "rss_docket_numbers", return_value=[]),
                patch.object(discover_cases, "search_case_page", return_value=([result], "")),
                patch.object(discover_cases, "anthropic_message", **reply) as model,
                patch.dict(os.environ, env),
                redirect_stdout(io.StringIO()) as output,
            ):
                discover_cases.main()
            return (json.loads(cases.read_text(encoding="utf-8")),
                    json.loads(last_run.read_text(encoding="utf-8")), output.getvalue(), model)

    def test_review_overrules_a_keyword_match_and_flags_it(self) -> None:
        self.assertTrue(discover_cases.keyword_screen(candidate_from(self.SENTENCING))["relevant"])
        for answer in (
            {"relevant": False, "confidence": "high", "reason": "A sentencing appeal.", "claims": []},
            {"relevant": True, "confidence": "low", "reason": "A sentencing appeal.", "claims": ["copyright"]},
        ):
            with self.subTest(answer=answer):
                cases, state, output, model = self.discover(self.SENTENCING, answer)
                self.assertEqual(cases, [])
                self.assertIn("id:73900001", state["rejected_dockets"])
                model.assert_called_once()
                warning = next(line for line in output.splitlines() if line.startswith("::warning::Check this"))
                for detail in ("John Roe", "A sentencing appeal.", "machine learning survey"):
                    self.assertIn(detail, warning)

    def test_supported_case_is_accepted_after_review(self) -> None:
        answer = {"relevant": True, "confidence": "high", "reason": "Books used for training.", "claims": []}
        cases, _, output, model = self.discover(self.COPYRIGHT, answer)
        self.assertEqual([c["name"] for c in cases], ["Author v. Model Company"])
        self.assertEqual(cases[0]["claims"], ["copyright infringement"])
        self.assertIn("Relevance review accepted", output)
        prompt = model.call_args.args[1]
        self.assertIn("a hint, not evidence", prompt)
        self.assertIn("copyright infringement terms", prompt)

    def test_unavailable_or_unclear_review_waits_for_a_retry(self) -> None:
        for answer in (RuntimeError("outage"), "not JSON", {"relevant": "false", "confidence": "high"}, {}):
            with self.subTest(answer=answer):
                cases, state, _, _ = self.discover(self.COPYRIGHT, answer)
                self.assertEqual(cases, [])
                self.assertNotIn("id:73900002", state.get("rejected_dockets", []))
                self.assertEqual(state["discovery_incomplete_reason"], "classification")
                self.assertEqual(len(state["discovery_cursor"]["pending_candidates"]), 1)


if __name__ == "__main__":
    unittest.main()
