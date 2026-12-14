from __future__ import annotations

import copy
import csv
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_loader import DatasetStore
from evaluation.main import evaluate_output_row


class TestEvaluatorCorruptions(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.store = DatasetStore("dataset")
        cls.reqs = {r.case_id: r for r in cls.store.load_requests("dataset/marketing_requests.csv")}
        cls.cache = json.loads(Path("code/.cache/creative_cache.json").read_text(encoding="utf-8"))
        with open("code/evaluation/pilot_output.csv", "r", encoding="utf-8") as f:
            cls.pilot = {r["case_id"]: r for r in csv.DictReader(f)}

    def test_wrong_amount_fails(self) -> None:
        row = copy.deepcopy(self.pilot["case_36"])
        allocs = json.loads(row["allocations_json"])
        allocs[0]["allocation_usd"] = 999
        row["allocations_json"] = json.dumps(allocs)
        verdict, issues = evaluate_output_row(self.reqs["case_36"], row, self.store, self.cache)
        self.assertEqual(verdict, "FAIL")
        self.assertTrue(any("allocations_json" in i for i in issues))

    def test_fake_source_id_fails(self) -> None:
        row = copy.deepcopy(self.pilot["case_36"])
        refs = json.loads(row["evidence_refs_json"])
        refs.append({"source_id": "outcome-report_999999", "detail": "Fake"})
        row["evidence_refs_json"] = json.dumps(refs)
        verdict, issues = evaluate_output_row(self.reqs["case_36"], row, self.store, self.cache)
        self.assertEqual(verdict, "FAIL")
        self.assertTrue(any("outcome-report_999999" in i for i in issues))

    def test_future_dated_source_fails(self) -> None:
        row = copy.deepcopy(self.pilot["case_59"])
        # ad-limit_738 in case_59 has effective_on=2026-07-25 > as_of=2026-07-24
        refs = json.loads(row["evidence_refs_json"])
        refs.append({"source_id": "ad-limit_738", "detail": "Future revision"})
        row["evidence_refs_json"] = json.dumps(refs)
        verdict, issues = evaluate_output_row(self.reqs["case_59"], row, self.store, self.cache)
        self.assertEqual(verdict, "FAIL")
        self.assertTrue(any("ad-limit_738" in i for i in issues))

    def test_invented_image_detail_fails(self) -> None:
        row = copy.deepcopy(self.pilot["case_78"])
        crecs = [{"ad_variant_id": "ad_219", "element": "visual", "reference": "neon green skateboard on Mars", "proposed_change": "Keep it", "reason": "Matches ad_219", "source_id": "ad_219"}]
        row["creative_recommendations_json"] = json.dumps(crecs)
        verdict, issues = evaluate_output_row(self.reqs["case_78"], row, self.store, self.cache)
        self.assertEqual(verdict, "FAIL")
        self.assertTrue(any("not grounded" in i for i in issues))

    def test_wrong_timestamp_fails(self) -> None:
        row = copy.deepcopy(self.pilot["case_71"])
        crecs = json.loads(row["creative_recommendations_json"])
        crecs[0]["reference"] = "99:10 - 99:20"
        row["creative_recommendations_json"] = json.dumps(crecs)
        verdict, issues = evaluate_output_row(self.reqs["case_71"], row, self.store, self.cache)
        self.assertEqual(verdict, "FAIL")
        self.assertTrue(any("99:10 - 99:20" in i for i in issues))

    def test_unisolated_element_credit_fails(self) -> None:
        row = copy.deepcopy(self.pilot["case_78"])
        comps = json.loads(row["comparisons_json"])
        # ab-test_78 has generic "changed the presentation"; claiming a single isolated element must fail
        comps[0]["varied"] = ["button color only"]
        row["comparisons_json"] = json.dumps(comps)
        verdict, issues = evaluate_output_row(self.reqs["case_78"], row, self.store, self.cache)
        self.assertEqual(verdict, "FAIL")
        self.assertTrue(any("unisolated" in i for i in issues))

    def test_proposed_test_multiple_fields_or_meta_copy_fails(self) -> None:
        row = copy.deepcopy(self.pilot["case_121"])
        comps = [
            {
                "status": "proposed",
                "comparison_id": None,
                "arms": ["Control: current ad_92 copy", "Treatment: updated copy with size cue and new CTA"],
                "control": {"ad_copy": "A trainer for days on and off the field.", "media_path": "m1.jpg", "start_ms": None, "end_ms": None, "cta": "Shop Now"},
                "treatment": {"ad_copy": "updated copy with size cue", "media_path": "m1.jpg", "start_ms": None, "end_ms": None, "cta": "Buy Now"},
                "varied": ["ad_copy and cta"],
                "held_fixed": ["audience", "placement"],
                "decision_rule": "Switch if cost per outcome < 3.54 and return rate <= 10%.",
                "estimated_cost_usd": 60,
                "available_for_test_usd": 62,
                "fits_budget": True,
            }
        ]
        row["comparisons_json"] = json.dumps(comps)
        verdict, issues = evaluate_output_row(self.reqs["case_121"], row, self.store, self.cache)
        self.assertEqual(verdict, "FAIL")
        self.assertTrue(any("exactly 1 structured field" in i for i in issues))
        self.assertTrue(any("written out in full" in i for i in issues))

    def test_peer_wording_copied_fails(self) -> None:
        row = copy.deepcopy(self.pilot["case_68"])
        # Peer ad_95 ad_copy has: "Give the gift of comfort and style this holiday season with New Balance"
        crecs = [
            {
                "ad_variant_id": "ad_92",
                "element": "copy",
                "reference": "ad_95",
                "proposed_change": "Add line: Valid in participating stores now through December for Nike shoppers.",
                "reason": "Borrowed structure from ad_95.",
                "source_id": "ad_95",
            }
        ]
        row["creative_recommendations_json"] = json.dumps(crecs)
        verdict, issues = evaluate_output_row(self.reqs["case_68"], row, self.store, self.cache)
        self.assertEqual(verdict, "FAIL")
        self.assertTrue(any("peer wording copied" in i for i in issues))

    def test_peer_target_missing_yes_no_or_fields_fails(self) -> None:
        row = copy.deepcopy(self.pilot["case_68"])
        row["rationale"] = "We allocate $125 to ad_92 because its cost per outcome is $4.54."
        verdict, issues = evaluate_output_row(self.reqs["case_68"], row, self.store, self.cache)
        self.assertEqual(verdict, "FAIL")
        self.assertTrue(any("Yes" in i or "goal, audience, and window" in i for i in issues))

    def test_claim_check_missing_status_fails(self) -> None:
        row = copy.deepcopy(self.pilot["case_36"])
        # Test against case_37 (needs_claim_verification=True) with a rationale missing confirmed/not confirmed/unverifiable
        row_37 = {
            "case_id": "case_37",
            "allocations_json": '[{"ad_variant_id":"ad_98","scope":{"scope_id":"scope_655"},"allocation_usd":65},{"ad_variant_id":"ad_98","scope":{"scope_id":"scope_656"},"allocation_usd":35}]',
            "unallocated_budget_usd": "30",
            "decision_metrics_json": '[{"ad_variant_id":"ad_98","scope":{"scope_id":"scope_655"},"spend_usd":1045.0,"qualifying_outcomes":154,"primary":{"name":"cost_per_outcome","value":6.79,"unit":"USD","status":"confirmed"},"secondary":{"name":"seven_day_uninstall_rate","value":7.91,"unit":"percent","status":"confirmed","operator":"<=","limit":10.0,"meets_limit":true,"numerator":88,"denominator":1112}},{"ad_variant_id":"ad_97","scope":{"scope_id":"scope_655"},"spend_usd":1045.0,"qualifying_outcomes":88,"primary":{"name":"cost_per_outcome","value":11.88,"unit":"USD","status":"confirmed"},"secondary":{"name":"seven_day_uninstall_rate","value":5.88,"unit":"percent","status":"confirmed","operator":"<=","limit":10.0,"meets_limit":true,"numerator":33,"denominator":561}},{"ad_variant_id":"ad_98","scope":{"scope_id":"scope_656"},"spend_usd":1110.34,"qualifying_outcomes":55,"primary":{"name":"cost_per_outcome","value":20.19,"unit":"USD","status":"confirmed"},"secondary":{"name":"seven_day_uninstall_rate","value":6.25,"unit":"percent","status":"confirmed","operator":"<=","limit":10.0,"meets_limit":true,"numerator":22,"denominator":352}}]',
            "creative_recommendations_json": "[]",
            "comparisons_json": "[]",
            "evidence_refs_json": '[{"source_id":"case_37","detail":"x"},{"source_id":"scope_655","detail":"x"},{"source_id":"scope_656","detail":"x"},{"source_id":"delivery_1314","detail":"x"},{"source_id":"outcome-report_2768","detail":"x"},{"source_id":"secondary-report_1383","detail":"x"},{"source_id":"ad-limit_131","detail":"x"},{"source_id":"delivery_1315","detail":"x"},{"source_id":"outcome-report_2770","detail":"x"},{"source_id":"secondary-report_1384","detail":"x"},{"source_id":"ad-limit_132","detail":"x"},{"source_id":"delivery_1316","detail":"x"},{"source_id":"outcome-report_2772","detail":"x"},{"source_id":"secondary-report_1385","detail":"x"}]',
            "rationale": "Fund ad_98 in scope_655 and scope_656.",
        }
        verdict, issues = evaluate_output_row(self.reqs["case_37"], row_37, self.store, self.cache)
        self.assertEqual(verdict, "FAIL")
        self.assertTrue(any("confirmed" in i for i in issues))


if __name__ == "__main__":
    unittest.main()
