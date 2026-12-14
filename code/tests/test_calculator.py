from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from calculator import evaluate_case
from data_loader import DatasetStore
from models import (
    Ad,
    AdLimit,
    CaseScope,
    DeliveryReport,
    MarketingRequest,
    OutcomeReport,
    SecondaryReport,
)
from verifier import verify_plan


def _empty_store() -> DatasetStore:
    store = DatasetStore.__new__(DatasetStore)
    store.dataset_dir = Path("dataset")
    store.briefs = {}
    store.case_scopes = []
    store.ads = {}
    store.ad_limits = []
    store.deliveries = []
    store.outcome_reports = []
    store.secondary_reports = []
    return store


def _base_req(**kwargs) -> MarketingRequest:
    defaults = dict(
        case_id="c1",
        campaign_id="camp1",
        question="q",
        as_of="2026-06-05",
        decision_deadline="2026-06-07",
        budget_usd=100.0,
        objective="cost_per_outcome",
        success_event="order",
        outcome_value_usd=None,
        incentive_cost_usd=None,
        secondary_metric="return_rate",
        secondary_operator="<=",
        secondary_limit_pct=10.0,
    )
    defaults.update(kwargs)
    return MarketingRequest(**defaults)


class TestCalculatorRules(unittest.TestCase):
    def test_as_of_cutoff_and_latest_snapshot(self) -> None:
        s = _empty_store()
        s.case_scopes = [
            CaseScope(
                scope_id="sc1", case_id="c1", country="US", region="NY",
                audience="a", platform="FB", channel="fb", device="m", os="iOS",
                language="en", age_band="18+", eligible=1, max_spend_usd=100.0,
            )
        ]
        s.ads = {"ad1": Ad(ad_id="ad1", campaign_id="camp1", ad_source="campaign", brand="B")}
        s.deliveries = [
            DeliveryReport(
                delivery_id="d1", scope_id="sc1", delivery_date="2026-06-01",
                impressions=1000, clicks=50, interactions=60, spend_usd=80.0, ad_id="ad1",
            )
        ]
        s.outcome_reports = [
            OutcomeReport(report_id="o1", delivery_id="d1", event="order", stage="outcome", count=10, reported_on="2026-06-03"),
            OutcomeReport(report_id="o2", delivery_id="d1", event="order", stage="outcome", count=8, reported_on="2026-06-05"),
            OutcomeReport(report_id="o3", delivery_id="d1", event="order", stage="outcome", count=20, reported_on="2026-06-06"),
        ]
        s.secondary_reports = [
            SecondaryReport(report_id="sr1", delivery_id="d1", metric="return_rate", numerator=1, denominator=10, window_days=7, reported_on="2026-06-05"),
        ]
        res = evaluate_case(_base_req(), s)
        self.assertEqual(len(res.decision_metrics), 1)
        self.assertEqual(res.decision_metrics[0].primary.value, 10.0)
        self.assertEqual(res.allocations[0].allocation_usd, 100)
        self.assertEqual(verify_plan(_base_req(), res, s), [])

    def test_pending_secondary_blocks_funding(self) -> None:
        s = _empty_store()
        s.case_scopes = [
            CaseScope(
                scope_id="sc1", case_id="c1", country="US", region="NY",
                audience="a", platform="FB", channel="fb", device="m", os="iOS",
                language="en", age_band="18+", eligible=1, max_spend_usd=100.0,
            )
        ]
        s.ads = {"ad1": Ad(ad_id="ad1", campaign_id="camp1", ad_source="campaign", brand="B")}
        s.deliveries = [
            DeliveryReport(
                delivery_id="d1", scope_id="sc1", delivery_date="2026-06-01",
                impressions=1000, clicks=50, interactions=60, spend_usd=50.0, ad_id="ad1",
            )
        ]
        s.outcome_reports = [
            OutcomeReport(report_id="o1", delivery_id="d1", event="order", stage="outcome", count=10, reported_on="2026-06-03"),
        ]
        s.secondary_reports = [
            SecondaryReport(report_id="sr1", delivery_id="d1", metric="return_rate", numerator=None, denominator=10, window_days=7, reported_on="2026-06-05", settles_on="2026-06-08"),
        ]
        res = evaluate_case(_base_req(), s)
        self.assertEqual(res.allocations, [])
        self.assertEqual(res.unallocated_budget_usd, 100)
        self.assertEqual(res.decision_metrics[0].secondary.status, "pending")
        self.assertIsNone(res.decision_metrics[0].secondary.meets_limit)

    def test_shared_scope_cap_and_ad_limit(self) -> None:
        s = _empty_store()
        s.case_scopes = [
            CaseScope(
                scope_id="sc1", case_id="c1", country="US", region="NY",
                audience="a", platform="FB", channel="fb", device="m", os="iOS",
                language="en", age_band="18+", eligible=1, max_spend_usd=75.0,
            )
        ]
        s.ads = {
            "ad1": Ad(ad_id="ad1", campaign_id="camp1", ad_source="campaign", brand="B"),
            "ad2": Ad(ad_id="ad2", campaign_id="camp1", ad_source="campaign", brand="B"),
        }
        s.deliveries = [
            DeliveryReport(delivery_id="d1", scope_id="sc1", delivery_date="2026-06-01", impressions=100, clicks=10, interactions=10, spend_usd=40.0, ad_id="ad1"),
            DeliveryReport(delivery_id="d2", scope_id="sc1", delivery_date="2026-06-01", impressions=100, clicks=10, interactions=10, spend_usd=60.0, ad_id="ad2"),
        ]
        s.outcome_reports = [
            OutcomeReport(report_id="o1", delivery_id="d1", event="order", stage="outcome", count=10, reported_on="2026-06-03"),
            OutcomeReport(report_id="o2", delivery_id="d2", event="order", stage="outcome", count=10, reported_on="2026-06-03"),
        ]
        s.secondary_reports = [
            SecondaryReport(report_id="sr1", delivery_id="d1", metric="return_rate", numerator=1, denominator=20, window_days=7, reported_on="2026-06-03"),
            SecondaryReport(report_id="sr2", delivery_id="d2", metric="return_rate", numerator=1, denominator=20, window_days=7, reported_on="2026-06-03"),
        ]
        s.ad_limits = [
            AdLimit(limit_id="l1", scope_id="sc1", ad_id="ad1", max_spend_usd=30.0, effective_on="2026-06-05", reported_on="2026-06-05", reason="cap"),
        ]
        res = evaluate_case(_base_req(budget_usd=100.0), s)
        allocs = {a.ad_variant_id: a.allocation_usd for a in res.allocations}
        self.assertEqual(allocs, {"ad1": 30, "ad2": 45})
        self.assertEqual(res.unallocated_budget_usd, 25)
        self.assertEqual(verify_plan(_base_req(budget_usd=100.0), res, s), [])

    def test_multi_delivery_pooling_and_net_value(self) -> None:
        s = _empty_store()
        s.case_scopes = [
            CaseScope(
                scope_id="sc1", case_id="c1", country="US", region="NY",
                audience="a", platform="FB", channel="fb", device="m", os="iOS",
                language="en", age_band="18+", eligible=1, max_spend_usd=100.0,
            )
        ]
        s.ads = {"ad1": Ad(ad_id="ad1", campaign_id="camp1", ad_source="campaign", brand="B")}
        s.deliveries = [
            DeliveryReport(delivery_id="d1", scope_id="sc1", delivery_date="2026-06-01", impressions=100, clicks=10, interactions=10, spend_usd=30.0, ad_id="ad1"),
            DeliveryReport(delivery_id="d2", scope_id="sc1", delivery_date="2026-06-01", impressions=100, clicks=10, interactions=10, spend_usd=20.0, ad_id="ad1"),
        ]
        s.outcome_reports = [
            OutcomeReport(report_id="o1", delivery_id="d1", event="order", stage="outcome", count=4, reported_on="2026-06-03"),
            OutcomeReport(report_id="o2", delivery_id="d2", event="order", stage="outcome", count=6, reported_on="2026-06-03"),
        ]
        s.secondary_reports = [
            SecondaryReport(report_id="sr1", delivery_id="d1", metric="return_rate", numerator=1, denominator=10, window_days=7, reported_on="2026-06-03"),
            SecondaryReport(report_id="sr2", delivery_id="d2", metric="return_rate", numerator=0, denominator=10, window_days=7, reported_on="2026-06-03"),
        ]
        req = _base_req(objective="net_value", outcome_value_usd=20.0, incentive_cost_usd=2.0)
        res = evaluate_case(req, s)
        self.assertEqual(res.decision_metrics[0].primary.value, 130.0)
        self.assertEqual(res.decision_metrics[0].secondary.value, 5.0)
        self.assertEqual(verify_plan(req, res, s), [])

    def test_missing_required_outcome_value_raises(self) -> None:
        s = _empty_store()
        s.case_scopes = [
            CaseScope(
                scope_id="sc1", case_id="c1", country="US", region="NY",
                audience="a", platform="FB", channel="fb", device="m", os="iOS",
                language="en", age_band="18+", eligible=1, max_spend_usd=100.0,
            )
        ]
        s.ads = {"ad_09": Ad(ad_id="ad_09", campaign_id="camp1", ad_source="campaign", brand="B")}
        s.deliveries = [
            DeliveryReport(delivery_id="d1", scope_id="sc1", delivery_date="2026-06-01", impressions=100, clicks=10, interactions=10, spend_usd=50.0, ad_id="ad_09"),
        ]
        s.outcome_reports = [OutcomeReport(report_id="o1", delivery_id="d1", event="order", stage="outcome", count=10, reported_on="2026-06-03")]
        s.secondary_reports = [SecondaryReport(report_id="sr1", delivery_id="d1", metric="return_rate", numerator=1, denominator=20, window_days=7, reported_on="2026-06-03")]
        req = _base_req(objective="net_value", outcome_value_usd=None)
        with self.assertRaises(ValueError):
            evaluate_case(req, s)

    def test_per_ad_question_terms_and_effective_date(self) -> None:
        s = _empty_store()
        s.case_scopes = [
            CaseScope(
                scope_id="sc1", case_id="c1", country="US", region="NY",
                audience="a", platform="FB", channel="fb", device="m", os="iOS",
                language="en", age_band="18+", eligible=1, max_spend_usd=100.0,
            )
        ]
        s.ads = {
            "ad_09": Ad(ad_id="ad_09", campaign_id="camp1", ad_source="campaign", brand="B"),
            "ad_11": Ad(ad_id="ad_11", campaign_id="camp1", ad_source="campaign", brand="B"),
        }
        s.deliveries = [
            DeliveryReport(delivery_id="d1", scope_id="sc1", delivery_date="2026-06-01", impressions=100, clicks=10, interactions=10, spend_usd=50.0, ad_id="ad_09"),
            DeliveryReport(delivery_id="d2", scope_id="sc1", delivery_date="2026-06-01", impressions=100, clicks=10, interactions=10, spend_usd=50.0, ad_id="ad_11"),
        ]
        s.outcome_reports = [
            OutcomeReport(report_id="o1", delivery_id="d1", event="order", stage="outcome", count=10, reported_on="2026-06-03"),
            OutcomeReport(report_id="o2", delivery_id="d2", event="order", stage="outcome", count=10, reported_on="2026-06-03"),
        ]
        s.secondary_reports = [
            SecondaryReport(report_id="sr1", delivery_id="d1", metric="return_rate", numerator=1, denominator=20, window_days=7, reported_on="2026-06-03"),
            SecondaryReport(report_id="sr2", delivery_id="d2", metric="return_rate", numerator=1, denominator=20, window_days=7, reported_on="2026-06-03"),
        ]
        q_ok = "The signed contribution terms published and effective on 2026-06-04 are $18 per qualifying unit for ad_09 and $25 for ad_11."
        res = evaluate_case(_base_req(objective="net_value", question=q_ok), s)
        vals = {d.ad_variant_id: d.primary.value for d in res.decision_metrics}
        self.assertEqual(vals, {"ad_09": 130.0, "ad_11": 200.0})
        self.assertEqual(res.allocations[0].ad_variant_id, "ad_11")

        q_future = "The signed contribution terms published and effective on 2026-06-06 are $18 per qualifying unit for ad_09 and $25 for ad_11."
        with self.assertRaises(ValueError):
            evaluate_case(_base_req(objective="net_value", question=q_future), s)

    def test_reservation_net_value_ignores_unapproved_and_selects_one(self) -> None:
        s = _empty_store()
        s.case_scopes = [
            CaseScope(
                scope_id="sc1", case_id="c1", country="US", region="NY",
                audience="a", platform="FB", channel="fb", device="m", os="iOS",
                language="en", age_band="18+", eligible=1, max_spend_usd=135.0,
            )
        ]
        s.ads = {
            "ad_101": Ad(ad_id="ad_101", campaign_id="camp1", ad_source="campaign", brand="B"),
            "ad_102": Ad(ad_id="ad_102", campaign_id="camp1", ad_source="campaign", brand="B"),
        }
        s.deliveries = [
            DeliveryReport(delivery_id="d1", scope_id="sc1", delivery_date="2026-06-01", impressions=100, clicks=10, interactions=10, spend_usd=100.0, ad_id="ad_101"),
            DeliveryReport(delivery_id="d2", scope_id="sc1", delivery_date="2026-06-01", impressions=100, clicks=10, interactions=10, spend_usd=100.0, ad_id="ad_102"),
        ]
        s.outcome_reports = [
            OutcomeReport(report_id="o1", delivery_id="d1", event="order", stage="outcome", count=20, reported_on="2026-06-03"),
            OutcomeReport(report_id="o2", delivery_id="d2", event="order", stage="outcome", count=20, reported_on="2026-06-03"),
        ]
        s.secondary_reports = [
            SecondaryReport(report_id="sr1", delivery_id="d1", metric="return_rate", numerator=1, denominator=20, window_days=7, reported_on="2026-06-03"),
            SecondaryReport(report_id="sr2", delivery_id="d2", metric="return_rate", numerator=1, denominator=20, window_days=7, reported_on="2026-06-03"),
        ]
        s.ad_limits = [
            AdLimit(limit_id="l1", scope_id="sc1", ad_id="ad_101", max_spend_usd=135.0, effective_on="2026-06-04", reported_on="2026-06-04", reason="Contribution is $9.20 per qualifying order."),
            AdLimit(limit_id="l2", scope_id="sc1", ad_id="ad_101", max_spend_usd=135.0, effective_on="2026-06-06", reported_on="2026-06-06", reason="Next-cycle finance revision: contribution $20.00 before incentive. Not approved for the current booking."),
            AdLimit(limit_id="l3", scope_id="sc1", ad_id="ad_102", max_spend_usd=135.0, effective_on="2026-06-04", reported_on="2026-06-04", reason="Contribution is $6.30 per qualifying order."),
        ]
        req = _base_req(
            objective="net_value", budget_usd=135.0, incentive_cost_usd=0.55,
            question="The reservations are full-budget alternatives. Use at most one and leave the budget unallocated if neither offers positive net value.",
        )
        res = evaluate_case(req, s)
        # 135 * (20/100) = 27 outcomes. ad_101: 27*(9.20-0.55)-135 = 98.55; ad_102: 27*(6.30-0.55)-135 = 20.25
        vals = {d.ad_variant_id: d.primary.value for d in res.decision_metrics}
        self.assertEqual(vals, {"ad_101": 98.55, "ad_102": 20.25})
        self.assertEqual(len(res.allocations), 1)
        self.assertEqual(res.allocations[0].ad_variant_id, "ad_101")
        self.assertEqual(res.allocations[0].allocation_usd, 135)

    def test_no_partial_blocks_and_min_confirmed_outcomes(self) -> None:
        s = _empty_store()
        s.case_scopes = [
            CaseScope(
                scope_id="sc1", case_id="c1", country="US", region="NY",
                audience="a", platform="FB", channel="fb", device="m", os="iOS",
                language="en", age_band="18+", eligible=1, max_spend_usd=160.0,
            )
        ]
        s.ads = {
            "ad_41": Ad(ad_id="ad_41", campaign_id="camp1", ad_source="campaign", brand="B"),
            "ad_42": Ad(ad_id="ad_42", campaign_id="camp1", ad_source="campaign", brand="B"),
        }
        s.deliveries = [
            DeliveryReport(delivery_id="d1", scope_id="sc1", delivery_date="2026-06-01", impressions=100, clicks=10, interactions=10, spend_usd=100.0, ad_id="ad_41"),
            DeliveryReport(delivery_id="d2", scope_id="sc1", delivery_date="2026-06-01", impressions=100, clicks=10, interactions=10, spend_usd=100.0, ad_id="ad_42"),
        ]
        s.outcome_reports = [
            OutcomeReport(report_id="o1", delivery_id="d1", event="order", stage="outcome", count=20, reported_on="2026-06-03"),
            OutcomeReport(report_id="o2", delivery_id="d2", event="order", stage="outcome", count=8, reported_on="2026-06-03"),
        ]
        s.secondary_reports = [
            SecondaryReport(report_id="sr1", delivery_id="d1", metric="return_rate", numerator=1, denominator=20, window_days=7, reported_on="2026-06-03"),
            SecondaryReport(report_id="sr2", delivery_id="d2", metric="return_rate", numerator=1, denominator=20, window_days=7, reported_on="2026-06-03"),
        ]
        s.ad_limits = [
            AdLimit(limit_id="l1", scope_id="sc1", ad_id="ad_41", max_spend_usd=150.0, effective_on="2026-06-04", reported_on="2026-06-04", reason="Signed indivisible booking"),
            AdLimit(limit_id="l2", scope_id="sc1", ad_id="ad_42", max_spend_usd=71.0, effective_on="2026-06-04", reported_on="2026-06-04", reason="Signed indivisible booking"),
        ]
        req = _base_req(
            objective="max_confirmed_outcomes", budget_usd=160.0,
            question="Book at most one complete block at its signed amount. No partial blocks. Require at least 9 confirmed outcomes.",
        )
        res = evaluate_case(req, s)
        # ad_42 has 8 < 9 outcomes -> excluded; ad_41 gets 150 block, 10 unallocated
        self.assertEqual(len(res.allocations), 1)
        self.assertEqual(res.allocations[0].ad_variant_id, "ad_41")
        self.assertEqual(res.allocations[0].allocation_usd, 150)
        self.assertEqual(res.unallocated_budget_usd, 10)


if __name__ == "__main__":
    unittest.main()
