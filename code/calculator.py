from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import Iterable

from data_loader import DatasetStore
from models import (
    AdLimit,
    AllocationRecord,
    CaseCalculationResult,
    CaseScope,
    DecisionMetricRecord,
    DeliveryReport,
    MarketingRequest,
    OutcomeReport,
    PrimaryMetric,
    SecondaryMetric,
    SecondaryReport,
)

_PER_AD_TERMS_RE = re.compile(
    r"published and effective on (\d{4}-\d{2}-\d{2}) are \$(\d+(?:\.\d+)?) per qualifying (?:unit|order) for (ad_\d+) and \$(\d+(?:\.\d+)?) for (ad_\d+)",
    re.IGNORECASE,
)
_CONTRIB_RE = re.compile(
    r"Contribution is \$(\d+(?:\.\d+)?) per qualifying (?:order|unit)",
    re.IGNORECASE,
)
_MIN_OUTCOMES_RE = re.compile(r"at least (\d+) confirmed outcomes", re.IGNORECASE)


def _latest_snapshot(items: Iterable, key_fn, date_fn):
    """Return latest item per key_fn using date_fn, breaking ties by later occurrence."""
    best = {}
    for item in items:
        k = key_fn(item)
        d = date_fn(item)
        if k not in best or d >= date_fn(best[k]):
            best[k] = item
    return best


def _clean_num(val: float) -> float | int:
    if abs(val - round(val)) < 1e-9:
        return int(round(val))
    return round(val, 2)


def _parse_question_per_ad_values(req: MarketingRequest) -> dict[str, float]:
    """Parse per-ad contribution terms from question text, respecting effective date <= as_of."""
    m = _PER_AD_TERMS_RE.search(req.question)
    if not m:
        return {}
    eff_date, val1, ad1, val2, ad2 = m.groups()
    if eff_date > req.as_of:
        return {}
    return {ad1: float(val1), ad2: float(val2)}


def _parse_approved_contribution(limit: AdLimit) -> float | None:
    """Extract approved contribution per qualifying outcome from ad_limits.reason."""
    if "not approved" in limit.reason.lower():
        return None
    m = _CONTRIB_RE.search(limit.reason)
    if not m:
        return None
    return float(m.group(1))


def evaluate_case(req: MarketingRequest, store: DatasetStore) -> CaseCalculationResult:
    as_of = req.as_of
    scopes = [s for s in store.case_scopes if s.case_id == req.case_id]
    scope_by_id: dict[str, CaseScope] = {s.scope_id: s for s in scopes}

    is_reservation_nv = "reservations are full-budget alternatives" in req.question.lower()
    is_no_partial_blocks = "no partial blocks" in req.question.lower()
    min_outcomes_match = _MIN_OUTCOMES_RE.search(req.question)
    min_confirmed_outcomes = int(min_outcomes_match.group(1)) if min_outcomes_match else None
    question_per_ad_vals = _parse_question_per_ad_values(req)

    # Filter deliveries in this case's scopes with delivery_date <= as_of
    deliveries = [
        d for d in store.deliveries
        if d.scope_id in scope_by_id and d.delivery_date <= as_of
    ]
    del_ids = {d.delivery_id for d in deliveries}

    # Latest outcome report per (delivery_id, event) with reported_on <= as_of
    outcome_candidates = [
        o for o in store.outcome_reports
        if o.delivery_id in del_ids and o.event == req.success_event and o.reported_on <= as_of
    ]
    latest_outcomes: dict[tuple[str, str], OutcomeReport] = _latest_snapshot(
        outcome_candidates,
        key_fn=lambda o: (o.delivery_id, o.event),
        date_fn=lambda o: o.reported_on,
    )

    # Latest secondary report per (delivery_id, metric) with reported_on <= as_of
    sec_candidates = [
        s for s in store.secondary_reports
        if s.delivery_id in del_ids and s.metric == req.secondary_metric and s.reported_on <= as_of
    ]
    latest_secs: dict[tuple[str, str], SecondaryReport] = _latest_snapshot(
        sec_candidates,
        key_fn=lambda s: (s.delivery_id, s.metric),
        date_fn=lambda s: s.reported_on,
    )

    # Latest approved ad_limit per (scope_id, ad_id) with effective_on <= as_of and reported_on <= as_of
    limit_candidates = [
        l for l in store.ad_limits
        if (
            l.scope_id in scope_by_id
            and l.effective_on <= as_of
            and l.reported_on <= as_of
            and "not approved" not in l.reason.lower()
        )
    ]
    latest_limits: dict[tuple[str, str], AdLimit] = _latest_snapshot(
        limit_candidates,
        key_fn=lambda l: (l.scope_id, l.ad_id),
        date_fn=lambda l: (l.effective_on, l.reported_on),
    )

    # Group deliveries by (ad_id, scope_id) to pool multi-delivery rows
    grouped_deliveries: dict[tuple[str, str], list[DeliveryReport]] = defaultdict(list)
    for d in deliveries:
        grouped_deliveries[(d.ad_id, d.scope_id)].append(d)

    decision_metrics: list[DecisionMetricRecord] = []
    eligible_candidates: list[dict] = []
    used_evidence: list[dict[str, str]] = [
        {
            "source_id": req.case_id,
            "detail": f"Budget ${ _clean_num(req.budget_usd) }, objective {req.objective}, secondary limit {req.secondary_metric} {req.secondary_operator} {req.secondary_limit_pct}%, cutoff {req.as_of}.",
        }
    ]
    seen_ev_ids: set[str] = {req.case_id}

    def _add_ev(sid: str, detail: str) -> None:
        if sid not in seen_ev_ids:
            seen_ev_ids.add(sid)
            used_evidence.append({"source_id": sid, "detail": detail})

    for s in scopes:
        if s.eligible == 1:
            cap_txt = f"cap ${ _clean_num(s.max_spend_usd) }" if s.max_spend_usd is not None else "no scope cap"
            _add_ev(s.scope_id, f"Eligible scope {s.region} ({s.platform}/{s.channel}, {cap_txt}).")

    for (ad_id, scope_id), dels in grouped_deliveries.items():
        scope = scope_by_id[scope_id]
        if scope.eligible != 1:
            continue
        ad = store.ads.get(ad_id)
        if ad is None or ad.ad_source != "campaign" or ad.campaign_id != req.campaign_id:
            continue

        total_spend = sum(d.spend_usd for d in dels)
        ad_limit = latest_limits.get((scope_id, ad_id))

        # Aggregate outcomes across deliveries in this (ad_id, scope_id)
        out_reports = [latest_outcomes.get((d.delivery_id, req.success_event)) for d in dels]
        if any(r is None for r in out_reports):
            total_outcomes = None
            out_status = "unavailable"
        elif any(r.count is None for r in out_reports if r is not None):
            total_outcomes = None
            out_status = "pending"
        else:
            total_outcomes = sum(r.count for r in out_reports if r is not None and r.count is not None)
            out_status = "confirmed"

        # Primary metric
        if out_status != "confirmed" or total_outcomes is None:
            p_val = None
            p_status = out_status
        elif req.objective == "cost_per_outcome":
            if total_outcomes == 0:
                p_val = None
                p_status = "unavailable"
            else:
                p_val = round(total_spend / total_outcomes, 2)
                p_status = "confirmed"
        elif req.objective == "net_value":
            if is_reservation_nv:
                if req.incentive_cost_usd is None:
                    raise ValueError(f"{req.case_id}: missing incentive_cost_usd for reservation net_value")
                if ad_limit is None or ad_limit.max_spend_usd is None:
                    raise ValueError(f"{req.case_id}: missing reservation quote in ad_limits for ({ad_id}, {scope_id})")
                contrib = _parse_approved_contribution(ad_limit)
                if contrib is None:
                    raise ValueError(f"{req.case_id}: missing approved contribution in ad_limits.reason for ({ad_id}, {scope_id})")
                res_price = ad_limit.max_spend_usd
                proj_outcomes = math.floor(res_price * (total_outcomes / total_spend)) if total_spend > 0 else 0
                p_val = round(proj_outcomes * (contrib - req.incentive_cost_usd) - res_price, 2)
                p_status = "projected"
            else:
                if req.outcome_value_usd is not None:
                    val_per_outcome = req.outcome_value_usd
                elif ad_id in question_per_ad_vals:
                    val_per_outcome = question_per_ad_vals[ad_id]
                else:
                    raise ValueError(
                        f"{req.case_id}: missing outcome_value_usd in CSV and no approved per-ad term for {ad_id}"
                    )
                inc_cost = req.incentive_cost_usd if req.incentive_cost_usd is not None else 0.0
                p_val = round(total_outcomes * (val_per_outcome - inc_cost) - total_spend, 2)
                p_status = "confirmed"
        else:  # max_confirmed_outcomes
            if is_no_partial_blocks and ad_limit is not None and ad_limit.max_spend_usd is not None and total_spend > 0:
                quoted_budget = ad_limit.max_spend_usd
                p_val = math.floor((quoted_budget / total_spend) * total_outcomes)
                p_status = "projected"
            else:
                p_val = total_outcomes
                p_status = "confirmed"

        unit = "count" if req.objective == "max_confirmed_outcomes" else "USD"
        primary = PrimaryMetric(
            name=req.objective,
            value=p_val,
            unit=unit,
            status=p_status,  # type: ignore[arg-type]
        )

        # Aggregate secondary reports
        sec_reports = [latest_secs.get((d.delivery_id, req.secondary_metric)) for d in dels]
        if any(r is None for r in sec_reports):
            sec_num = None
            sec_den = None
            sec_val = None
            sec_status = "unavailable"
            meets_limit = None
        elif any(r.numerator is None for r in sec_reports if r is not None):
            sec_num = None
            sec_den = sum(r.denominator for r in sec_reports if r is not None)
            sec_val = None
            sec_status = "pending"
            meets_limit = None
        else:
            sec_num = sum(r.numerator for r in sec_reports if r is not None and r.numerator is not None)
            sec_den = sum(r.denominator for r in sec_reports if r is not None)
            if sec_den == 0:
                sec_val = None
                sec_status = "unavailable"
                meets_limit = None
            else:
                sec_val = round(sec_num / sec_den * 100.0, 2)
                sec_status = "confirmed"
                if req.secondary_operator == "<=":
                    meets_limit = sec_val <= req.secondary_limit_pct
                else:
                    meets_limit = sec_val >= req.secondary_limit_pct

        secondary = SecondaryMetric(
            name=req.secondary_metric,
            value=sec_val,
            unit="percent",
            status=sec_status,  # type: ignore[arg-type]
            operator=req.secondary_operator,
            limit=req.secondary_limit_pct,
            meets_limit=meets_limit,
            numerator=sec_num,
            denominator=sec_den,
        )

        if scope.eligible == 1:
            decision_metrics.append(
                DecisionMetricRecord(
                    ad_variant_id=ad_id,
                    scope={"scope_id": scope_id},
                    spend_usd=total_spend,
                    qualifying_outcomes=total_outcomes,
                    primary=primary,
                    secondary=secondary,
                )
            )
            for d in dels:
                _add_ev(d.delivery_id, f"{ad_id} in {scope_id} on {d.delivery_date}: spend ${d.spend_usd}, clicks {d.clicks}, impressions {d.impressions}.")
            for r in out_reports:
                if r is not None:
                    _add_ev(r.report_id, f"{ad_id} ({r.delivery_id}) {r.event}={r.count} (reported {r.reported_on}).")
            for r in sec_reports:
                if r is not None:
                    st = f"pending (settles {r.settles_on})" if r.numerator is None else f"{r.numerator}/{r.denominator}"
                    _add_ev(r.report_id, f"{ad_id} ({r.delivery_id}) {r.metric}: {st} over {r.window_days}d (reported {r.reported_on}).")
            if ad_limit is not None:
                _add_ev(ad_limit.limit_id, f"Ad limit for {ad_id} in {scope_id}: max_spend_usd=${ad_limit.max_spend_usd} ({ad_limit.reason}).")

        # Check eligibility for allocation
        if scope.eligible != 1:
            continue
        if primary.status not in ("confirmed", "projected") or primary.value is None:
            continue
        if secondary.status != "confirmed" or secondary.meets_limit is not True:
            continue
        if min_confirmed_outcomes is not None and (total_outcomes is None or total_outcomes < min_confirmed_outcomes):
            continue
        if req.objective == "net_value" and primary.value <= 0:
            continue

        if ad_limit is not None and ad_limit.max_spend_usd is not None and ad_limit.max_spend_usd <= 0:
            continue

        scope_cap = scope.max_spend_usd if scope.max_spend_usd is not None else req.budget_usd
        ad_cap = ad_limit.max_spend_usd if (ad_limit is not None and ad_limit.max_spend_usd is not None) else scope_cap
        effective_ad_cap = min(scope_cap, ad_cap)
        if effective_ad_cap <= 0:
            continue

        if is_reservation_nv or is_no_partial_blocks:
            if ad_limit is None or ad_limit.max_spend_usd is None:
                continue
            block_price = ad_limit.max_spend_usd
            if block_price > req.budget_usd + 1e-9 or block_price > scope_cap + 1e-9:
                continue
            eligible_candidates.append(
                {
                    "ad_id": ad_id,
                    "scope_id": scope_id,
                    "rank_score": float(primary.value),
                    "ad_cap": block_price,
                    "is_single_block": True,
                }
            )
            continue

        # Standard ranking score: higher is better
        if req.objective == "cost_per_outcome":
            rank_score = -float(primary.value)
        elif req.objective == "net_value":
            rank_score = float(primary.value) / total_spend if total_spend > 0 else float(primary.value)
        else:  # max_confirmed_outcomes
            rank_score = float(primary.value) / total_spend if total_spend > 0 else float(primary.value)

        eligible_candidates.append(
            {
                "ad_id": ad_id,
                "scope_id": scope_id,
                "rank_score": rank_score,
                "ad_cap": effective_ad_cap,
                "is_single_block": False,
            }
        )

    eligible_candidates.sort(key=lambda c: c["rank_score"], reverse=True)
    remaining_budget = req.budget_usd
    remaining_scope_cap: dict[str, float] = {
        s.scope_id: (s.max_spend_usd if s.max_spend_usd is not None else req.budget_usd)
        for s in scopes
        if s.eligible == 1
    }

    allocations: list[AllocationRecord] = []
    for cand in eligible_candidates:
        if remaining_budget <= 1e-9:
            break
        sid = cand["scope_id"]
        avail_scope = remaining_scope_cap.get(sid, 0.0)
        if cand["is_single_block"]:
            alloc = cand["ad_cap"]
            if alloc <= remaining_budget + 1e-9 and alloc <= avail_scope + 1e-9:
                allocations.append(
                    AllocationRecord(
                        ad_variant_id=cand["ad_id"],
                        scope={"scope_id": sid},
                        allocation_usd=_clean_num(alloc),
                    )
                )
                remaining_budget -= alloc
                remaining_scope_cap[sid] = avail_scope - alloc
            break  # at most one complete block/reservation
        alloc = min(remaining_budget, avail_scope, cand["ad_cap"])
        if alloc > 1e-9:
            allocations.append(
                AllocationRecord(
                    ad_variant_id=cand["ad_id"],
                    scope={"scope_id": sid},
                    allocation_usd=_clean_num(alloc),
                )
            )
            remaining_budget -= alloc
            remaining_scope_cap[sid] = avail_scope - alloc

    return CaseCalculationResult(
        case_id=req.case_id,
        allocations=allocations,
        unallocated_budget_usd=_clean_num(remaining_budget),
        decision_metrics=decision_metrics,
        evidence_refs=used_evidence,
    )
