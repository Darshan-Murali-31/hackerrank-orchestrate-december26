from __future__ import annotations

from collections import defaultdict

from calculator import evaluate_case
from data_loader import DatasetStore
from models import CaseCalculationResult, MarketingRequest


def verify_plan(
    req: MarketingRequest,
    plan: CaseCalculationResult,
    store: DatasetStore,
) -> list[str]:
    """Check all hard constraints on a CaseCalculationResult. Returns list of violation messages."""
    violations: list[str] = []
    as_of = req.as_of

    scopes = {s.scope_id: s for s in store.case_scopes if s.case_id == req.case_id}
    dm_map = {(d.ad_variant_id, d.scope["scope_id"]): d for d in plan.decision_metrics}

    # 1. Budget conservation
    total_alloc = sum(float(a.allocation_usd) for a in plan.allocations)
    unalloc = float(plan.unallocated_budget_usd)
    if total_alloc < -1e-6 or unalloc < -1e-6:
        violations.append(f"{req.case_id}: negative allocation ({total_alloc}) or unallocated ({unalloc})")
    if abs((total_alloc + unalloc) - req.budget_usd) > 1e-4:
        violations.append(
            f"{req.case_id}: budget mismatch: alloc={total_alloc} + unalloc={unalloc} != {req.budget_usd}"
        )

    # 2. Per-scope & per-ad checks
    scope_totals: dict[str, float] = defaultdict(float)
    for alloc in plan.allocations:
        ad_id = alloc.ad_variant_id
        sid = alloc.scope["scope_id"]
        amt = float(alloc.allocation_usd)
        if amt <= 0:
            violations.append(f"{req.case_id}: non-positive allocation {amt} for ({ad_id}, {sid})")
        scope_totals[sid] += amt

        scope = scopes.get(sid)
        if scope is None:
            violations.append(f"{req.case_id}: scope {sid} not in case")
            continue
        if scope.eligible != 1:
            violations.append(f"{req.case_id}: funded ineligible scope {sid} (eligible={scope.eligible})")

        ad = store.ads.get(ad_id)
        if ad is None or ad.ad_source != "campaign" or ad.campaign_id != req.campaign_id:
            violations.append(f"{req.case_id}: funded invalid/peer/wrong-campaign ad {ad_id}")

        # Ad limit <= as_of
        limits = [
            l for l in store.ad_limits
            if l.scope_id == sid and l.ad_id == ad_id and l.effective_on <= as_of and l.reported_on <= as_of
        ]
        if limits:
            latest_lim = max(limits, key=lambda l: (l.effective_on, l.reported_on))
            if latest_lim.max_spend_usd is not None and amt > latest_lim.max_spend_usd + 1e-6:
                violations.append(
                    f"{req.case_id}: ({ad_id}, {sid}) alloc {amt} > ad_limit {latest_lim.max_spend_usd}"
                )

        # Decision metric checks (confirmed & passing)
        dm = dm_map.get((ad_id, sid))
        if dm is None:
            violations.append(f"{req.case_id}: funded ({ad_id}, {sid}) missing from decision_metrics")
        else:
            if dm.primary.status not in ("confirmed", "projected") or dm.primary.value is None:
                violations.append(f"{req.case_id}: funded ({ad_id}, {sid}) with primary.status={dm.primary.status}")
            if dm.secondary.status != "confirmed" or dm.secondary.meets_limit is not True:
                violations.append(
                    f"{req.case_id}: funded ({ad_id}, {sid}) with secondary.status={dm.secondary.status}, meets_limit={dm.secondary.meets_limit}"
                )

        # Check at least one delivery <= as_of exists
        dels = [
            d for d in store.deliveries
            if d.scope_id == sid and d.ad_id == ad_id and d.delivery_date <= as_of
        ]
        if not dels:
            violations.append(f"{req.case_id}: funded ({ad_id}, {sid}) has no delivery <= {as_of}")

    # 3. Shared scope cap check
    for sid, stot in scope_totals.items():
        scope = scopes.get(sid)
        if scope and scope.max_spend_usd is not None and stot > scope.max_spend_usd + 1e-6:
            violations.append(f"{req.case_id}: scope {sid} total {stot} > max_spend_usd {scope.max_spend_usd}")

    return violations


def main() -> None:
    store = DatasetStore("dataset")
    all_violations: list[str] = []
    for label, path in [
        ("sample_37", "dataset/sample_marketing_requests.csv"),
        ("scored_500", "dataset/marketing_requests.csv"),
    ]:
        reqs = store.load_requests(path)
        v_count = 0
        for req in reqs:
            plan = evaluate_case(req, store)
            vs = verify_plan(req, plan, store)
            if vs:
                v_count += len(vs)
                all_violations.extend(f"[{label}] {v}" for v in vs)
        print(f"{label}: {len(reqs)} cases checked, {v_count} violations")

    for v in all_violations[:20]:
        print("  VIOLATION:", v)


if __name__ == "__main__":
    main()
