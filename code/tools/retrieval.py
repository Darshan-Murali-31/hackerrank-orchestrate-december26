from __future__ import annotations

import re
from collections import defaultdict
from datetime import datetime
from typing import Any

from data_loader import DatasetStore
from models import MarketingRequest

_DELIVERY_REF_RE = re.compile(r"\b(delivery_\d+)\b")
_ARM_COST_RE = re.compile(r"\$(\d+(?:\.\d+)?)\s*(?:of media\s*)?per\s*(?:proposed test\s*)?arm", re.IGNORECASE)
_SETUP_FEE_RE = re.compile(r"\$(\d+(?:\.\d+)?)\s*setup fee", re.IGNORECASE)
_DEADLINE_MONTH_RE = re.compile(
    r"\b(January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{1,2})\b",
    re.IGNORECASE,
)


def _clean_num(val: float) -> float | int:
    if abs(val - round(val)) < 1e-9:
        return int(round(val))
    return round(val, 2)


def detect_question_requirements(req: MarketingRequest, ctx: dict[str, Any]) -> dict[str, bool]:
    """Detect which output elements the request question asks for."""
    ql = req.question.lower()
    needs_trial_finding = bool(ctx.get("ab_tests"))
    needs_proposed_test = bool(
        re.search(
            r"(propose\s+(?:a|an|one)\s+(?:follow-up\s+)?(?:a/b\s+)?test"
            r"|propose\s+a\s+next\s+edit"
            r"|recommend\s+(?:a|an)\s+(?:[\w-]+\s+)?a/b\s+test"
            r"|draft\s+a\s+controlled\s+test"
            r"|design\s+(?:a\s+comparison|a\s+useful\s+next\s+test|the\s+next\s+test)"
            r"|specify\s+the\s+comparison"
            r"|how\s+would\s+you\s+test"
            r"|what\s+to\s+test\s+next"
            r"|follow-up\s+test"
            r"|test\s+next)",
            ql,
        )
    )
    needs_creative_idea = needs_proposed_test or bool(
        re.search(
            r"(creative\s+(?:edit|idea)"
            r"|suggest\s+(?:one\s+idea|a\s+[\w\s]+edit|an\s+edit)"
            r"|opening-shot\s+test"
            r"|size\s+cue"
            r"|booking\s+cue"
            r"|rewritten"
            r"|new\s+creative"
            r"|revise\s+the\s+next\s+creative"
            r"|propose\s+a\s+next\s+edit)",
            ql,
        )
    )
    needs_peer_benchmark = any(
        p in ql for p in ("engagement target", "usable benchmark", "peer")
    )
    needs_claim_verification = any(
        p in ql for p in ("performance deck", "approval sheet", "reviewer copied")
    )
    return {
        "needs_trial_finding": needs_trial_finding,
        "needs_proposed_test": needs_proposed_test,
        "needs_creative_idea": needs_creative_idea,
        "needs_peer_benchmark": needs_peer_benchmark,
        "needs_claim_verification": needs_claim_verification,
    }


def compute_test_feasibility(req: MarketingRequest, unallocated_budget_usd: float) -> dict[str, Any] | None:
    """Deterministically compute proposed A/B test cost, available budget, and deadline feasibility."""
    arm_m = _ARM_COST_RE.search(req.question)
    fee_m = _SETUP_FEE_RE.search(req.question)
    if not arm_m and not fee_m:
        return None

    per_arm = float(arm_m.group(1)) if arm_m else 0.0
    setup_fee = float(fee_m.group(1)) if fee_m else 0.0
    estimated_cost = 2 * per_arm + setup_fee
    available = float(unallocated_budget_usd)
    fits_budget = estimated_cost <= available + 1e-9

    fits_deadline: bool | None = None
    dm = _DEADLINE_MONTH_RE.search(req.question)
    if dm:
        # Check if stated test result date is before/after typical 7-day + delivery window from as_of
        year = int(req.as_of[:4])
        try:
            target_dt = datetime.strptime(f"{dm.group(1)} {dm.group(2)} {year}", "%B %d %Y")
            as_of_dt = datetime.strptime(req.as_of, "%Y-%m-%d")
            # At least 7 days needed for delivery + 7-day review window unless shorter
            fits_deadline = (target_dt - as_of_dt).days >= 7
        except ValueError:
            fits_deadline = None

    return {
        "per_arm_usd": _clean_num(per_arm),
        "setup_fee_usd": _clean_num(setup_fee),
        "estimated_cost_usd": _clean_num(estimated_cost),
        "available_for_test_usd": _clean_num(available),
        "fits_budget": fits_budget,
        "fits_deadline": fits_deadline,
    }


def build_case_context(req: MarketingRequest, store: DatasetStore) -> dict[str, Any]:
    """Retrieve all as_of-filtered evidence for a request, plus valid source_ids."""
    as_of = req.as_of
    brief = store.briefs.get(req.campaign_id, "")
    scopes = [s for s in store.case_scopes if s.case_id == req.case_id]
    scope_ids = {s.scope_id for s in scopes}

    deliveries = [d for d in store.deliveries if d.scope_id in scope_ids and d.delivery_date <= as_of]
    # Include peer deliveries explicitly referenced in question
    ref_del_ids = set(_DELIVERY_REF_RE.findall(req.question))
    peer_deliveries = [
        d for d in store.deliveries
        if d.delivery_id in ref_del_ids and d.delivery_date <= as_of and d.scope_id not in scope_ids
    ]
    all_deliveries = deliveries + peer_deliveries
    del_ids = {d.delivery_id for d in all_deliveries}

    ad_ids = {d.ad_id for d in all_deliveries}
    # Also include peer ads from same brand/campaign if any
    ads = [store.ads[aid].model_dump() for aid in sorted(ad_ids) if aid in store.ads]

    outcome_reports = [
        o.model_dump() for o in store.outcome_reports
        if o.delivery_id in del_ids and o.reported_on <= as_of
    ]
    secondary_reports = [
        s.model_dump() for s in store.secondary_reports
        if s.delivery_id in del_ids and s.reported_on <= as_of
    ]
    ad_limits = [
        l.model_dump() for l in store.ad_limits
        if l.scope_id in scope_ids and l.effective_on <= as_of and l.reported_on <= as_of
    ]
    ab_tests = [
        a.model_dump() for a in store.ab_tests
        if a.delivery_id in del_ids and a.reported_on <= as_of
    ]
    video_segments = []
    for v in store.video_segments:
        if v.delivery_id in del_ids and v.reported_on <= as_of:
            vd = v.model_dump()
            vd["cta_rate_pct"] = round(v.cta_clicks / v.playbacks_at_start * 100.0, 2) if v.playbacks_at_start > 0 else 0.0
            vd["completion_rate_pct"] = round(v.playbacks_at_end / v.playbacks_at_start * 100.0, 2) if v.playbacks_at_start > 0 else 0.0
            video_segments.append(vd)

    # Pool A/B test arm details for comparison explanations (including video playback windows)
    del_by_id = {d.delivery_id: d for d in all_deliveries}
    vseg_by_del: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for v in video_segments:
        vseg_by_del[v["delivery_id"]].append(v)

    ab_grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for ab in ab_tests:
        ab_grouped[(ab["comparison_id"], ab["arm_id"])].append(ab)

    arm_summaries: list[dict[str, Any]] = []
    for (comp_id, arm_id), rows in sorted(ab_grouped.items()):
        dids = [r["delivery_id"] for r in rows]
        ad_ids_arm = sorted({del_by_id[did].ad_id for did in dids if did in del_by_id})
        ads_arm = [store.ads[aid].model_dump() for aid in ad_ids_arm if aid in store.ads]
        segs_arm = []
        for did in dids:
            for s in vseg_by_del.get(did, []):
                s_start = f"{s['segment_start_ms'] // 60000:02d}:{(s['segment_start_ms'] // 1000) % 60:02d}"
                s_end = f"{s['segment_end_ms'] // 60000:02d}:{(s['segment_end_ms'] // 1000) % 60:02d}"
                segs_arm.append(f"{s['segment_report_id']}: {s_start}-{s_end} ({s['segment_start_ms']}-{s['segment_end_ms']}ms, starts={s['playbacks_at_start']}, ends={s['playbacks_at_end']}, cta_clicks={s['cta_clicks']}, cta_rate={s['cta_rate_pct']}%)")
        arm_summaries.append({
            "comparison_id": comp_id,
            "arm_id": arm_id,
            "delivery_ids": dids,
            "ad_ids": ad_ids_arm,
            "ad_copies": [a["ad_copy"] for a in ads_arm],
            "media_paths": [a["media_path"] for a in ads_arm],
            "video_starts": [del_by_id[did].video_starts for did in dids if did in del_by_id],
            "video_segment_windows": segs_arm,
            "changed_element": rows[0]["changed_element"],
            "held_fixed": rows[0]["held_fixed"],
        })

    valid_source_ids: set[str] = {req.case_id, req.campaign_id}
    valid_source_ids.update(s.scope_id for s in scopes)
    valid_source_ids.update(d.delivery_id for d in all_deliveries)
    valid_source_ids.update(ad_ids)
    valid_source_ids.update(o["report_id"] for o in outcome_reports)
    valid_source_ids.update(s["report_id"] for s in secondary_reports)
    valid_source_ids.update(l["limit_id"] for l in ad_limits)
    valid_source_ids.update(ab["comparison_id"] for ab in ab_tests)
    valid_source_ids.update(v["segment_report_id"] for v in video_segments)

    return {
        "brief": brief,
        "scopes": [s.model_dump() for s in scopes],
        "deliveries": [d.model_dump() for d in all_deliveries],
        "ads": ads,
        "outcome_reports": outcome_reports,
        "secondary_reports": secondary_reports,
        "ad_limits": ad_limits,
        "ab_tests": ab_tests,
        "arm_summaries": arm_summaries,
        "video_segments": video_segments,
        "valid_source_ids": sorted(valid_source_ids),
    }
