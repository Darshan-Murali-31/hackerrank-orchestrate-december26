from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Literal, TypedDict

from google import genai
from google.genai import types
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from agent.creative_cache import CreativeCache
from agent.rate_limiter import RateLimitedCaller
from calculator import evaluate_case
from data_loader import DatasetStore
from models import CaseCalculationResult, MarketingRequest
from tools.retrieval import build_case_context, compute_test_feasibility, detect_question_requirements


PROMPT_VERSION = "v4_structured_arms_and_claims"


class CreativeRecSchema(BaseModel):
    ad_variant_id: str | None = None
    element: str
    reference: str | None = None
    proposed_change: str
    reason: str
    source_id: str


class ArmSpecSchema(BaseModel):
    ad_copy: str
    media_path: str
    start_ms: int | None = None
    end_ms: int | None = None
    cta: str


class ComparisonSchema(BaseModel):
    status: Literal["analyzed", "proposed"]
    comparison_id: str | None = None
    arms: list[str]
    control: ArmSpecSchema | None = None
    treatment: ArmSpecSchema | None = None
    varied: list[str]
    held_fixed: list[str]
    finding: str | None = None
    decision_rule: str | None = None


class NarrativeSchema(BaseModel):
    creative_recommendations: list[CreativeRecSchema]
    comparisons: list[ComparisonSchema]
    rationale: str


class AgentState(TypedDict, total=False):
    req: MarketingRequest
    calc_result: CaseCalculationResult
    context: dict[str, Any]
    test_feasibility: dict[str, Any] | None
    creative_notes: dict[str, str]
    retry_feedback: list[str]
    narrative: dict[str, Any]
    output_row: dict[str, Any]
    trace: dict[str, Any]


_CREATIVE_KEYWORDS = (
    "video", "image", "photo", "visual", "opening", "timestamp",
    "framing", "clip", "peer", "creative",
)


def _needs_media_inspection(req: MarketingRequest, context: dict[str, Any]) -> bool:
    ql = req.question.lower()
    if any(k in ql for k in _CREATIVE_KEYWORDS):
        # Only inspect media if there is at least one ad with media_path
        return any(a.get("media_path") for a in context["ads"])
    return False


def build_agent_graph(
    store: DatasetStore,
    caller: RateLimitedCaller,
    cache: CreativeCache,
    client: genai.Client,
    model_name: str = "gemini-3.5-flash-lite",
    traces_dir: str | Path = "code/evaluation/traces",
):
    traces_path = Path(traces_dir)
    traces_path.mkdir(parents=True, exist_ok=True)

    def compute_deterministic(state: AgentState) -> AgentState:
        req = state["req"]
        calc = evaluate_case(req, store)
        ctx = build_case_context(req, store)
        feas = compute_test_feasibility(req, float(calc.unallocated_budget_usd))
        return {
            "calc_result": calc,
            "context": ctx,
            "test_feasibility": feas,
        }

    def inspect_creatives(state: AgentState) -> AgentState:
        req = state["req"]
        ctx = state["context"]
        notes: dict[str, str] = {}
        if _needs_media_inspection(req, ctx):
            # Inspect unique media_paths for ads in eligible scopes or referenced peer deliveries
            ql = req.question.lower()
            elig_sids = {s["scope_id"] for s in ctx["scopes"] if s["eligible"] == 1}
            relevant_ad_ids = {
                d["ad_id"] for d in ctx["deliveries"]
                if d["scope_id"] in elig_sids or d["delivery_id"] in ql
            }
            for ad in ctx["ads"]:
                if ad["ad_id"] in relevant_ad_ids and ad.get("media_path"):
                    mp = ad["media_path"]
                    # Skip video API call if video_segment_metrics already exist for this ad and question only asks about segments
                    notes[ad["ad_id"]] = cache.get_or_inspect(mp, client, caller)
        return {"creative_notes": notes}

    def generate_narrative(state: AgentState) -> AgentState:
        req = state["req"]
        calc = state["calc_result"]
        ctx = state["context"]
        feas = state["test_feasibility"]
        cnotes = state.get("creative_notes", {})

        reqs_flags = detect_question_requirements(req, ctx)

        payload = {
            "request": req.model_dump(),
            "question_requirements": reqs_flags,
            "brief": ctx["brief"],
            "deterministic_allocations": [a.model_dump() for a in calc.allocations],
            "deterministic_unallocated_budget_usd": calc.unallocated_budget_usd,
            "deterministic_decision_metrics": [d.model_dump() for d in calc.decision_metrics],
            "deterministic_test_feasibility": feas,
            "scopes": ctx["scopes"],
            "ads": ctx["ads"],
            "ad_limits": ctx["ad_limits"],
            "ab_tests": ctx["ab_tests"],
            "arm_summaries": ctx["arm_summaries"],
            "video_segments": ctx["video_segments"],
            "creative_inspections": cnotes,
            "valid_source_ids": ctx["valid_source_ids"],
        }

        system_prompt = (
            "You are a marketing analytics agent. All budget allocations, metrics, spend caps, "
            "and test feasibility numbers have already been computed deterministically. "
            "Your job is ONLY to produce: creative_recommendations, comparisons, and rationale.\n"
            "STRICT RULES:\n"
            "1. ANSWER EVERY REQUESTED ITEM: Check `question_requirements`: if `needs_trial_finding` is true, include "
            "status='analyzed' for each ab_tests comparison_id; if `needs_creative_idea` is true, include at least one "
            "creative_recommendation; if `needs_proposed_test` is true, include a status='proposed' comparison; if "
            "`needs_peer_benchmark` is true, state in `rationale` 'Yes' or 'No', compare goal, audience, and measurement window "
            "field by field, and state the target metric if Yes; if `needs_claim_verification` is true, quote the claim from its "
            "source in `rationale` and state 'confirmed', 'not confirmed', or 'unverifiable' with exact numbers.\n"
            "2. NEVER alter or contradict deterministic_allocations, deterministic_unallocated_budget_usd, "
            "deterministic_decision_metrics, or deterministic_test_feasibility.\n"
            "3. Every source_id in creative_recommendations MUST come verbatim from valid_source_ids.\n"
            "4. Every number you mention in rationale, finding, reason, or decision_rule MUST match deterministic_decision_metrics, "
            "deliveries, outcome_reports, secondary_reports, ad_limits, video_segments, or deterministic_test_feasibility. "
            "NEVER make unquantified performance claims—always cite exact observed numbers.\n"
            "5. PEER ADS: When referencing a peer ad (ad_source=='peer'), NEVER transfer the peer's offer, price, discount "
            "(e.g. '40% off'), or promotional claim, AND NEVER copy peer wording (4+ consecutive words from peer ad_copy) into "
            "client copy or proposed_change. Borrow ONLY the structural creative idea.\n"
            "6. CREATIVE EDITS MUST DIFFER FROM CURRENT AD: `proposed_change` MUST propose an actual change that differs from "
            "what `ad_variant_id` already does in its `ad_copy`, `media_path`, or `video_segment_windows`. Cite exact timestamps, "
            "segment data (playbacks/cta_clicks/cta_rate_pct), image details from creative_inspections, or exact copy lines.\n"
            "7. ANALYZED COMPARISONS: In `varied`, state what actually differed between the arms using `arm_summaries` "
            "(for video, the exact playback window of each arm). Give a single element credit ONLY if ab_tests isolated it.\n"
            "8. PROPOSED TESTS: For status='proposed', MUST populate structured `control` and `treatment` (each with `ad_copy`, "
            "`media_path`, `start_ms`, `end_ms`, `cta`). EXACTLY ONE field may differ between `control` and `treatment`, and the "
            "new value in `treatment` MUST be written out in full (e.g. full rewritten ad_copy, NOT a meta-description like "
            "'updated copy' or 'modified with...'). Also populate `arms` with concrete Control/Treatment strings, `varied` with 1 "
            "element, `held_fixed` with >=2 conditions, and `decision_rule` with numeric thresholds on BOTH primary and secondary metrics.\n"
            "9. RATIONALE: Clearly distinguish the request's budget (`budget_usd`, `allocation_usd`, `unallocated_budget_usd`) from "
            "historical `spend_usd` in `decision_metrics`.\n"
            "10. VIDEO SEGMENT RATES: Compare video segments by **rate** (`cta_rate_pct = cta_clicks / playbacks_at_start`), NOT raw "
            "`cta_clicks` counts. Any untested segment edit MUST be proposed as a future A/B test, never treated as already proven."
        )

        retry_feedback = state.get("retry_feedback")
        user_contents: list[Any] = [system_prompt, json.dumps(payload, ensure_ascii=False)]
        if retry_feedback:
            user_contents.append(
                "PREVIOUS OUTPUT FAILED VALIDATION. Fix every issue below and return valid JSON:\n"
                + "\n".join(f"- {iss}" for iss in retry_feedback)
            )

        resp = caller.call_with_retry(
            model_name,
            lambda: client.models.generate_content(
                model=model_name,
                contents=user_contents,
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    response_mime_type="application/json",
                    response_schema=NarrativeSchema,
                ),
            ),
        )
        parsed = json.loads(resp.text)
        return {"narrative": parsed}

    def finalize_and_trace(state: AgentState) -> AgentState:
        req = state["req"]
        calc = state["calc_result"]
        ctx = state["context"]
        feas = state["test_feasibility"]
        nar = state["narrative"]

        # Enforce deterministic test_feasibility fields on proposed comparisons & drop invalid analyzed comparisons
        valid_ab_ids = {ab["comparison_id"] for ab in ctx.get("ab_tests", [])}
        comps = []
        for c in nar.get("comparisons", []):
            c_out = {k: v for k, v in c.items() if v is not None}
            if c.get("status") == "analyzed":
                if c.get("comparison_id") not in valid_ab_ids:
                    continue
            elif c.get("status") == "proposed":
                c_out["comparison_id"] = None
                ctrl = c_out.get("control")
                trt = c_out.get("treatment")
                if isinstance(ctrl, dict) and isinstance(trt, dict):
                    def _fmt_arm(lbl: str, sp: dict) -> str:
                        win = f" [{sp['start_ms']}-{sp['end_ms']}ms]" if sp.get("start_ms") is not None else ""
                        return f"{lbl}: copy=\"{sp.get('ad_copy','')}\" media={sp.get('media_path','')}{win} cta=\"{sp.get('cta','')}\""
                    c_out["arms"] = [_fmt_arm("Control", ctrl), _fmt_arm("Treatment", trt)]
                rule = c_out.get("decision_rule") or ""
                lim_s = str(int(req.secondary_limit_pct)) if abs(req.secondary_limit_pct - int(req.secondary_limit_pct)) < 1e-9 else str(req.secondary_limit_pct)
                if lim_s not in rule and str(req.secondary_limit_pct) not in rule:
                    c_out["decision_rule"] = (rule.rstrip(".") + f" while keeping {req.secondary_metric} {req.secondary_operator} {req.secondary_limit_pct}%.").strip()
                if feas is not None:
                    c_out["estimated_cost_usd"] = feas["estimated_cost_usd"]
                    c_out["available_for_test_usd"] = feas["available_for_test_usd"]
                    c_out["fits_budget"] = feas["fits_budget"]
                    if feas["fits_deadline"] is not None:
                        c_out["fits_deadline"] = feas["fits_deadline"]
            comps.append(c_out)

        crecs = [
            {k: v for k, v in cr.items() if v is not None or k == "ad_variant_id"}
            for cr in nar.get("creative_recommendations", [])
        ]

        # Build evidence_refs_json deterministically from calculator records + ab_tests + video_segments + creative sources
        ev_refs: list[dict[str, str]] = list(calc.evidence_refs)
        seen_ids = {e["source_id"] for e in ev_refs}
        for ab in ctx.get("arm_summaries", []):
            cid = ab["comparison_id"]
            if cid not in seen_ids:
                seen_ids.add(cid)
                ev_refs.append({"source_id": cid, "detail": f"Completed A/B comparison {cid} across deliveries {ab['delivery_ids']}."})
        for vs in ctx.get("video_segments", []):
            vsid = vs["segment_report_id"]
            if vsid not in seen_ids:
                seen_ids.add(vsid)
                ev_refs.append({"source_id": vsid, "detail": f"Video segment {vs['segment_start_ms']}-{vs['segment_end_ms']}ms ({vs['delivery_id']}): {vs['playbacks_at_start']}->{vs['playbacks_at_end']} playbacks, {vs['cta_clicks']} CTA clicks."})
        ads_by_id = {a["ad_id"]: a for a in ctx.get("ads", [])}
        for cr in crecs:
            sid = cr.get("source_id")
            if sid and sid not in seen_ids and sid in set(ctx["valid_source_ids"]):
                seen_ids.add(sid)
                if sid in ads_by_id:
                    ev_refs.append({"source_id": sid, "detail": f"Ad {sid} ({ads_by_id[sid]['ad_source']}): media={ads_by_id[sid]['media_path']}."})
                else:
                    ev_refs.append({"source_id": sid, "detail": f"Creative reference source {sid}."})

        clean_rationale = " ".join((nar.get("rationale") or "").split())
        output_row = {
            "case_id": req.case_id,
            "allocations_json": json.dumps([a.model_dump() for a in calc.allocations], separators=(",", ":"), ensure_ascii=False),
            "unallocated_budget_usd": calc.unallocated_budget_usd,
            "decision_metrics_json": json.dumps([d.model_dump() for d in calc.decision_metrics], separators=(",", ":"), ensure_ascii=False),
            "creative_recommendations_json": json.dumps(crecs, separators=(",", ":"), ensure_ascii=False),
            "comparisons_json": json.dumps(comps, separators=(",", ":"), ensure_ascii=False),
            "evidence_refs_json": json.dumps(ev_refs, separators=(",", ":"), ensure_ascii=False),
            "rationale": clean_rationale,
        }

        trace_obj = {
            "case_id": req.case_id,
            "campaign_id": req.campaign_id,
            "as_of": req.as_of,
            "deterministic": {
                "allocations": [a.model_dump() for a in calc.allocations],
                "unallocated_budget_usd": calc.unallocated_budget_usd,
                "decision_metrics": [d.model_dump() for d in calc.decision_metrics],
                "test_feasibility": feas,
            },
            "creative_inspections_keys": list(state.get("creative_notes", {}).keys()),
            "output_row": output_row,
        }
        (traces_path / f"{req.case_id}.json").write_text(
            json.dumps(trace_obj, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return {"output_row": output_row, "trace": trace_obj}

    builder = StateGraph(AgentState)
    builder.add_node("compute_deterministic", compute_deterministic)
    builder.add_node("inspect_creatives", inspect_creatives)
    builder.add_node("generate_narrative", generate_narrative)
    builder.add_node("finalize_and_trace", finalize_and_trace)

    builder.add_edge(START, "compute_deterministic")
    builder.add_edge("compute_deterministic", "inspect_creatives")
    builder.add_edge("inspect_creatives", "generate_narrative")
    builder.add_edge("generate_narrative", "finalize_and_trace")
    builder.add_edge("finalize_and_trace", END)

    return builder.compile()
