from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.creative_cache import INSPECTION_VERSION
from calculator import evaluate_case
from data_loader import DatasetStore
from models import MarketingRequest
from tools.retrieval import build_case_context, compute_test_feasibility, detect_question_requirements
from verifier import verify_plan

_TS_RANGE_RE = re.compile(r"(\d{1,2}):(\d{2})\s*[–-]\s*(\d{1,2}):(\d{2})")
_OFFER_NUM_RE = re.compile(r"(\d+(?:\.\d+)?\s*%|\$\s*\d+(?:\.\d+)?)")
_UNQUANT_CLAIM_RE = re.compile(
    r"\b(drives?|strong|higher|better|improved|boosts?)\s+(engagement|performance|clicks|conversions|ctr)\b",
    re.IGNORECASE,
)


_META_COPY_RE = re.compile(
    r"^(updated|modified|revised|new\s+(?:ad\s+)?(?:copy|text|headline|line)|add|insert|change|replace|emphasiz|includ)\b",
    re.IGNORECASE,
)


def _has_peer_wording_copy(text: str, peer_copies: list[str]) -> str | None:
    """Return copied 4-gram if text copies 4+ consecutive words from any peer ad_copy."""
    text_words = re.findall(r"[a-z0-9']+", text.lower())
    if len(text_words) < 4:
        return None
    text_4grams = {" ".join(text_words[i : i + 4]) for i in range(len(text_words) - 3)}
    for pc in peer_copies:
        pw = re.findall(r"[a-z0-9']+", pc.lower())
        for i in range(len(pw) - 3):
            gram = " ".join(pw[i : i + 4])
            if gram in text_4grams:
                return gram
    return None


def _token_overlap_ok(ref_txt: str, source_text: str) -> bool:
    """Check that significant words from ref_txt appear in source_text."""
    words = [w for w in re.findall(r"[a-zA-Z0-9]{4,}", ref_txt.lower())]
    if not words:
        return True
    src_l = source_text.lower()
    hits = sum(1 for w in words if w in src_l)
    return hits >= max(1, len(words) // 2)


def evaluate_output_row(
    req: MarketingRequest,
    row: dict[str, Any],
    store: DatasetStore,
    creative_cache_data: dict[str, str] | None = None,
) -> tuple[str, list[str]]:
    """Evaluate one generated CSV row against deterministic rules, source_ids, and creative evidence."""
    issues: list[str] = []
    calc = evaluate_case(req, store)
    ctx = build_case_context(req, store)
    feas = compute_test_feasibility(req, float(calc.unallocated_budget_usd))
    valid_ids = set(ctx["valid_source_ids"])
    ads_by_id = {a["ad_id"]: a for a in ctx["ads"]}

    # 1. Verify deterministic invariants
    issues.extend(verify_plan(req, calc, store))

    # 2. Check allocations_json, unallocated_budget_usd, decision_metrics_json match calculator
    row_allocs = json.loads(row["allocations_json"])
    calc_allocs = [a.model_dump() for a in calc.allocations]
    if row_allocs != calc_allocs:
        issues.append("allocations_json does not match deterministic calculator")

    if abs(float(row["unallocated_budget_usd"]) - float(calc.unallocated_budget_usd)) > 1e-6:
        issues.append("unallocated_budget_usd does not match deterministic calculator")

    row_dm = json.loads(row["decision_metrics_json"])
    calc_dm = [d.model_dump() for d in calc.decision_metrics]
    if row_dm != calc_dm:
        issues.append("decision_metrics_json does not match deterministic calculator")

    # 3. Check evidence_refs_json source_ids exist, were available at as_of, and cover calculator records
    ev_refs = json.loads(row["evidence_refs_json"])
    if not ev_refs:
        issues.append("evidence_refs_json is empty")
    ev_ids = {ref.get("source_id") for ref in ev_refs}
    for ref in ev_refs:
        sid = ref.get("source_id")
        if sid not in valid_ids:
            issues.append(f"unsupported or post-as_of evidence source_id: {sid}")
    required_calc_ids = {e["source_id"] for e in calc.evidence_refs}
    missing_calc_ids = required_calc_ids - ev_ids
    if missing_calc_ids:
        issues.append(f"evidence_refs_json missing calculator records: {sorted(missing_calc_ids)[:5]}")

    # 4. Check question completeness & comparisons_json
    req_flags = detect_question_requirements(req, ctx)
    ab_by_comp = {a["comparison_id"]: a for a in ctx["ab_tests"]}
    arms_by_comp: dict[str, list[dict[str, Any]]] = {}
    for arm in ctx.get("arm_summaries", []):
        arms_by_comp.setdefault(arm["comparison_id"], []).append(arm)

    comps = json.loads(row["comparisons_json"])
    if req_flags["needs_trial_finding"] and not any(c.get("status") == "analyzed" for c in comps):
        issues.append("question requires trial finding, but comparisons_json has no status='analyzed' entry")
    if req_flags["needs_proposed_test"] and not any(c.get("status") == "proposed" for c in comps):
        issues.append("question requires proposing a next test, but comparisons_json has no status='proposed' entry")

    lim_int_str = str(int(req.secondary_limit_pct)) if abs(req.secondary_limit_pct - int(req.secondary_limit_pct)) < 1e-9 else str(req.secondary_limit_pct)
    for c in comps:
        if c.get("status") == "analyzed":
            cid = c.get("comparison_id")
            if cid not in valid_ids:
                issues.append(f"invalid/post-as_of comparison_id: {cid}")
            elif cid in ab_by_comp:
                varied_txt = " ".join(c.get("varied", []))
                varied_l = varied_txt.lower()
                changed = ab_by_comp[cid].get("changed_element", "").lower()
                if "changed the presentation" in changed and (
                    "only" in varied_l or (len(c.get("varied", [])) == 1 and any(w in varied_l for w in ("button", "color", "font", "size")) and "presentation" not in varied_l)
                ):
                    issues.append(f"unisolated single-element credit for multi/generic comparison {cid}")
                if "changed the presentation" in varied_l and len(varied_txt) < 120:
                    issues.append(f"analyzed comparison {cid} varied field uses vague boilerplate without concrete arm differences")
                comp_arms = arms_by_comp.get(cid, [])
                has_vseg = any(a.get("video_segment_windows") for a in comp_arms)
                if has_vseg:
                    combined = varied_l + " " + (c.get("finding") or "").lower()
                    if not (_TS_RANGE_RE.search(combined) or "ms" in combined or "playback" in combined or "window" in combined):
                        issues.append(f"video comparison {cid} missing playback window details")
        elif c.get("status") == "proposed":
            arms = c.get("arms") or []
            ctrl = c.get("control")
            trt = c.get("treatment")
            varied = c.get("varied") or []
            held = c.get("held_fixed") or []
            rule = c.get("decision_rule") or ""
            if not isinstance(ctrl, dict) or not isinstance(trt, dict):
                issues.append("proposed test missing structured control/treatment fields")
            else:
                diffs = []
                if (ctrl.get("ad_copy") or "") != (trt.get("ad_copy") or ""):
                    diffs.append("ad_copy")
                    t_copy = (trt.get("ad_copy") or "").strip()
                    if len(t_copy) < 15 or _META_COPY_RE.search(t_copy):
                        issues.append(f"proposed test treatment.ad_copy must be written out in full, not described: {t_copy!r}")
                if (ctrl.get("media_path") or "") != (trt.get("media_path") or ""):
                    diffs.append("media_path")
                if (ctrl.get("start_ms"), ctrl.get("end_ms")) != (trt.get("start_ms"), trt.get("end_ms")):
                    diffs.append("playback_window")
                if (ctrl.get("cta") or "") != (trt.get("cta") or ""):
                    diffs.append("cta")
                if len(diffs) != 1:
                    issues.append(f"proposed test must differ in exactly 1 structured field (got {diffs})")
            if len(arms) < 2 or any(len(str(a).strip()) < 15 for a in arms):
                issues.append(f"proposed test arms must describe concrete control and treatment (got {arms})")
            if len(varied) != 1:
                issues.append(f"proposed test must have exactly 1 changed element in varied (got {len(varied)})")
            if len(held) < 2:
                issues.append(f"proposed test must list >=2 fixed conditions in held_fixed (got {len(held)})")
            if not rule or (lim_int_str not in rule and str(req.secondary_limit_pct) not in rule):
                issues.append("proposed test decision_rule missing numeric secondary limit")
            if not re.search(r"(?:cost|net value|outcomes|rate).*?(?:<=|>=|<|>|lower|higher|below|above|\$?\d)", rule, re.I):
                issues.append("proposed test decision_rule missing primary metric rule")
            if feas is not None:
                for k in ("estimated_cost_usd", "available_for_test_usd", "fits_budget"):
                    if c.get(k) != feas.get(k):
                        issues.append(f"proposed comparison {k}={c.get(k)} != calculator {feas.get(k)}")

    # 5. Check creative_recommendations_json
    crecs = json.loads(row["creative_recommendations_json"])
    if req_flags["needs_creative_idea"] and not crecs:
        issues.append("question requests creative edit/idea, but creative_recommendations_json is empty")
    vsegs = ctx["video_segments"]
    max_seg_ms = max((v["segment_end_ms"] for v in vsegs), default=None)

    for cr in crecs:
        sid = cr.get("source_id")
        if sid and sid not in valid_ids:
            issues.append(f"unsupported creative source_id: {sid}")
        ref_txt = cr.get("reference") or ""
        prop_txt = cr.get("proposed_change") or ""
        reason_txt = cr.get("reason") or ""
        ts_m = _TS_RANGE_RE.search(ref_txt)
        ad_id = cr.get("ad_variant_id")
        client_ad = ads_by_id.get(ad_id or "")
        src_ad = ads_by_id.get(sid or "") or client_ad
        mp = (src_ad or {}).get("media_path") or ""
        cached = (creative_cache_data or {}).get(f"{INSPECTION_VERSION}:{mp}") or (creative_cache_data or {}).get(mp, "")

        # Edit must differ from what the ad already does
        prop_l = prop_txt.strip().lower()
        if prop_l.startswith(("maintain the currently", "keep the current", "keep using the current")):
            issues.append(f"creative recommendation does not propose an actual change: {prop_txt!r}")

        # Peer offer/discount & verbatim wording copy check
        peer_copies = [a.get("ad_copy") or "" for a in ctx["ads"] if a.get("ad_source") == "peer" and a.get("ad_copy")]
        if peer_copies:
            copied = _has_peer_wording_copy(prop_txt, peer_copies)
            if copied:
                issues.append(f"peer wording copied into client recommendation: {copied!r}")
        if src_ad and src_ad.get("ad_source") == "peer":
            client_text = (ctx["brief"] + " " + ((client_ad or {}).get("ad_copy") or "")).lower()
            for offer_m in _OFFER_NUM_RE.findall(prop_txt):
                if offer_m.lower().replace(" ", "") not in client_text.replace(" ", ""):
                    issues.append(f"peer offer/discount {offer_m!r} transferred to client ad {ad_id} without brief/ad support")

        # Unquantified performance claim check
        if _UNQUANT_CLAIM_RE.search(reason_txt) and not re.search(r"\d", reason_txt):
            issues.append(f"unquantified performance claim in reason without numbers: {reason_txt!r}")

        if ts_m:
            start_ms = (int(ts_m.group(1)) * 60 + int(ts_m.group(2))) * 1000
            end_ms = (int(ts_m.group(3)) * 60 + int(ts_m.group(4))) * 1000
            if end_ms <= start_ms:
                issues.append(f"invalid timestamp range {ref_txt}")
            elif max_seg_ms is not None and end_ms > max_seg_ms + 1000:
                issues.append(f"creative timestamp {ref_txt} exceeds observed video_segment_metrics ({max_seg_ms}ms)")
            elif max_seg_ms is None and cached:
                ts_norm = f"{int(ts_m.group(1))}:{ts_m.group(2)}"
                ts_pad = f"{int(ts_m.group(1)):02d}:{ts_m.group(2)}"
                if ts_norm not in cached and ts_pad not in cached:
                    issues.append(f"creative timestamp {ref_txt} not found in cached video inspection")
            # Video segment edit must cite segment data (rate/numbers) or visible detail from cached media at that timestamp
            has_num = bool(re.search(r"\d", reason_txt))
            has_vis = bool(cached and _token_overlap_ok(prop_txt, cached))
            if not (has_num or has_vis):
                issues.append("video segment edit missing segment data or specific visible detail")
            # If cached video breakdown exists, verify described scene words against cached frames
            if cached and prop_txt and not _token_overlap_ok(prop_txt, cached) and not any(w in prop_txt.lower() for w in ("cta", "playback", "segment", "window")):
                issues.append(f"video scene description in {prop_txt!r} not verified against cached video frames")
        elif ref_txt and (src_ad is not None or client_ad is not None) and ref_txt not in valid_ids:
            combined_copy = "\n".join([
                (src_ad or {}).get("ad_copy") or "",
                (src_ad or {}).get("cta") or "",
                (client_ad or {}).get("ad_copy") or "",
                (client_ad or {}).get("cta") or "",
            ])
            if ref_txt != mp and ref_txt not in combined_copy:
                if not cached or not _token_overlap_ok(ref_txt, cached):
                    issues.append(f"creative reference {ref_txt!r} not grounded in ad_copy or cached media")

    # 6. Check peer benchmark & claim verification in rationale
    rat_l = (row.get("rationale") or "").lower()
    if req_flags.get("needs_peer_benchmark"):
        if not re.search(r"\b(yes|no)\b", rat_l):
            issues.append("peer target question requires explicit 'Yes' or 'No' in rationale")
        if not all(w in rat_l for w in ("goal", "audience", "window")):
            issues.append("peer target question requires field-by-field comparison of goal, audience, and window")
        if re.search(r"\byes\b", rat_l) and not re.search(r"\d", rat_l):
            issues.append("peer target 'Yes' requires numeric target in rationale")
    if req_flags.get("needs_claim_verification"):
        if not re.search(r"\b(confirmed|not confirmed|unverifiable)\b", rat_l):
            issues.append("claim check requires stating 'confirmed', 'not confirmed', or 'unverifiable' in rationale")
        if not re.search(r"\d", rat_l):
            issues.append("claim check requires supporting numbers in rationale")

    verdict = "PASS" if not issues else "FAIL"
    return verdict, issues


def evaluate_csv(
    requests_csv: str | Path,
    output_csv: str | Path,
    report_md: str | Path = "code/evaluation/evaluation.md",
    case_ids_filter: set[str] | None = None,
) -> dict[str, Any]:
    store = DatasetStore("dataset")
    reqs = {r.case_id: r for r in store.load_requests(requests_csv)}
    cache_file = Path("code/.cache/creative_cache.json")
    cache_data = json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.exists() else {}

    with open(output_csv, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    if case_ids_filter is not None:
        rows = [r for r in rows if r["case_id"] in case_ids_filter]

    lines = [
        "# Evaluation Report",
        "",
        "| `case_id` | Verdict | Issues / Notes |",
        "| --- | --- | --- |",
    ]
    passed = 0
    for row in rows:
        cid = row["case_id"]
        req = reqs[cid]
        verdict, issues = evaluate_output_row(req, row, store, cache_data)
        if verdict == "PASS":
            passed += 1
        note = "All deterministic, source_id, and creative checks passed." if not issues else "; ".join(issues)
        lines.append(f"| `{cid}` | {verdict} | {note} |")

    summary = f"\n**Summary**: {passed}/{len(rows)} PASSED.\n"
    lines.insert(2, summary)
    Path(report_md).parent.mkdir(parents=True, exist_ok=True)
    Path(report_md).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"total": len(rows), "passed": passed, "failed": len(rows) - passed}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--requests", default="dataset/marketing_requests.csv")
    parser.add_argument("--output", default="output.csv")
    parser.add_argument("--report", default="code/evaluation/evaluation.md")
    args = parser.parse_args()
    res = evaluate_csv(args.requests, args.output, args.report)
    print(res)
