from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

from google import genai

sys.path.insert(0, str(Path(__file__).resolve().parent))

from agent.creative_cache import CreativeCache, INSPECTION_VERSION
from agent.graph import PROMPT_VERSION, build_agent_graph
from agent.rate_limiter import INPUT_COST_PER_1M, OUTPUT_COST_PER_1M, RateLimitedCaller
from data_loader import DatasetStore
from evaluation.main import evaluate_csv, evaluate_output_row

PILOT_CASE_IDS = [
    "case_36",   # per-ad terms net_value
    "case_54",   # no_partial_blocks max_confirmed_outcomes
    "case_58",   # pending data
    "case_59",   # reservation net_value with incentive_cost_usd
    "case_68",   # peer benchmark
    "case_71",   # image creative
    "case_78",   # video creative
    "case_121",  # A/B test design with setup fee & review date
    "case_429",  # unfunded cost_per_outcome
    "case_470",  # unfunded reservation net_value
]

CSV_HEADER = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


def write_usage_report(
    caller: RateLimitedCaller,
    num_requests: int,
    report_path: str | Path = "code/evaluation/usage_report.md",
) -> None:
    lines = [
        "# Token Usage and Cost Analysis",
        "",
        f"- **Requests processed**: {num_requests}",
        f"- **Pricing assumption**: ${INPUT_COST_PER_1M:.2f} / 1M input tokens, ${OUTPUT_COST_PER_1M:.2f} / 1M output tokens",
        "",
        "| Provider | Model | Calls | Input Tokens | Output Tokens | Total Tokens | Est. Cost (USD) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    tot_calls = tot_in = tot_out = tot_all = 0
    tot_cost = 0.0
    for model_name, st in caller.by_model.items():
        tot_calls += st.calls
        tot_in += st.input_tokens
        tot_out += st.output_tokens
        tot_all += st.total_tokens
        tot_cost += st.estimated_cost_usd
        lines.append(
            f"| Google Gemini | `{model_name}` | {st.calls} | {st.input_tokens} | {st.output_tokens} | {st.total_tokens} | ${st.estimated_cost_usd:.6f} |"
        )
    lines.append(
        f"| **Total** | — | **{tot_calls}** | **{tot_in}** | **{tot_out}** | **{tot_all}** | **${tot_cost:.6f}** |"
    )
    avg_tok = (tot_all / num_requests) if num_requests else 0.0
    avg_cost = (tot_cost / num_requests) if num_requests else 0.0
    lines.extend([
        "",
        f"- **Average tokens per request**: {avg_tok:.1f}",
        f"- **Estimated cost per request**: ${avg_cost:.6f}",
    ])
    if num_requests and num_requests < 500:
        lines.append(f"- **Projected cost for 500 requests**: ${avg_cost * 500:.4f}")
    Path(report_path).parent.mkdir(parents=True, exist_ok=True)
    Path(report_path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _load_dotenv(env_path: str | Path = ".env") -> None:
    p = Path(env_path)
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
    if "GEMINI_API" in os.environ and "GEMINI_API_KEY" not in os.environ:
        os.environ["GEMINI_API_KEY"] = os.environ["GEMINI_API"]


def main() -> None:
    _load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true", help="Run only the 10 varied pilot cases")
    parser.add_argument("--cases", default="", help="Comma-separated case_ids to run")
    parser.add_argument("--input", default="dataset/marketing_requests.csv")
    parser.add_argument("--output", default="output.csv")
    parser.add_argument("--model", default=os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite"))
    parser.add_argument("--rpm", type=float, default=4.8)
    parser.add_argument("--resume", action="store_true", help="Resume from code/.cache/run_checkpoint.jsonl")
    parser.add_argument("--max-calls", type=int, default=0, help="Stop cleanly after N API calls (0=unlimited)")
    parser.add_argument("--max-cost", type=float, default=5.0, help="Stop cleanly if estimated cost exceeds USD cap")
    args = parser.parse_args()

    store = DatasetStore("dataset")
    requests = store.load_requests(args.input)
    if args.pilot:
        pilot_set = set(PILOT_CASE_IDS)
        requests = [r for r in requests if r.case_id in pilot_set]
        out_path = Path("code/evaluation/pilot_output.csv")
    elif args.cases:
        cset = {c.strip() for c in args.cases.split(",") if c.strip()}
        requests = [r for r in requests if r.case_id in cset]
        out_path = Path(args.output)
    else:
        out_path = Path(args.output)

    ckpt_version = f"{PROMPT_VERSION}:{INSPECTION_VERSION}"
    ckpt_path = Path("code/.cache/run_checkpoint.jsonl")
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    completed: dict[str, dict] = {}
    if args.resume and ckpt_path.exists():
        import json
        for line in ckpt_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                if obj.get("_version") == ckpt_version:
                    completed[obj["case_id"]] = obj["row"]

    client = genai.Client()
    caller = RateLimitedCaller(rpm=args.rpm)
    cache = CreativeCache(model_name=args.model)
    graph = build_agent_graph(store=store, caller=caller, cache=cache, client=client, model_name=args.model)

    rows = []
    retried_cases: list[str] = []
    flagged_cases: list[dict] = []
    cache_file = Path("code/.cache/creative_cache.json")
    import json as _json

    for i, req in enumerate(requests, 1):
        if req.case_id in completed:
            rows.append(completed[req.case_id])
            continue
        tot_calls = sum(st.calls for st in caller.by_model.values())
        tot_cost = sum(st.estimated_cost_usd for st in caller.by_model.values())
        if args.max_calls and tot_calls >= args.max_calls:
            print(f"Reached --max-calls={args.max_calls}; checkpoint saved ({len(rows)}/{len(requests)} done).")
            break
        if args.max_cost and tot_cost >= args.max_cost:
            print(f"Reached --max-cost=${args.max_cost:.2f} (est=${tot_cost:.4f}); stopping cleanly ({len(rows)}/{len(requests)} done).")
            break
        print(f"[{i}/{len(requests)}] Running {req.case_id}...", flush=True)
        res = graph.invoke({"req": req})
        row = res["output_row"]

        # Validate & retry once if needed
        cdata = _json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.exists() else {}
        verdict, issues = evaluate_output_row(req, row, store, cdata)
        if verdict == "FAIL":
            retried_cases.append(req.case_id)
            print(f"  -> Validation failed ({issues}); retrying once...", flush=True)
            res2 = graph.invoke({"req": req, "retry_feedback": issues})
            row = res2["output_row"]
            cdata = _json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.exists() else {}
            verdict2, issues2 = evaluate_output_row(req, row, store, cdata)
            if verdict2 == "FAIL":
                # Sanitize unsupported creative_recommendations or proposed comparisons
                removed_parts = []
                if any("creative" in x or "peer" in x or "timestamp" in x for x in issues2):
                    if row["creative_recommendations_json"] != "[]":
                        row["creative_recommendations_json"] = "[]"
                        removed_parts.append("creative_recommendations_json")
                if any("proposed" in x or "comparison" in x or "unisolated" in x for x in issues2):
                    comps = _json.loads(row["comparisons_json"])
                    kept = [c for c in comps if c.get("status") == "analyzed"]
                    if len(kept) != len(comps):
                        row["comparisons_json"] = _json.dumps(kept, separators=(",", ":"), ensure_ascii=False)
                        removed_parts.append("proposed comparisons")
                note = f" [Removed unsupported {', '.join(removed_parts) or 'items'} after validation retry failed: {'; '.join(issues2)}]"
                row["rationale"] = (row.get("rationale") or "") + note
                flagged_cases.append({"case_id": req.case_id, "issues": issues2, "removed": removed_parts})
                print(f"  -> Retry still failed; sanitized and flagged {req.case_id} for review.", flush=True)

        rows.append(row)
        if not args.pilot:
            with open(ckpt_path, "a", encoding="utf-8", newline="\n") as cf:
                cf.write(_json.dumps({"_version": ckpt_version, "case_id": req.case_id, "row": row}, ensure_ascii=False) + "\n")

    if flagged_cases or retried_cases:
        Path("code/evaluation/run_review.json").write_text(
            _json.dumps({"retried": retried_cases, "flagged_for_review": flagged_cases}, indent=2),
            encoding="utf-8",
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_HEADER, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    write_usage_report(caller, len(requests))
    eval_res = evaluate_csv(args.input, out_path, case_ids_filter={r.case_id for r in requests})
    print("Evaluation:", eval_res)


if __name__ == "__main__":
    main()
