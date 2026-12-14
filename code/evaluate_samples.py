from __future__ import annotations

import csv
import json
from pathlib import Path

from calculator import evaluate_case
from data_loader import DatasetStore


def _alloc_map(allocs: list[dict]) -> dict[tuple[str, str], float]:
    return {
        (a["ad_variant_id"], a["scope"]["scope_id"]): float(a["allocation_usd"])
        for a in allocs
    }


def _dm_map(dms: list[dict]) -> dict[tuple[str, str], dict]:
    return {
        (d["ad_variant_id"], d["scope"]["scope_id"]): d
        for d in dms
    }


def main() -> None:
    store = DatasetStore(Path("dataset"))
    requests = store.load_requests(Path("dataset/sample_marketing_requests.csv"))
    with open("dataset/sample_output.csv", "r", encoding="utf-8") as f:
        expected_rows = {r["case_id"]: r for r in csv.DictReader(f)}

    total = len(requests)
    alloc_exact = 0
    unalloc_exact = 0
    dm_exact = 0
    all_exact = 0

    mismatches: list[str] = []

    for req in requests:
        pred = evaluate_case(req, store)
        exp = expected_rows[req.case_id]

        exp_allocs = _alloc_map(json.loads(exp["allocations_json"]))
        pred_allocs = _alloc_map([a.model_dump() for a in pred.allocations])
        alloc_ok = exp_allocs == pred_allocs

        exp_unalloc = float(exp["unallocated_budget_usd"])
        pred_unalloc = float(pred.unallocated_budget_usd)
        unalloc_ok = abs(exp_unalloc - pred_unalloc) < 1e-6

        exp_dm = _dm_map(json.loads(exp["decision_metrics_json"]))
        pred_dm = _dm_map([d.model_dump() for d in pred.decision_metrics])
        dm_diffs = []
        for k, ev in exp_dm.items():
            if k not in pred_dm:
                dm_diffs.append(f"missing {k}")
                continue
            pv = pred_dm[k]
            for sec_key in ("primary", "secondary"):
                e_sub = ev.get(sec_key) or {}
                p_sub = pv.get(sec_key) or {}
                for fld in ("value", "status", "meets_limit"):
                    if fld in e_sub and e_sub.get(fld) != p_sub.get(fld):
                        # allow tiny float tolerance
                        if isinstance(e_sub.get(fld), (int, float)) and isinstance(p_sub.get(fld), (int, float)):
                            if abs(e_sub[fld] - p_sub[fld]) <= 0.02:
                                continue
                        dm_diffs.append(f"{k}.{sec_key}.{fld}: exp={e_sub.get(fld)} pred={p_sub.get(fld)}")
        dm_ok = len(dm_diffs) == 0

        if alloc_ok:
            alloc_exact += 1
        if unalloc_ok:
            unalloc_exact += 1
        if dm_ok:
            dm_exact += 1
        if alloc_ok and unalloc_ok and dm_ok:
            all_exact += 1
        else:
            mismatches.append(
                f"- {req.case_id} ({req.campaign_id}, obj={req.objective}):\n"
                f"    alloc_ok={alloc_ok} | exp_alloc={exp_allocs} | pred_alloc={pred_allocs}\n"
                f"    unalloc_ok={unalloc_ok} | exp_unalloc={exp_unalloc} | pred_unalloc={pred_unalloc}\n"
                f"    dm_ok={dm_ok} | dm_diffs={dm_diffs}"
            )

    print(f"Total sample cases: {total}")
    print(f"Allocations exact match: {alloc_exact}/{total} ({alloc_exact/total*100:.1f}%)")
    print(f"Unallocated budget exact match: {unalloc_exact}/{total} ({unalloc_exact/total*100:.1f}%)")
    print(f"Decision metrics match: {dm_exact}/{total} ({dm_exact/total*100:.1f}%)")
    print(f"All-3 exact match: {all_exact}/{total} ({all_exact/total*100:.1f}%)")
    print("\nMismatches:")
    for m in mismatches:
        print(m)


if __name__ == "__main__":
    main()
