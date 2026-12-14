# Campaign Budget Allocation Agent & Evaluator

## 1. What This Project Does

This project reads client marketing requests (from `dataset/marketing_requests.csv`), campaign briefs (`dataset/campaign_briefs/`), and historical ad performance databases (`dataset/*.sqlite`) to generate budget allocation plans (`output.csv`).

- **All numbers and budget decisions are computed deterministically in Python** (eligibility, `as_of` date cutoffs, latest report snapshots, primary/secondary metrics, spend caps, test costs, and allocations).
- **Google Gemini** is used only for multimodal inspection of ad images/videos, creative recommendations, A/B comparison explanations, and written rationales.
- **An automated evaluator** checks every generated row against the calculator, `as_of` evidence cutoffs, valid `source_id`s, and creative/comparison rules, producing `code/evaluation/evaluation.md`.

---

## 2. Libraries Used (`code/requirements.txt`)

| Package | Version | Why It Is Used |
| --- | --- | --- |
| `google-genai` | `3.9.0` | Calls the Gemini API (`gemini-3.5-flash-lite` by default) for structured JSON narratives and multimodal image/video inspection. |
| `langgraph` | `1.3.3` | Orchestrates the 4-step per-case workflow (`StateGraph` in `code/agent/graph.py`). |
| `pydantic` | `2.14.4` | Defines typed data models (`code/models.py`) and enforces structured JSON output schemas (`NarrativeSchema`). |
| `opencv-python-headless` | `5.1.0.95` | Extracts start, midpoint, and end JPEG frames from `.mp4` video ads (`code/tools/frames.py`). |

---

## 3. Installation Steps

1. **Python**: Tested with **Python 3.12** (`CPython 3.12.16`) and `uv`.
2. **Create a virtual environment** from the repository root:
   ```powershell
   uv venv
   .venv\Scripts\Activate.ps1
   ```
   *(On macOS/Linux: `source .venv/bin/activate`)*
3. **Install dependencies**:
   ```powershell
   uv pip install -r code/requirements.txt
   ```
4. **Set your Gemini API key** in a `.env` file at the repository root (or as an environment variable). Never commit `.env` or share your real key:
   ```env
   GEMINI_API_KEY=your_api_key_here
   ```
   *(Note: `code/main.py` also maps `GEMINI_API` to `GEMINI_API_KEY` if `GEMINI_API_KEY` is not set. Optional env vars: `GEMINI_MODEL`, `GEMINI_INPUT_COST_PER_1M`, `GEMINI_OUTPUT_COST_PER_1M`.)*

---

## 4. How It Works

### Workflow (Input → Output)
1. **Load data** (`DatasetStore` in `code/data_loader.py`): Reads campaign briefs, request CSVs, and all 8 SQLite tables (`case_scopes`, `ads`, `ad_limits`, `delivery_report`, `outcome_reports`, `secondary_reports`, `ab_tests`, `video_segment_metrics`).
2. **Deterministic calculation** (`evaluate_case()` in `code/calculator.py`):
   - Filters all records by `<= as_of` and selects the latest approved snapshot per `(delivery_id, event/metric)` and `(scope_id, ad_id)`.
   - Pools multi-delivery rows per `(ad_id, scope_id)`.
   - Computes primary metrics (`cost_per_outcome`, `net_value`, `max_confirmed_outcomes`), including per-ad terms parsed from `question`, indivisible block quotes (`No partial blocks`), and reservation projections (`incentive_cost_usd`).
   - Checks secondary limits, `min_confirmed_outcomes`, scope eligibility, shared `case_scopes.max_spend_usd`, and `ad_limits.max_spend_usd`.
   - Allocates budget deterministically and records `evidence_refs` from the exact DB rows used.
3. **LangGraph agent** (`build_agent_graph()` in `code/agent/graph.py`):
   - `compute_deterministic`: Runs `evaluate_case()`, `build_case_context()`, and `compute_test_feasibility()`.
   - `inspect_creatives`: Inspects uncached images/videos via `CreativeCache.get_or_inspect()` (`code/agent/creative_cache.py`) using a rate-limited caller (`RateLimitedCaller` in `code/agent/rate_limiter.py`).
   - `generate_narrative`: Calls Gemini to generate `creative_recommendations`, `comparisons`, and `rationale` (with `retry_feedback` if validation fails).
   - `finalize_and_trace`: Overwrites/enforces all deterministic fields (`allocations_json`, `unallocated_budget_usd`, `decision_metrics_json`, `evidence_refs_json`, test feasibility fields, and structured `arms`), and saves a trace to `code/evaluation/traces/<case_id>.json`.
4. **Validate, retry & sanitize** (`code/main.py`): Runs `evaluate_output_row()`. On `FAIL`, retries once with the error list; if it still fails, removes the unsupported recommendation/test, explains why in `rationale`, and logs the case to `code/evaluation/run_review.json`.

### Main Files & Functions
- `code/models.py`: Pydantic models for inputs, SQLite rows, and output records.
- `code/data_loader.py`: `DatasetStore` (loads briefs, SQLite tables, and CSV requests).
- `code/calculator.py`: `evaluate_case()` (deterministic metric math and budget allocation).
- `code/verifier.py`: `verify_plan()` (hard invariant checks on allocations, caps, and `as_of`).
- `code/tools/retrieval.py`: `build_case_context()`, `detect_question_requirements()`, `compute_test_feasibility()`.
- `code/tools/frames.py`: `extract_frames_for_timestamps()` (extracts video frames to `code/evaluation/frames/`).
- `code/agent/rate_limiter.py`: `RateLimitedCaller`, `UsageStats` (RPM throttling, retries on 429/500/503, token/cost tracking).
- `code/agent/creative_cache.py`: `CreativeCache` (caches multimodal media inspections by `INSPECTION_VERSION:media_path`).
- `code/agent/graph.py`: `build_agent_graph()` (4-node LangGraph workflow).
- `code/evaluation/main.py`: `evaluate_output_row()`, `evaluate_csv()` (verifies claims, `source_id`s, test rules, and grounding).
- `code/main.py`: CLI entry point (`main()`) running the pipeline, checkpointing, and evaluation.

---

## 5. How to Use It

Run all commands from the **repository root** using `.venv\Scripts\python.exe` (or `python` with `.venv` activated):

- **Run one case** (writes to a custom path without overwriting `output.csv`):
  ```powershell
  .venv\Scripts\python.exe code/main.py --cases case_37 --output code/evaluation/single_output.csv
  ```
- **Run all 500 cases** (with a `$5.00` estimated cost cap):
  ```powershell
  .venv\Scripts\python.exe code/main.py --max-cost 5.0 --output output.csv
  ```
- **Resume an interrupted run** (uses `code/.cache/run_checkpoint.jsonl`, optionally capped by `--max-calls`):
  ```powershell
  .venv\Scripts\python.exe code/main.py --resume --max-calls 120 --max-cost 5.0 --output output.csv
  ```
- **Run the evaluator on a generated CSV**:
  ```powershell
  .venv\Scripts\python.exe code/evaluation/main.py --requests dataset/marketing_requests.csv --output output.csv --report code/evaluation/evaluation.md
  ```
- **Run the unit tests, sample evaluator, and invariant verifier**:
  ```powershell
  .venv\Scripts\python.exe -m unittest discover -s code/tests -v
  .venv\Scripts\python.exe code/evaluate_samples.py
  .venv\Scripts\python.exe code/verifier.py
  ```

---

## 6. Output Files, Limitations & Common Errors

### Output Files
- `output.csv` (repo root): 500 allocation plans in the required 8-column CSV format.
- `code/evaluation/evaluation.md`: Per-case `PASS`/`FAIL` verdict table from `code/evaluation/main.py`.
- `code/evaluation/usage_report.md`: Model calls, token counts, and estimated cost for the run.
- `code/evaluation/traces/<case_id>.json`: Per-case deterministic and output trace.
- `code/evaluation/run_review.json`: Lists retried cases and any sanitized cases flagged for review.

### Limitations
- **Per-run `usage_report.md`**: `RateLimitedCaller` tracks calls within a single process; when resuming across multiple `--max-calls` chunks, `usage_report.md` reflects only the final chunk unless aggregated from logs.
- **Rate limits**: Default throttling is `4.8 RPM` (`12.5s` between calls), so 500 sequential calls take ~105 minutes without batching.
- **Deterministic vs. LLM scope**: If a retried case still fails validation (`3/500` in the full run: `case_383`, `case_388`, `case_394`), the unsupported creative/comparison item is stripped while deterministic allocations remain intact.

### Common Errors & Fixes
- **`ValueError: No API key was provided`**: Ensure `.env` has `GEMINI_API_KEY=...` (or `GEMINI_API=...`) or export it in your shell.
- **`404 NOT_FOUND` on model name**: Set `--model gemini-3.5-flash-lite` (or `GEMINI_MODEL` env var) to an active Gemini model.
- **`429` / `503 UNAVAILABLE` from Gemini**: `RateLimitedCaller` retries up to 5 times with backoff; if a run still stops, re-run with `--resume` to continue from `code/.cache/run_checkpoint.jsonl`.
