---
name: hph-loop
description: Execute the end-to-end hypo-harness research cycle - idea, plan, code, experiment, analyse, results, conclusion, DB sync - with English-only deduplication through hph search, data from data-harness, and the integrity audit (hph audit).
---

# hph-loop: the 8-stage research cycle

```text
 1. IDEA        Formulate a falsifiable hypothesis (H0 vs H1) in English.
 2. DEDUP       Translate to an English query, then `hph search "<english query>"` (skill hph-search). Duplicate? Refine the angle.
 3. PLAN        Pick tables with `hph datasets` / `dh find`; fix the test, the multiple-testing correction and the decision rule BEFORE looking at results.
 4. CODE        researches/<id>/code/run_pipeline.py is the only place numbers are produced.
 5. EXPERIMENT  Polars / statsmodels / scikit-learn (core); PyTorch and Stable-Baselines3 need `uv sync --extra research`.
 6. ANALYSE     Placebo / bootstrap robustness, HAC errors, benchmarks, PNG figures.
 7. RESULTS     Every number in main.tex comes from the results dict.  CONCLUSION: the decision is computed from the pre-specified test.
 8. DB SYNC     `hypo_harness.pipeline.finalize(...)` writes the JSON, the raw record, the paper, main.pdf and registers the hypothesis idempotently.
```
Status vocabulary: `ACCEPTED` = H1 supported by the pre-registered test, `REJECTED` = not supported, `INCONCLUSIVE` = the test could not decide. Null results are valid results.

## Ground rules
- The `hypo_harness/` package, `scripts/`, `web/` and `api.py` are frozen during research. Metrics and tests come from `hypothesis-testing-stats` (copy `scripts/quant_metrics.py` or write them there).
- Data comes from data-harness only (skill `data-harness`, `references/loading-and-panels.md`): `import data_harness as dh; dh.load("equity_ohlcv_1d", market=["us"], symbols=["SPY"], start="2015-01-01")`.
  Slow data (macro releases, fundamentals, free float) joins with `join_asof(..., strategy="backward")` on `available_at` after the publication lag (`data-harness` skill, `references/point-in-time.md`).
  Never add raw data, scripts that download markets, or synthetic rows to this repository. A missing source is a request to data-harness (`data-harness` skill, `references/ingest-and-extract.md`).
- Hypotheses, titles, H0/H1, findings and search queries are English.

## Steps
```bash
hph search "order flow imbalance and next-day returns"       # 2. dedup
hph datasets --domain flows                                  # 3. what exists;  dh describe <table>  for columns and caveats
mkdir -p researches/res_NNN_<slug>/{code,figures,results}    # 4. scaffold; copy a reference pipeline (see AGENTS.md)
python researches/res_NNN_<slug>/code/run_pipeline.py        # 5-8. computes, writes the paper and registers the study
hph audit                                                    # must PASS for your folder
hph list                                                     # shows your hypothesis with its computed status
```
Finish `run_pipeline.py` with one call (idempotent):
```python
from hypo_harness.pipeline import finalize

finalize(research_dir=RESEARCH_DIR, started_at=started_at, title=title, decision=decision, results=results, abstract=abstract, body=body, bib=bib,
         statement=statement, null_hypothesis=h0, alt_hypothesis=h1, domain=domain, datasets=["equity_ohlcv_1d"], methodology=methodology,
         metric_name="HAC t-stat", metric_value=t_stat, p_value=p_value, summary_findings=summary)
```
Reference pipelines: `res_003` (ML), `res_004` (DL), `res_005` (RL), `res_001`, `res_002`, `res_006`, `res_007` (econometrics, events), `res_008` and others (predictive regressions with HAC and a circular-shift placebo),
`res_009`, `res_011`, `res_018` (strategy tests with a stationary bootstrap), `res_022` (walk-forward ML with a permutation test). They were computed on the legacy data layout (docs/MIGRATION.md); copy their structure, load data through data-harness.

## Refresh the README table
`python skills/hph-loop/scripts/update_study_table.py` rebuilds the studies table in README.md from the database, so every number there is read back, never typed.
