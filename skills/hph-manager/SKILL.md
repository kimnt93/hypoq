---
name: hph-manager
description: Start here - the manager of all hypo-harness (hph) skills. hph runs autonomous quantitative research on top of data-harness (dh): hypotheses, English semantic search, audited pipelines, reports and a dashboard, all through the `hph` command. Use before any research task, before searching past hypotheses, and whenever a market, macro or fundamental dataset is needed.
---

# hph-manager: the entry point of hypo-harness (`hph`)

`data-harness -> hypo-harness`: **data-harness** (`dh`, the single skill `data-harness`, invoked as `/dh:data-harness`) owns every market, macro, fundamental, flow and text dataset.
**hypo-harness** (`hph`) owns what you *do* with it: the hypotheses, the dedup search, the audited pipelines under `researches/`, the PDFs and the dashboard.
hypo-harness never downloads, copies or stores raw market data; it asks `dh`.

## Everything is one command
```bash
hph doctor                         # database, vector engine, embedding model, daemon, data-harness: what is missing?
hph search "<english query>"       # semantic + keyword search of past hypotheses  -> skill hph-search (translate to English first!)
hph list [--status ACCEPTED]       # hypotheses            hph show 14   # one in full
hph datasets [--domain macro]      # tables of data-harness  hph dataset preview <table> --market us --limit 5
hph audit                          # integrity audit of researches/*  (must pass before you finish)
hph db-import                      # load researches/*/results/hypothesis_record.json into the database and embed them
hph reports                        # compiled PDFs            hph api <endpoint> '{"k":"v"}'   # JSON for UIs
hph web                            # dashboard on http://localhost:9877
hph daemon status                  # warm daemon: repeated read commands answer in milliseconds (starts itself)
```
Add `--json` to any read command for machine output. `HPH_NO_DAEMON=1` disables the daemon.

## Route the request
| You want to... | Use |
|---|---|
| run a full research cycle (idea -> plan -> code -> experiment -> analyse -> results -> conclusion -> DB sync) | `hph-loop` |
| find out whether an idea was already tested | `hph-search` (**English queries only**) |
| find, load or understand data | `data-harness` skill -> `references/catalog-and-validation.md`, `references/loading-and-panels.md`, `references/point-in-time.md`, `references/domains/<group>.md` |
| choose and compute a metric or test | `hypothesis-testing-stats` |
| ML / deep learning / RL pipeline | `ml-dl-rl-modeling` (needs `uv sync --extra research` for torch) |
| econometrics, event studies, factors, macro, crypto | the matching skill in `.agents/skills/` |
| figures, the LaTeX paper | `charts-visualization`, `latex-report-generation` |

## Non-negotiable rules (enforced by `hph audit`)
1. **Computed, never typed.** Every number in a table, figure, paper, JSON or database row comes from `researches/<id>/code/run_pipeline.py`. The decision (`ACCEPTED`, `REJECTED`, `INCONCLUSIVE`) is derived from the pre-specified test. Null results are valid.
2. **Real data only, from data-harness.** No synthetic, interpolated or zero-filled rows. Read `references/point-in-time.md` of the `data-harness` skill before joining slow data: no look-ahead.
3. **English only.** Hypotheses, titles, H0/H1, findings and search queries are written in English. Translate first, then search.
4. **Hypothesis first.** Write H0, H1, the test and the multiple-testing correction before you look at results.
5. **One finishing call:** `hypo_harness.pipeline.finalize(...)` writes the results JSON, the raw record, the paper and the PDF and registers the hypothesis idempotently.
6. **The `hypo_harness/` package, `scripts/` and `web/` are frozen during research.** Study logic lives in the study's own `run_pipeline.py`.

## If something is not installed
`hph doctor` says what. Install: `make install` in the hypo-harness checkout (command, skills, database); data: `dh doctor` / `dh install` in data-harness.
The database is configured by `DATABASE_BACKEND` (`sqlite` default, `postgres`), `DATABASE_DSN` or `SQLITE_PATH` / `POSTGRES_*`; see `.env.example`.
