# AGENTS.md — Autonomous Agent Operating Protocol for hypo-harness (`hph`)

Welcome to **hypo-harness** (CLI: **`hph`**, formerly *hypoq*), a harness for autonomous AI quantitative research on top of **data-harness** (`dh`).
The ecosystem is `data-harness -> hypo-harness`: data-harness owns every dataset, hypo-harness owns the research.

---

## 1. Core Mandate for AI Agents

Whenever an AI agent (Claude, Codex, Hermes, Pi, OMP) is awakened in this repository, it must orient itself by reading:

1. **[`RESEARCH.md`](RESEARCH.md)**: the research taxonomy, the modeling paradigms (Scikit-Learn, PyTorch, Stable-Baselines3, Statsmodels) and the causality invariants.
2. **[`DATA.md`](DATA.md)**: how data reaches a study (always through data-harness: `dh`, the `data_harness` package, the single `data-harness` skill and its `references/*.md`) and the point-in-time rules.
3. **[`skills/`](skills/)** and **[`.agents/skills/`](.agents/skills/)**: agent skills following the [AgentSkills.io](https://agentskills.io) standard. Start with `hph-manager`.
   * `hph-manager`: entry point of every hph task; routes to the other skills.
   * `hph-search`: English-only semantic dedup search. **Before `hph search`, translate and normalise any non-English request into a clean English quantitative research query.**
   * `hph-loop`: execution protocol for the 8-stage research cycle.
   * `chunked-data-exploration`: large hive-partitioned tables of data-harness with Polars LazyFrames and DuckDB, zero RAM bloat.
   * `data-discovery`: finding tables, columns, coverage and freshness with `hph datasets`, `dh find`, `dh describe`.
   * `data-explore-pit-builder`: point-in-time event features (central bank decisions, filings, announcements).
   * `world-data-taxonomy-modeling`: FRED macro, 11 GICS sectors, factors, credit spreads, global valuation ratios.
   * `vip-sentiment-event-studies`: market reactions, CAR, price jumps and volatility around Trump (Truth Social) and other executive announcements.
   * `global-macro-cross-asset`: cross-border transmission, sovereign yield curves, FX pass-through, commodity shocks.
   * `crypto-quantitative-modeling`: crypto microstructure, regimes, crypto-macro spillover, tail risk (VaR/CVaR).
   * `global-equity-factor-modeling`: multi-region factor modeling (Fama-French, momentum, quality, low-vol).
   * `ml-dl-rl-modeling`: Scikit-Learn, PyTorch and Stable-Baselines3 implementations (`uv sync --extra research` for torch).
   * `hypothesis-testing-stats`: metrics and inference catalogue (performance, risk, IC, HAC, bootstrap/placebo, Diebold-Mariano, Deflated Sharpe, multiple testing, event studies, walk-forward splits) with a tested reference library.
   * `polars-fast-data`: zero-copy Polars and point-in-time backward alignment.
   * `data-exploration-js`: TypeScript / Arquero patterns that call `hph api`.
   * `charts-visualization`: high-DPI publication charts with Seaborn.
   * `latex-report-generation`: compiling `templates/main.tex` to `main.pdf` with Tectonic.
   * `arxiv-paper-search`: literature search and BibTeX extraction.
   * `paper-pdf-to-md`: PDF to Markdown with `anymd`.

---

## 2. Autonomous Research Execution Protocol

All empirical investigations execute the **hph cycle**:
$$\text{Idea} \longrightarrow \text{Plan} \longrightarrow \text{Code} \longrightarrow \text{Experiment} \longrightarrow \text{Analyse} \longrightarrow \text{Results} \longrightarrow \text{Conclusion} \longrightarrow \text{DB Sync}$$

### Non-Negotiables
1. **Computed, never typed (enforced by `hph audit`)**: every number in a table, figure, manuscript, `results/empirical_results.json` or database row is produced by `researches/<folder>/code/run_pipeline.py`. Never hand-type results, simulate or interpolate data, zero-fill missing values, or choose the decision by hand. The decision (`ACCEPTED` = $H_1$ supported, `REJECTED` = not supported, `INCONCLUSIVE`) is derived from the pre-specified test. Null results are valid results.
2. **Real data only, from data-harness**: market, macro, fundamental, flow and text data come from `dh` / `data_harness`. Never add raw data, market-download scripts or synthetic rows to this repository; a missing source is a request to data-harness (`data-harness` skill, `references/ingest-and-extract.md`).
3. **English only**: hypothesis statements, titles, null/alt formulations, findings and search queries are academic English. Translate first, then `hph search "<english query>"`.
4. **Hypothesis first**: formulate explicit $H_0$ and $H_1$, the test and the multiple-testing correction *before* looking at results.
5. **Deduplication check**: run `hph search "<english query>"` before writing code; do not repeat a `REJECTED` idea without a new angle.
6. **Python-only pipelines**: Polars, Scikit-Learn, PyTorch, Stable-Baselines3 and Statsmodels in `code/run_pipeline.py`.
7. **Strict point-in-time integrity**: zero look-ahead. Features at day $t$ use information published by $t$ (`available_at`); slow data is matched with `join_asof(..., strategy="backward")`; train/test splits are chronological with an embargo.
8. **One finishing call**: end every pipeline with `hypo_harness.pipeline.finalize(...)`: it writes the results JSON, the raw record `results/hypothesis_record.json` (the versioned form of the hypothesis; the database itself is rebuilt by `hph db-import`) and the paper, compiles `main.pdf` with Tectonic and registers the hypothesis and experiment idempotently (`upsert_hypothesis`) in SQLite+sqlite-vec or PostgreSQL+pgvector.
9. **`src/hypo_harness/`, `scripts/`, `web/` and `api.py` are frozen during research.** The package only discovers, saves and loads hypotheses. All study logic (data prep, models, metrics, tests, figures) goes in `researches/<id>/code/run_pipeline.py`; if a metric is missing, copy it from `.agents/skills/hypothesis-testing-stats/scripts/quant_metrics.py`.
10. **Definition of done**: `hph audit` passes for your folder and `hph list` shows your hypothesis with the computed status. Run `make test` if you touched shared code.

---

## 3. Commands

```bash
make install     # uv sync, `hph` command, skills in every detected harness, database import of the 22 studies
make up          # dashboard in Docker on http://localhost:9877 (SQLite);  make down
make up-traefik  # behind Traefik: http://hph.equitysi.local (HPH_TRAEFIK_HOST / _NETWORK / _ENTRYPOINT, HPH_PORT);  make down-traefik
make test        # pytest suite        make audit    # hph audit        make db-import | db-migrate | db-export

hph doctor | status [--json]
hph search "<english query>" [--limit N] [--domain D] [--status S] [--json]
hph list [--status S] [--domain D] [--json]     hph show ID [--json]
hph audit      hph db-import      hph db-migrate [--force]      hph db-export
hph run --agents claude,hermes --topic "..." [--execute]
hph datasets [--domain D] [--json]      hph dataset preview TABLE [--market M] [--limit N] [--json]      hph reports [--json]
hph api ENDPOINT ['{"k":"v"}']      hph web [--host H] [--port P]      hph daemon start|stop|status|run      hph install | uninstall
```
`python run.py ...` still works (thin wrapper that calls `hph`). `HPH_NO_DAEMON=1` disables the warm daemon.

Reference implementations to copy: `researches/res_003_us_megacap_ml_return_ranking` (ML), `res_004_volatility_nowcasting_lstm_vs_har` (DL), `res_005_ppo_multi_asset_allocation` (RL), `res_001`, `res_002`, `res_006`, `res_007` (econometrics and event studies), `res_008`, `res_010`, `res_012`, `res_013`, `res_015`, `res_019`, `res_021` (predictive regressions with HAC and circular-shift placebo), `res_009`, `res_011`, `res_018` (strategy and portfolio-sort tests with stationary bootstrap), `res_014`, `res_016`, `res_017`, `res_020` (safe-haven, calendar and return-decomposition tests), `res_022` (walk-forward ML classification with a permutation test). They were computed on the legacy data layout (see `docs/MIGRATION.md`): copy their structure, load data through data-harness.

Configuration: copy `.env.example` to `.env` (database backend and DSN, embedding model, ports, Traefik); `make` and `docker compose` read it automatically.
