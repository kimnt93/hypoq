# hypo-harness (`hph`): Autonomous AI Quantitative Research on top of data-harness

> **hypo-harness** lets AI coding agents (Claude, Codex, Hermes, Pi, OMP) run falsifiable quantitative research on the real, point-in-time-aware data of **data-harness**, and then *proves* that what they report is what they computed.
> Everything is one command: `hph`.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

<p align="center"><img src="assets/hypoq_tour.gif" alt="dashboard tour (screens from the previous release)" width="720"></p>

## The ecosystem: `data-harness -> hypo-harness`

```text
data-harness (dh)                              hypo-harness (hph)
  market, macro, fundamentals, flows, text  -->  hypotheses, English semantic search, audited pipelines,
  Parquet in ~/.cache/equitysi-dh                PDFs and a dashboard; database in ~/.cache/equitysi-hph
  data-harness skill, `dh` CLI + daemon          /hph-manager skills, `hph` CLI + daemon
```
**data-harness owns all data.** hypo-harness never downloads, copies or stores market data: `hph datasets` and `hph dataset preview` ask `dh`, and pipelines read through the `data_harness` Python package. hypo-harness owns the *research*: 22 reference studies under `researches/`, the hypothesis database with vector search, the integrity audit, the paper build and the dashboard.

## Quick start

```bash
make install          # uv sync, the `hph` command (uv tool), skills in every detected agent harness, database import of the 22 studies
hph doctor            # database, vector engine, embedding model, daemon, data-harness
hph search "gold safe haven during large US equity market declines"
hph list --status ACCEPTED
hph audit             # integrity audit of researches/*
hph web               # dashboard on http://localhost:9877
```
Data comes from data-harness: install it first (`dh doctor`, `dh install` in its checkout). Without it everything but `hph datasets` and re-running pipelines still works.

## Commands

| command | what it does |
|---|---|
| `hph doctor` / `hph status [--json]` | checks: database backend, vector engine, embedding model, daemon, data-harness |
| `hph search "<english query>" [--limit N] [--domain D] [--status S] [--json]` | English-only semantic + keyword search of past hypotheses |
| `hph list [--status S] [--domain D] [--json]` / `hph show ID [--json]` | hypotheses |
| `hph audit` | code, results JSON, PDF and database must agree for every study |
| `hph db-import` / `hph db-migrate [--force]` / `hph db-export` | load the raw records and embed them / re-embed after a model change / back-fill records |
| `hph run --agents claude,hermes --topic "..." [--execute]` | one protocol prompt per agent (dry run) or launch the agent CLIs (`run.py` is a thin wrapper) |
| `hph datasets [--domain D] [--json]` / `hph dataset preview TABLE [--market M] [--limit N]` | tables of data-harness, delegated to `dh` |
| `hph reports [--json]` | compiled research PDFs |
| `hph api ENDPOINT ['{"k":"v"}']` | the JSON API the dashboard uses (same shape as `dh api`) |
| `hph web [--host H] [--port P]` | the Next.js dashboard and API (default `0.0.0.0:9877`) |
| `hph daemon start\|stop\|status\|run` | warm local daemon (starts itself after the first read command) |
| `hph install` / `hph uninstall` | skills `hph-manager`, `hph-search`, `hph-loop` in every agent harness (idempotent) |

Details: [`docs/CLI_AND_DAEMON.md`](docs/CLI_AND_DAEMON.md) (lazy imports, the warm daemon, measured timings), [`docs/SEARCH.md`](docs/SEARCH.md) (English-only search and the agent query transform), [`docs/CONFIGURATION.md`](docs/CONFIGURATION.md) (SQLite or PostgreSQL), [`docs/DEPLOY_TRAEFIK.md`](docs/DEPLOY_TRAEFIK.md), [`docs/MIGRATION.md`](docs/MIGRATION.md) (from `hypoq`).

## Fast CLI: lazy imports and a warm daemon

`hph --help` and the daemon client use the standard library only. Read commands (`search`, `list`, `show`, `datasets`, `dataset`, `reports`, `api`, `status`, `doctor`) go to a **warm local daemon** on a Unix socket (`~/.cache/equitysi-hph/run/hph.sock`, `0600` in a `0700` directory) that keeps the ONNX embedding model, the database connection and the data-harness answers in RAM. It starts after the first read command, exits after `HPH_DAEMON_IDLE_SECS` (1800) idle, and `HPH_NO_DAEMON=1` turns it off. If anything fails the command runs cold: measured numbers are in `docs/CLI_AND_DAEMON.md`.

## English-only search and the agent query transform

`hph search` embeds with **fastembed** (ONNX Runtime on CPU, no PyTorch) and **BAAI/bge-small-en-v1.5** (384 dimensions, `HPH_EMBEDDING_MODEL` to change), fused with an FTS keyword match. It understands English only: before calling it, agents **translate and normalise** any Vietnamese, Japanese, Chinese, ... request into a clean English quantitative research query (skill `hph-search`).

## Database: SQLite + sqlite-vec or PostgreSQL + pgvector

```bash
DATABASE_BACKEND=sqlite      # default: ~/.cache/equitysi-hph/hph.db (SQLITE_PATH, legacy HYPOQ_DB), vec0 KNN with an exact NumPy fallback and FTS5
DATABASE_BACKEND=postgres    # POSTGRES_HOST/PORT/USER/PASSWORD/DB/SSLMODE -> postgresql://..., vector(384) and the cosine operator <=>
DATABASE_DSN=...             # explicit DSN, wins over everything
```
All variables are documented in [`.env.example`](.env.example). The database is rebuilt from the committed raw records (`researches/*/results/hypothesis_record.json`) by `hph db-import`.

## Dashboard and Traefik

`hph web` (or `make up`) serves the Next.js dashboard on port `9877`. Every route of the dashboard runs `hph api ...`; Node never opens the database or the data lake. It shows hypotheses, semantic search, the live data-harness tables, the PDF reports and a status bar (backend, vector engine, embedding model, link to data-harness at `NEXT_PUBLIC_DH_URL`, default `http://dh.equitysi.local`).

```bash
make up-traefik     # docker compose -f docker-compose.yml -f compose.traefik.yaml up -d --build  ->  http://hph.equitysi.local
HPH_TRAEFIK_HOST=hph.example.test make up-traefik       # another host name; HPH_TRAEFIK_NETWORK, HPH_TRAEFIK_ENTRYPOINT, HPH_PORT are configurable too
```

---

## Studies produced with the harness

Every number below is computed by the study's own `run_pipeline.py`. They were computed on the legacy data layout of the first release ([`docs/MIGRATION.md`](docs/MIGRATION.md)); their committed results, records and PDFs are loaded by `hph db-import`.

<!-- STUDIES:START -->
| ID | Domain | Paradigm | Status | Test statistic (p-value) | Title |
| :--- | :--- | :--- | :---: | :--- | :--- |
| [`001`](researches/res_001_global_cross_asset_volatility_spillover) | Macro transmission | Econometrics | **REJECTED** | HAC t-stat (Nikkei) = 7.7 (p = 6.8e-15) | Cross-Border Return Transmission from the US Session to European and Japanese Equity Markets |
| [`002`](researches/res_002_vip_tariff_posts_event_study) | Sentiment / events | Event study | **REJECTED** | min placebo p = 0.0696 (p = 0.0696) | Tariff-Related Executive Social Media Posts and Next-Day US Equity and Implied Volatility Reactions |
| [`003`](researches/res_003_us_megacap_ml_return_ranking) | Factors / allocation | Machine learning | **ACCEPTED** | GBM mean rank IC = 0.0133 (p = 0.0363) | Gradient-Boosted Ranking of Next-Week Returns in US Mega-Cap Equities: A Walk-Forward Test |
| [`004`](researches/res_004_volatility_nowcasting_lstm_vs_har) | Macro transmission | Deep learning | **INCONCLUSIVE** | DM t-stat (best asset) = 3.76 (p = 8.4e-05) | Recurrent Neural Networks versus HAR for Five-Day-Ahead Volatility Forecasts of Equities and Bitcoin |
| [`005`](researches/res_005_ppo_multi_asset_allocation) | Factors / allocation | Reinforcement learning | **REJECTED** | Sharpe difference vs equal weight = -0.993 (p = 1) | Proximal Policy Optimisation for Multi-Asset ETF Allocation under Transaction Costs |
| [`006`](researches/res_006_earnings_8k_announcement_reaction) | Sentiment / events | Event study | **ACCEPTED** | mean \|CAR[0,+1]\| = 0.0459 (p = 2.0e-04) | Earnings Filings and Price Reactions: An Event Study of SEC 8-K Item 2.02 Announcements for US Mega-Caps |
| [`007`](researches/res_007_fomc_announcement_day_volatility) | Macro transmission | Event study | **REJECTED** | mean \|S&P 500 return\| on FOMC days = 0.00846 (p = 0.102) | Federal Reserve Announcement Days and US Equity Volatility: An Event Study of FOMC Statements, 2016--2026 |
| [`008`](researches/res_008_yield_curve_slope_equity_forward_returns) | Macro transmission | Predictive regression | **REJECTED** | slope of 126d forward return on 10y-3m spread = -0.0262 (p = 0.966) | Does the Slope of the US Yield Curve Predict Six-Month-Ahead US Equity Returns? A Predictive Regression with Overlap-Robust Inference |
| [`009`](researches/res_009_crypto_trend_following_vs_buy_hold) | Crypto | Rule-based strategy | **ACCEPTED** | annualised Sharpe difference (trend minus buy-and-hold) = 0.41 (p = 0.0206) | Trend Filtering in Crypto Markets: A Thirty-Day Time-Series Momentum Rule versus Equal-Weight Buy-and-Hold |
| [`010`](researches/res_010_vn_foreign_flows_next_day_index_return) | Market microstructure | Predictive regression | **REJECTED** | beta of next-day VN-Index return on foreign flow imbalance = 9.6e-04 (p = 0.307) | Foreign Investor Order Flow and Next-Day Returns on the Vietnamese Equity Market |
| [`011`](researches/res_011_global_low_volatility_anomaly) | Factors / allocation | Cross-sectional sort | **REJECTED** | annualised Sharpe difference (Q1 minus Q5) = 0.235 (p = 0.289) | The Low-Volatility Anomaly in a Pooled Universe of Large-Cap Equities from Seven Regions |
| [`012`](researches/res_012_vn30_futures_basis_next_day_spot_return) | Market microstructure | Predictive regression | **REJECTED** | beta of next-day VN30 return on futures basis = 0.0319 (p = 0.292) | Futures Basis and Next-Day Spot Returns on the Vietnamese VN30 Index |
| [`013`](researches/res_013_vix_zscore_next_week_equity_return) | Macro transmission | Predictive regression | **REJECTED** | slope of 5d forward return on VIX z-score = -2.3e-04 (p = 0.607) | Fear Spikes and Next-Week Returns: Does an Elevated VIX Predict Higher US Equity Returns? |
| [`014`](researches/res_014_safe_haven_gold_treasuries_bitcoin) | Macro transmission | Safe-haven test | **ACCEPTED** | mean return of TLT on worst-decile S&P days = 0.00254 (p = 0.0108) | Safe Havens in Equity Crashes: Gold, Long Treasuries and Bitcoin on the Worst US Equity Days |
| [`015`](researches/res_015_credit_risk_appetite_lead_equities) | Macro transmission | Predictive regression | **REJECTED** | slope of next-5d SPY return on 5d HYG-IEF return = -0.0761 (p = 0.703) | Does High-Yield Credit Lead Equities? Relative Bond Performance and Next-Week Stock Returns |
| [`016`](researches/res_016_turn_of_month_effect_sp500) | Factors / allocation | Calendar effect | **REJECTED** | mean daily return on turn-of-month sessions = 6.9e-04 (p = 0.39) | The Turn-of-the-Month Effect in the US Stock Index, 2016--2026 |
| [`017`](researches/res_017_overnight_vs_intraday_returns_us_equities) | Market microstructure | Return decomposition | **REJECTED** | mean overnight minus intraday daily return = 3.6e-04 (p = 0.0604) | Overnight versus Intraday Returns of US Mega-Cap Stocks |
| [`018`](researches/res_018_global_momentum_winners_minus_losers) | Factors / allocation | Cross-sectional sort | **REJECTED** | annualised Sharpe difference (winners minus losers) = 0.329 (p = 0.151) | Twelve-Minus-One Month Momentum in a Pooled Universe of Large-Cap Equities from Seven Regions |
| [`019`](researches/res_019_vn_market_pe_forward_return) | Factors / allocation | Predictive regression | **ACCEPTED** | slope of 252d forward return on P/E = -0.0541 (p = 6.3e-04) | Valuation and Subsequent Returns in Vietnam: Does a Low Market P/E Predict Higher One-Year VN-Index Returns? |
| [`020`](researches/res_020_crypto_day_of_week_effect) | Crypto | Calendar effect | **REJECTED** | HAC Wald chi-square (6 df) for equal weekday means = 10.7 (p = 0.0983) | Day-of-the-Week Effects in Cryptocurrency Returns |
| [`021`](researches/res_021_fed_balance_sheet_growth_equity_returns) | Macro transmission | Predictive regression | **ACCEPTED** | slope of 20d forward return on 4-week change in Fed assets = 0.256 (p = 0.0085) | Central Bank Balance Sheet Growth and Subsequent US Equity Returns |
| [`022`](researches/res_022_gbm_next_day_direction_cross_asset_features) | Factors / allocation | Machine learning | **REJECTED** | out-of-sample ROC AUC = 0.507 (p = 0.308) | Gradient Boosting and Next-Day Equity Direction: A Walk-Forward Test with Cross-Asset Features |
<!-- STUDIES:END -->

`ACCEPTED` = the pre-registered test supports $H_1$; `REJECTED` = it does not; `INCONCLUSIVE` = the evidence is mixed across the pre-specified tests. Study 001 is rejected because its Europe leg fails the Bonferroni threshold, and study 004 is inconclusive because the LSTM beats HAR for Bitcoin but not for the S&P 500.

Most studies are null results, which is the expected outcome for well-known ideas on free data with a short sample: FOMC-day volatility, the yield-curve slope (opposite sign in 2016-2026), the VIX z-score, credit leading equities, the turn-of-month effect, momentum and low-volatility sorts, VN foreign flows and futures basis, crypto weekdays and gradient-boosted next-day direction (AUC 0.507) are all not supported. The accepted studies differ in strength: 006 (earnings filings move prices) is strong and mechanical; 014 finds that long Treasuries, but not gold or Bitcoin, earned a positive return on the worst S&P 500 days; 019 (low VN-Index P/E predicts higher one-year returns) rests on about eight independent years; 021 (Fed balance-sheet growth) loses significance when 2020 is excluded (the paper reports this); 003 and 009 are accepted at $p$ between 0.02 and 0.04 in survivorship-biased universes. Read them as leads, not tradable edges. The table is regenerated from the database by `python skills/hph-loop/scripts/update_study_table.py`, so no number in it is typed by hand.

---

## Writing a new study

```bash
hph search "<english query>"                  # dedup first
mkdir -p researches/res_NNN_<slug>/{code,figures,results}
# copy a reference study (res_003 ML, res_004 DL, res_005 RL, res_006/res_007 event study, res_008/res_010/res_012 predictive regression, res_009/res_011 strategy tests),
# copy the metrics you need from .agents/skills/hypothesis-testing-stats/scripts/quant_metrics.py, load data through data-harness,
# change the data, the test and the decision rule. Do not edit src/hypo_harness/, scripts/ or web/. Then:
python researches/res_NNN_<slug>/code/run_pipeline.py
hph audit
```
`finalize(...)` (from `hypo_harness.pipeline`) writes `results/empirical_results.json`, `main.tex`, `references.bib`, compiles `main.pdf` with Tectonic, writes the raw record `results/hypothesis_record.json` and registers the hypothesis and experiment idempotently. The deep-learning and reinforcement-learning studies need `uv sync --extra research` (PyTorch, Gymnasium, Stable-Baselines3).

## Layout

```text
src/hypo_harness/   cli, daemon, config, db, embeddings, datasets (dh bridge), api, webstack, harness, pipeline, report, install
hypoq/              compatibility shim: `import hypoq.db` still works (same module objects)
researches/         the 22 studies: code, results, figures, main.pdf, hypothesis_record.json
skills/ .agents/skills/   agent skills (hph-manager, hph-search, hph-loop and the research skills)
web/                Next.js 16 dashboard (calls `hph api`)
templates/          LaTeX paper template
```

## Limitations

- The studies are small reference implementations, not investment advice: universes are survivorship-biased, test windows are short, transaction costs are crude.
- The 22 pipelines read the legacy `data/` layout; they are a frozen historical record, not re-runnable against data-harness without porting their loaders.
- Agent CLIs other than `claude` and `hermes` were not verified end to end (expired logins).
- The harness cannot stop an agent from writing a dishonest *pipeline*; the audit checks structure and consistency, so review the code of studies you rely on.

## License

MIT, see [`LICENSE`](LICENSE).
