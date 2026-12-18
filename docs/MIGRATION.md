# Migration from hypoq (v2) to hypo-harness (v3)

| v2 | v3 |
|---|---|
| package `hypoq/` | `src/hypo_harness/`; `hypoq/` is a shim whose modules *are* the `hypo_harness` ones (`import hypoq.db` still works, monkeypatching one patches both) |
| `python run.py --search/--list/--audit/--agents/--web` | `hph search/list/audit/run/web`; `run.py` and `api.py` are thin wrappers |
| `make db-import / db-migrate / db-export` | the same targets, now `hph db-import / db-migrate / db-export` |
| `hypoq.db` (SQLite file or `DATABASE_URL`) | `DATABASE_BACKEND` + `DATABASE_DSN` / `SQLITE_PATH` / `POSTGRES_*` ([`CONFIGURATION.md`](CONFIGURATION.md)); `HYPOQ_DB` and `DATABASE_URL` are still read |
| sentence-transformers `all-MiniLM-L6-v2` (+ optional Gemini) | fastembed `BAAI/bge-small-en-v1.5`, English only, no network calls other than the one-time model download. Run `hph db-migrate` once on an old database |
| `torch`, `gymnasium`, `stable-baselines3` in the core install | `uv sync --extra research` |
| `data/` (70 Parquet files) and the ingestion scripts (`download_all`, `ingest_*`, `build_*`, `verify_datasets`, ...) | removed: all data comes from data-harness |
| `HYPOQ_AGENT_CMD_<NAME>` | `HPH_AGENT_CMD_<NAME>` (the old name still works) |
| skills `hypoq-loop`, `dedup-hypothesis-search` | `hph-loop`, `hph-search` (+ `hph-manager`) |

## The 22 historical studies
`researches/res_001..022` and `templates/` are unchanged. Their `hypothesis_record.json` files keep the schema string `hypoq.record/1`; `hph db-import` loads them into the configured backend.
Their pipelines read the legacy `data/` folder, which the first release built from public sources and which is no longer shipped. To re-run one:
```bash
git checkout c99ddb08 -- data/      # the legacy tree is in the git history (about 100 MB); data/ is git-ignored from now on
uv run python researches/res_003_us_megacap_ml_return_ranking/code/run_pipeline.py
```
or port its loaders to `data_harness` (`dh.load("equity_ohlcv_1d", ...)`; table ids and columns: `hph datasets`, `dh describe`). Results may differ slightly from the committed ones because the vendors and sample dates differ.
`scripts/seed_database.py` re-runs every pipeline when `data/` has been restored.
