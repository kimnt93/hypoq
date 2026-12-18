---
name: data-discovery
description: Discover what data exists in data-harness - tables, columns, keys, time semantics, coverage and freshness - from hypo-harness, with hph datasets, dh find, dh describe and dh doctor. Use before planning a study and whenever a dataset is missing or stale.
version: 2.0.0
author: hypo-harness
tags: [data, discovery, data-harness, catalog, schema, coverage, freshness]
---

# Data discovery (data-harness)

All market, macro, fundamental, flow and text data lives in **data-harness** (`dh`, `~/.cache/equitysi-dh`). This repository only reads it. Start with the `data-harness` skill (`references/catalog-and-validation.md`); this skill is the short route.

## Find it
```bash
hph datasets [--domain macro] [--json]     # every table with rows, first and last date, frequency, staleness (asked of dh)
dh find "federal funds"                    # tables, macro series, instruments, sectors by words
dh instruments "usd jpy" --class fx        # tickers
dh macro "unemployment" --market us        # macro series
dh describe equity_ohlcv_1d                # columns, units, keys, time semantics (date / effective_date / available_at / snapshot_date), caveats
dh profile equity_ohlcv_1d                 # per-column nulls, distinct, min, max, quartiles
hph dataset preview equity_ohlcv_1d --market us --limit 5
```

## Check coverage and freshness before you commit to a design
- Does the table cover your market and your sample (`from`, `to`, symbols per market)? A study on a sample the lake does not have is a data-harness request, not a workaround.
- Is the series stale? `hph datasets` flags tables later than their cadence allows; `dh doctor` checks the lake as a whole.
- Which time word does the table use? Slow data (macro releases, fundamentals, free float, filings) must be joined on `available_at` (`data-harness` skill, `references/point-in-time.md`).
- Read the table's `caveats`: they say what is not safe to use.

## Missing or wrong data
Do not download or hand-build it here. Ask data-harness: `dh update <dataset>` refreshes, the `data-harness` skill (`references/ingest-and-extract.md`) adds a source, `dh validate <table>` explains quality problems.
If the lake is not installed: `dh doctor`, then `dh install` in the data-harness checkout. `hph doctor` reports whether `dh` and the lake are reachable.
