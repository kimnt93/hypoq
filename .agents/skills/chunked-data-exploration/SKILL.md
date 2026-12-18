---
name: chunked-data-exploration
description: Explore, scan, filter and aggregate the large hive-partitioned Parquet tables of data-harness (equity_ohlcv_1d has 146M rows) with Polars LazyFrames, DuckDB (dh sql), predicate pushdown, partition pruning and streaming, without loading them into RAM.
version: 2.0.0
author: hypo-harness
tags: [parquet, partitions, out-of-core, streaming, polars, lazyframe, duckdb, data-harness]
---

# Large-table exploration over data-harness

## Overview
hypo-harness stores no market data: every table lives in data-harness (skill `data-harness`) as hive-partitioned Parquet under
`~/.cache/equitysi-dh/data/<domain>/<table>/<partition>=<value>/part.parquet`. The biggest tables are far larger than RAM, so the rules are:
1. **Never read a whole table.** Ask for the slice you need: `dh.load(table, market=[...], symbols=[...], start=..., end=...)`, or scan lazily.
2. **Prune partitions first** (`market=us`, `source=truth_social`), then filter by symbol and date, then select columns, then `collect`.
3. **Aggregate out of core**: `dh.sql("select ...")` (DuckDB over every table, views = table ids) or `lf.collect(engine="streaming")`.
4. Look before you load: `hph datasets`, `dh describe <table>`, `dh sample <table> -n 5 --market us`, `dh profile <table>`.

## 1. Load a slice (the default)
```python
import data_harness as dh

px = dh.load("equity_ohlcv_1d", market=["us"], symbols=["AAPL", "MSFT"], start="2018-01-01")      # Polars DataFrame
```

## 2. Scan lazily with predicate pushdown
```python
import polars as pl
from pathlib import Path

LAKE = Path.home() / ".cache" / "equitysi-dh" / "data"          # read only: never write here


def scan_table(domain: str, table: str, market: str | None = None) -> pl.LazyFrame:
    """Lazy view of one data-harness table; `market` prunes the partition before any file is opened."""
    pattern = LAKE / domain / table / (f"market={market}" if market else "*") / "*.parquet"
    return pl.scan_parquet(str(pattern), hive_partitioning=True)


def window(symbol: str, start: str, end: str) -> pl.DataFrame:
    lf = scan_table("prices", "equity_ohlcv_1d", market="us")
    return (
        lf.filter((pl.col("symbol") == symbol) & (pl.col("date") >= pl.lit(start).str.to_date()) & (pl.col("date") <= pl.lit(end).str.to_date()))
        .select("date", "symbol", "close", "volume")
        .sort("date")
        .collect()
    )
```

## 3. Out-of-core aggregation
```python
def summary_by_symbol(lf: pl.LazyFrame) -> pl.DataFrame:
    """Cross-sectional summary of a (symbol, date, close) table with streaming execution: batches pass through RAM, the table is never materialised."""
    return (
        lf.sort("date")
        .with_columns(pl.col("close").pct_change().over("symbol").alias("returns"))
        .group_by("symbol")
        .agg([
            pl.len().alias("total_observations"),
            pl.col("date").min().alias("start_date"),
            pl.col("date").max().alias("end_date"),
            (pl.col("returns").std() * (252 ** 0.5)).alias("annualized_vol"),
        ])
        .sort("total_observations", descending=True)
        .collect(engine="streaming")
    )
```
The same in SQL, which DuckDB runs out of core: `dh sql "select symbol, count(*) n, min(date), max(date) from equity_ohlcv_1d where market = 'us' group by 1 order by n desc limit 20"`.

## 4. Point-in-time as-of joins on big data
Join slow data on the instant the public could know it (`available_at`), never on the period it describes (`data-harness` skill, `references/point-in-time.md`):
```python
def point_in_time_join(prices: pl.DataFrame, macro: pl.DataFrame) -> pl.DataFrame:
    """prices: date, symbol, close.  macro: available_at (datetime, UTC), value of one series, already lagged by its publication delay."""
    macro = macro.sort("available_at").with_columns(pl.col("available_at").dt.date().alias("known_on"))
    return prices.sort("date").join_asof(macro, left_on="date", right_on="known_on", strategy="backward")
```

## 5. Rules
- The lake is read-only for hypo-harness. Intermediate results go in `researches/<id>/results/` as small CSV/JSON, never as copies of market tables.
- Parquet column projection and `filter` before `collect`; avoid `.to_pandas()` and Python loops over rows.
- A table that is missing, stale or wrong is fixed in data-harness (`dh doctor`, `dh validate`, `data-harness` skill `references/ingest-and-extract.md`), not patched here.
