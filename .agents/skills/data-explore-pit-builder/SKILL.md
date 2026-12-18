---
name: data-explore-pit-builder
description: Build point-in-time (PIT) event features from data-harness tables (central bank rate decisions, announcements, filings, corporate disclosures) with strict timestamp causality, and request new PIT tables through data-harness.
version: 2.0.0
author: hypo-harness
tags: [data, point-in-time, pit, fomc, announcements, events, data-harness]
---

# Point-in-Time (PIT) event features

## Overview
Event tables of data-harness (`policy_rate_decisions`, `central_bank_comms`, `earnings_events`, `filings`, `macro_release_calendar`, `capital_events`) carry the time words that make look-ahead impossible. This skill turns them into model-ready features. Read `references/point-in-time.md` of the `data-harness` skill first.

## Point-in-time causality principles
1. **Use the right time column.** `available_at` (UTC instant the public could first know it) decides what a model may see; `date` / `meeting_date` / `period_end` say what the fact is about; `effective_date` is when it legally applies. Never join on the reference period of a slow series.
2. **Never forward-fill before release.** A value is `null` until its `available_at`.
3. **Merging rule: Polars backward as-of join** on the announcement instant, after converting the market close to the same clock:
   ```python
   aligned = market_daily.join_asof(
       announcements.sort("available_at"),
       left_on="close_at",
       right_on="available_at",
       strategy="backward",
   )
   ```

## Recipe: Fed rate decisions as a daily state
```python
import polars as pl
import data_harness as dh

# columns: dh describe policy_rate_decisions  (market, bank, meeting_date, the rate before / after and the change, available_at)
d = dh.load("policy_rate_decisions", market=["us"]).sort("available_at")

days = dh.load("index_ohlcv_1d", symbols=["^GSPC"], start="2005-01-01").sort("date")
# a 14:00 US/Eastern announcement is known during that session, so a daily bar (close at 16:00 US/Eastern, 21:00 UTC) may use it
days = days.with_columns((pl.col("date").cast(pl.Datetime("us")) + pl.duration(hours=21)).dt.replace_time_zone(None).alias("close_at"))
pit = days.join_asof(d.select(["available_at", "meeting_date"]), left_on="close_at", right_on="available_at", strategy="backward")
```
Every number a study reports comes from such computed joins; event rows are never typed by hand.

## Quality control checklist
1. No duplicates across `(entity, available_at)`; chronological sort by the event timestamp.
2. Test the backward join against a daily index: the number of decisions seen on or before day t never exceeds the number announced by t.
3. Compare the count of events per year with the source calendar before trusting a sample.
4. Placebo dates (circular shift of the event series) must not produce the effect you report.

## A table that does not exist yet
Build and register it in data-harness (`data-harness` skill `references/ingest-and-extract.md`, `dh ingest-staged`, schema gate in `catalog/`), from an official feed with real timestamps, computing every value from the source. hypo-harness does not host data.
