---
name: data-exploration-js
description: JavaScript / TypeScript patterns for the Next.js dashboard and Node scripts of hypo-harness - call the hph CLI and its JSON API (never open the database or the data lake from Node), reshape rows with Arquero, and render them.
version: 2.0.0
author: hypo-harness
tags: [javascript, typescript, nextjs, arquero, hph-api, dashboard]
---

# JavaScript data exploration through `hph api`

## Overview
The dashboard (`web/`) and any Node script talk to hypo-harness through **one interface: the `hph` command** (`hph api <endpoint> '<json>'`, the same envelope as `dh api`). Node never opens SQLite or PostgreSQL, never reads the data lake and never decodes Parquet: `hph api` answers from the database and from data-harness, through the warm daemon when it runs (milliseconds per call).

Endpoints: `healthz`, `status`, `hypotheses {status, domain, limit, q}`, `hypothesis {id}`, `search {q, limit, domain, status}`, `datasets {domain}`, `dataset_preview {table, market, limit}`, `reports`, `report_file {path}`. Answers are `{"ok": true, "data": ...}` or `{"ok": false, "error": "..."}`.

## Recipe 1: call hph from a Next.js route (no shell, arguments as an array)
```typescript
import { execFile } from 'node:child_process';
import { promisify } from 'node:util';

const run = promisify(execFile);

export async function hphApi<T>(endpoint: string, params: Record<string, unknown> = {}): Promise<T> {
  const { stdout } = await run(process.env.HPH_BIN || 'hph', ['api', endpoint, JSON.stringify(params)], { timeout: 120_000, maxBuffer: 64 * 1024 * 1024 });
  const res = JSON.parse(stdout);
  if (!res.ok) throw new Error(res.error);
  return res.data as T;
}
```
Validate every request parameter before it goes into the JSON (the CLI validates again, but the route is the first line of defence); never build a shell string.

## Recipe 2: Arquero for reshaping rows that came back
```javascript
import * as aq from 'arquero';

const dt = aq.from(rows);            // rows from hphApi('dataset_preview', { table: 'equity_ohlcv_1d', limit: 100 })
const summary = dt
  .groupby('symbol')
  .rollup({ count: aq.op.count(), avg_close: aq.op.mean('close'), total_vol: aq.op.sum('volume') })
  .orderby(aq.desc('total_vol'))
  .objects();
```
Arquero is for small result sets. Anything large is aggregated in data-harness (`dh sql`) or Polars, and only the result reaches the browser.

## Recipe 3: hypotheses and semantic search
```typescript
const accepted = await hphApi('hypotheses', { status: 'ACCEPTED', limit: 50 });
const hits = await hphApi('search', { q: 'gold safe haven during equity crashes', limit: 10 });   // English queries only
```

## Rules
- English only in queries: translate before calling `search` (skill `hph-search`).
- PDF reports: `report_file` returns a validated absolute path under `researches/`; stream that file, never a path taken from the browser.
- Configuration (database, embedding model, data-harness link) belongs to the environment of the `hph` process, never to the browser.
