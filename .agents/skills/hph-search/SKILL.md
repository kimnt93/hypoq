---
name: hph-search
description: Search the hypothesis database before any research (deduplication). Searches English only - before calling `hph search` you MUST translate and normalize a non-English request (Vietnamese, Japanese, Chinese, ...) into a clean English quantitative research query. Semantic (BAAI/bge-small-en-v1.5) plus keyword hybrid search over SQLite+sqlite-vec or PostgreSQL+pgvector.
---

# hph-search: English-only semantic dedup search (`hph search`)

`hph search` embeds the query with **BAAI/bge-small-en-v1.5** (English, 384 dimensions, ONNX through fastembed) and ranks the stored hypotheses by cosine
similarity fused with an FTS keyword match. The model understands English only. A query in another language returns noise that looks plausible.

## Step 0 - the query transform (mandatory)
Before you call `hph search`, turn what the user wrote into **one clean English quantitative research query**:

1. **Translate** non-English text to English. Keep finance terms exact (tickers, index names, `VN-Index`, `Nikkei 225`, `CPI`, `HAC`).
2. **Normalize** to a research concept, not a sentence of chat: asset or universe, signal or mechanism, outcome, horizon. 4 to 15 words.
3. **Drop** filler (`please`, `I wonder if`), dates the user does not constrain, and instructions to you.
4. **Keep the user's meaning.** Do not add a hypothesis they did not state. If it is ambiguous, search two phrasings.

| User wrote | You search |
|---|---|
| `Vàng có phải là tài sản trú ẩn khi chứng khoán Mỹ sụt giảm mạnh không?` | `gold safe haven during large US equity market declines` |
| `米国債利回りの逆転は株価のリターンを予測するか` | `yield curve inversion predicts subsequent equity returns` |
| `外资净买入对越南股市次日收益的影响` | `foreign investor net buying and next-day returns of the Vietnamese equity market` |
| `volatility spillover giữa crypto và cổ phiếu công nghệ` | `volatility spillover between cryptocurrencies and technology stocks` |

Then run:
```bash
hph search "gold safe haven during large US equity market declines" --limit 8
hph search "yield curve inversion predicts equity returns" --status REJECTED --json
hph search "momentum" --domain fundamental_factors
```
Options: `--limit N` (default 10), `--domain D`, `--status ACCEPTED|REJECTED|INCONCLUSIVE|PENDING|RUNNING`, `--min-score X`, `--json`.
Python: `from hypo_harness.db import search_hypotheses` (English text only).

## Read the result
Each hit has `similarity_score` (cosine, 0 to 1) and `match`: `hybrid` (vector and keywords agree), `vector`, `keyword`. Rough guide for this model:
`>= 0.80` the same question; `0.65 - 0.80` the same topic, check the specification; `< 0.60` different. Read H0/H1 and the findings of the top hits (`hph show <id>`).

## What to do with it
- Top hit `ACCEPTED`: do not rerun the specification. Test an extension (sub-sample stability, another horizon or market, a macro-regime interaction).
- Top hit `REJECTED`: read why (power, costs, sample). Repeat it only with a different mechanism or data source. Say what is new.
- `INCONCLUSIVE`: state what additional power or data would decide it.
- No relevant hit: novel space. Write H0/H1 and continue with `hph-loop`.

## Empty results or errors
`hph status` shows the database and how many hypotheses are embedded. Empty database: `hph db-import`. Model missing offline: the first search downloads ~67 MB once
into `~/.cache/equitysi-hph/models`. Changed `HPH_EMBEDDING_MODEL`: `hph db-migrate`. Database backend and DSN come from `DATABASE_BACKEND` / `DATABASE_DSN` (see `.env.example`).
