# English-only search and the agent query transform

`hph search` is a hybrid search over the stored hypotheses (title, statement, H0, H1, findings, domain):

1. the query is embedded with **BAAI/bge-small-en-v1.5** through **fastembed** (ONNX Runtime on CPU; no PyTorch is imported by the CLI) with the BGE retrieval instruction;
2. the nearest hypotheses are found by cosine (sqlite-vec `vec0` or pgvector `<=>`);
3. an FTS keyword match (FTS5 or `to_tsvector`) adds exact-term hits;
4. the two rankings are fused by reciprocal rank; each hit keeps its cosine as `similarity_score`.

The model is **English only**. A query in another language returns plausible-looking noise, so `hph` does not try to guess: agents must transform the request first.

## The query transform (skills `hph-search`, `hph-manager`, `hph-loop`)

Before `hph search "<english query>"`:
1. translate any non-English request (Vietnamese, Japanese, Chinese, ...) to English, keeping tickers, index names and finance terms exact;
2. normalise it to a research concept: universe or asset, signal or mechanism, outcome, horizon (4 to 15 words), dropping chat filler and instructions;
3. keep the user's meaning; if ambiguous, search two phrasings.

| user wrote | agent searches |
|---|---|
| `Vàng có phải là tài sản trú ẩn khi chứng khoán Mỹ sụt giảm mạnh không?` | `gold safe haven during large US equity market declines` |
| `米国債利回りの逆転は株価のリターンを予測するか` | `yield curve inversion predicts subsequent equity returns` |
| `外资净买入对越南股市次日收益的影响` | `foreign investor net buying and next-day returns of the Vietnamese equity market` |

## Reading results

`>= 0.80` the same question; `0.65 - 0.80` the same topic (check the specification); `< 0.60` different. An `ACCEPTED` hit means test an extension, a `REJECTED` hit means do not repeat it without a new angle.

## Changing the model

`HPH_EMBEDDING_MODEL=<fastembed model> hph db-migrate` re-embeds every hypothesis from its stored text (add `--force` to redo all). Search also migrates on demand. Each vector stores the id of its model, so vectors of different models are never compared.
