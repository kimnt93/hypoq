# Configuration: database, vectors, embeddings

Every variable is optional. Copy `.env.example` to `.env` (`make` and `docker compose` read it); a plain shell can `set -a; source .env; set +a`.
Values are read when needed, never at import time.

## Database and vector backend

| variable | default | meaning |
|---|---|---|
| `DATABASE_BACKEND` | `sqlite` | `sqlite` or `postgres` |
| `DATABASE_DSN` | built from the variables below | explicit DSN: `sqlite:///<path>` (`sqlite:////abs/path.db` for an absolute path) or `postgresql://user:pass@host:port/db`. Wins over everything. When `DATABASE_BACKEND` is also set it must agree with the scheme. The legacy `DATABASE_URL` is read as a fallback |
| `SQLITE_PATH` | `~/.cache/equitysi-hph/hph.db` | sqlite file (legacy `HYPOQ_DB` is honoured when `SQLITE_PATH` is not set) |
| `POSTGRES_HOST` / `POSTGRES_PORT` | `127.0.0.1` / `5432` | |
| `POSTGRES_USER` / `POSTGRES_PASSWORD` / `POSTGRES_DB` | `hph` / (empty) / `hph` | the password is URL-quoted into the DSN |
| `POSTGRES_SSLMODE` | (unset) | appended as `?sslmode=...` |

When `DATABASE_DSN` is not set the DSN is constructed: `sqlite:///<SQLITE_PATH>` or `postgresql://<user>:<password>@<host>:<port>/<db>[?sslmode=...]`. `hph status` shows it with the password hidden.

**SQLite + sqlite-vec** (default): vectors live in `hypothesis_embeddings` (BLOB, the source of truth, with the id of the model that made them) and are mirrored into a `vec0` virtual table
(`hypothesis_vec`, `distance_metric=cosine`) for native KNN. If the extension cannot be loaded the search uses an exact NumPy cosine over the stored vectors (`hph status` says `numpy`). An FTS5 index adds keyword hits.

**PostgreSQL + pgvector**: the `vector` extension, a `vector(384)` column, an HNSW index (`vector_cosine_ops`) and the cosine operator `<=>`; keyword hits come from a `to_tsvector` GIN index.
The role must be allowed to `CREATE EXTENSION vector` (the `pgvector/pgvector:pg16` image of `docker-compose.yml`, profile `postgres`, does). If you switch to a model with another dimension the column is altered and `hph db-migrate` refills it.

```bash
docker compose --profile postgres up -d postgres          # or: make install-pg
DATABASE_BACKEND=postgres POSTGRES_PASSWORD=... hph db-import
```

## Search

`hph search` fuses the vector neighbours with the keyword matches by reciprocal rank (vectors weigh more). The reported `similarity_score` is always the cosine of the query to the hypothesis; `match` says `hybrid`, `vector` or `keyword`.

## Embeddings

| variable | default | meaning |
|---|---|---|
| `HPH_EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | a fastembed text model (English). 384 dimensions, L2-normalised. After changing it run `hph db-migrate` (vectors from another model are never mixed: each carries its model id) |
| `HPH_MODEL_CACHE` | `~/.cache/equitysi-hph/models` | where fastembed keeps the ONNX file (about 67 MB, downloaded once from Hugging Face on first use; fastembed fetches the quantised ONNX build of the model) |

## State, daemon, dashboard, data-harness

| variable | default | meaning |
|---|---|---|
| `HPH_HOME` | `~/.cache/equitysi-hph` | database, model cache and `run/` (daemon socket) |
| `HPH_NO_DAEMON` | (unset) | `1` turns the warm daemon off |
| `HPH_DAEMON_IDLE_SECS` | `1800` | the daemon exits after this many idle seconds |
| `HPH_HOST` / `HPH_PORT` | `0.0.0.0` / `9877` | `hph web` and the container port |
| `NEXT_PUBLIC_DH_URL` | `http://dh.equitysi.local` | link to the data-harness dashboard in the status bar |
| `DATA_HARNESS_SPEC` | the `EquitySI/data-harness` source archive | build-time only: what the Docker image installs to get `dh` (see `docs/DEPLOY_TRAEFIK.md`) |
| `DH_BIN` / `DH_HOME` | `dh` on `PATH` / `~/.cache/equitysi-dh` | which `dh` to call, where its lake is (read-only) |
| `HPH_ROOT` | the checkout | folder that holds `researches/`, `templates/`, `skills/` |
| `HPH_AGENT_CMD_<NAME>` | built in | command template of one agent CLI for `hph run --execute` (`{prompt_file}`, `{root}`); legacy `HYPOQ_AGENT_CMD_<NAME>` still works |
| `TECTONIC_BIN` | `tectonic` on `PATH` | LaTeX engine for the paper |
| `ANYMD_BIN` | `anymd` on `PATH` | PDF-to-Markdown helper |
| `HPH_TRAEFIK_HOST` / `_NETWORK` / `_ENTRYPOINT` | `hph.equitysi.local` / `traefik-network` / `web` | see [`DEPLOY_TRAEFIK.md`](DEPLOY_TRAEFIK.md) |
