# The `hph` CLI and its warm daemon

`hph` is two layers.

**Layer 1: the lazy front end.** `hph` itself imports only the standard library. `--help`, `--version` and the dispatch to the daemon never import `fastembed`, `onnxruntime`, `numpy`, `polars`, `psycopg` or `torch`; each command imports what it needs when it runs.

**Layer 2: the warm daemon.** The read commands (`search`, `list`, `show`, `datasets`, `dataset`, `reports`, `api`, `status`, `doctor`) are sent over a Unix socket to a background process that keeps the embedding model, the database connection and the data-harness bridge loaded. The first read command starts the daemon and answers cold; later ones are served warm. If the daemon is missing, stale or refuses, the command silently runs in-process: the output is the same.

| | |
|---|---|
| socket, pid | `~/.cache/equitysi-hph/run/hph.sock` (directory `0700`, socket `0600`), `hph.pid`, next to the state in `HPH_HOME` |
| security | the daemon accepts only the same user (peer uid check); it forwards the client's `HPH_*`, `DATABASE_*`, `SQLITE_*`, `POSTGRES_*`, `DH_*` environment and working directory per request and restores them after |
| idle exit | `HPH_DAEMON_IDLE_SECS` (default 1800) |
| upgrade | a daemon whose code changed on disk exits and is respawned by the next call |
| off | `HPH_NO_DAEMON=1`; the commands that write (`audit`, `db-*`, `run`, `install`, `web`) never use it |
| control | `hph daemon start | stop | status | run` |

## Measured timings

Machine: 16 cores, shared and loaded (load average about 15 while measuring), SQLite + sqlite-vec, `BAAI/bge-small-en-v1.5`, the 22 studies imported. 5 runs each.

| command | before (v2, `python run.py ...`) | after (`hph`) min / median |
|---|---|---|
| `--help` | 0.50 to 0.65 s | **48 / 54 ms** (daemon up: 43 / 45 ms) |
| cold `search "equity crash safe haven treasuries"` (no daemon) | not measured: needs PyTorch and the MiniLM weights, which are no longer part of the install | 850 / 930 ms |
| cold `list` (no daemon) | not measured | 105 / 178 ms |
| **warm `search` via the daemon** | no equivalent | **47 / 51 ms** |
| **warm `list` via the daemon** | no equivalent | **36 / 40 ms** |
| warm `api hypotheses` | no equivalent | 40 / 45 ms |

Targets from the design: `--help` < 100 ms, warm `search`, `list`, `api` < 150 ms (search < 200 ms).
The daemon needs a few seconds after the first call to load the model before the socket serves; calls in that window run in-process.
The spawn is rate limited (30 s) so a broken installation does not fork a process per call.

## Reproduce

```bash
export HPH_HOME=$(mktemp -d); hph db-import
time hph --help; time HPH_NO_DAEMON=1 hph search "equity crash safe haven treasuries"
hph search "equity crash safe haven treasuries"; sleep 5; time hph search "equity crash safe haven treasuries"
hph daemon status; hph daemon stop
```
