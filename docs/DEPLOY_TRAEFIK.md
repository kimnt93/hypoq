# Deployment: Docker Compose and Traefik

```bash
make up                  # docker compose up -d --build: dashboard on http://localhost:9877, SQLite database in ~/.cache/equitysi-hph
make down
make up-traefik          # docker compose -f docker-compose.yml -f compose.traefik.yaml up -d --build
make down-traefik
docker compose --profile postgres up -d postgres      # optional PostgreSQL + pgvector (pgvector/pgvector:pg16)
```

## What runs
One image: the `hph` CLI (Python 3.12, locked with `uv.lock`) and the prebuilt Next.js dashboard (Node 22). The dashboard's API routes run `hph api ...` inside the container.
Mounts (`docker-compose.yml`): `${HOME}/.cache/equitysi-hph` read-write (database, model cache), `${HOME}/.cache/equitysi-dh` read-only (the data-harness lake), `./researches` and `./templates` read-only.
The container runs with `HPH_NO_DAEMON=1` (a daemon socket would land in the host's state directory); set it to `0` to keep the warm daemon inside the container.
The Datasets tab needs the `dh` command, so the image installs data-harness at build time: `DATA_HARNESS_SPEC` defaults to `https://github.com/EquitySI/data-harness/archive/refs/heads/main.tar.gz` (a source archive, no `git` needed). Override it in `.env` or the shell (`DATA_HARNESS_SPEC=<url, wheel or pip requirement> make up`). For an offline image without data-harness build with an empty value outside compose (`docker build --build-arg DATA_HARNESS_SPEC= .`); the tab then explains that data-harness is missing and links to its dashboard. Inside the container `DH_HOME=/var/lib/hph/dh` is the host lake mounted read-only; the image never holds market data.

## Traefik (`compose.traefik.yaml`)
Joins the external Docker network `${HPH_TRAEFIK_NETWORK:-traefik-network}` (`docker network create traefik-network`) and routes ``Host(`${HPH_TRAEFIK_HOST:-hph.equitysi.local}`)`` on the entrypoint `${HPH_TRAEFIK_ENTRYPOINT:-web}` to the container port `${HPH_PORT:-9877}`.
The health check is `GET /api/healthz` (the dashboard is up and `hph` answers; it reads no data).

| variable | default |
|---|---|
| `HPH_TRAEFIK_HOST` | `hph.equitysi.local` (add `127.0.0.1 hph.equitysi.local` to `/etc/hosts` for a local Traefik) |
| `HPH_TRAEFIK_NETWORK` | `traefik-network` |
| `HPH_TRAEFIK_ENTRYPOINT` | `web` |
| `HPH_PORT` | `9877` |

Verify the rendered labels without starting anything:
```bash
docker compose -f docker-compose.yml -f compose.traefik.yaml config | grep -i traefik
HPH_TRAEFIK_HOST=hph.example.test docker compose -f docker-compose.yml -f compose.traefik.yaml config | grep Host
```
The dashboard has no login: keep it on a trusted network.
