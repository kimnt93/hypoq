# hypo-harness dashboard: the `hph` CLI (light dependencies only) + the prebuilt Next.js UI.
# The UI never reads the database or data: every /api route runs `hph api ...` in this container.

# ---- web build ------------------------------------------------------------------------------
FROM node:22-bookworm-slim AS web
WORKDIR /app/web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web ./
RUN npm run build

# ---- python environment (embedding model + sqlite-vec / pgvector driver, no research stack) ---
FROM python:3.12-slim-bookworm AS py
COPY --from=ghcr.io/astral-sh/uv:0.5 /uv /usr/local/bin/uv
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1
WORKDIR /app
RUN uv venv /opt/hph
ENV VIRTUAL_ENV=/opt/hph PATH=/opt/hph/bin:$PATH
RUN uv pip install "numpy>=1.24" "fastembed>=0.4" "sqlite-vec>=0.1.6" "psycopg[binary]>=3.1"
COPY pyproject.toml README.md ./
COPY src ./src
COPY hypoq ./hypoq
RUN uv pip install --no-deps .
# The `dh` command for the Datasets tab. The default is the data-harness source archive (no `git` needed
# in the build stage). Override with another URL, wheel or requirement, or pass an empty value to build
# an offline image without data-harness:  docker build --build-arg DATA_HARNESS_SPEC= .
ARG DATA_HARNESS_SPEC="https://github.com/EquitySI/data-harness/archive/refs/heads/main.tar.gz"
RUN if [ -n "$DATA_HARNESS_SPEC" ]; then uv pip install "$DATA_HARNESS_SPEC"; fi

# ---- runtime ----------------------------------------------------------------------------------
FROM python:3.12-slim-bookworm AS runtime
COPY --from=node:22-bookworm-slim /usr/local/bin/node /usr/local/bin/node
COPY --from=py /opt/hph /opt/hph
ENV PATH=/opt/hph/bin:$PATH \
    NODE_ENV=production \
    HPH_BIN=/opt/hph/bin/hph \
    HPH_ROOT=/app \
    HPH_HOME=/var/lib/hph/state \
    HPH_NO_DAEMON=1 \
    HPH_PORT=9877 \
    PORT=9877 \
    HOSTNAME=0.0.0.0
RUN useradd --no-create-home --home-dir /var/lib/hph --uid 1000 hph && mkdir -p /app /var/lib/hph/state /var/lib/hph/dh \
    && chown -R hph:hph /app /var/lib/hph
WORKDIR /app
COPY --from=web --chown=hph:hph /app/web/.next/standalone ./web
COPY --from=web --chown=hph:hph /app/web/.next/static ./web/.next/static
USER hph
EXPOSE 9877
HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request,os;urllib.request.urlopen('http://127.0.0.1:%s/api/healthz'%os.environ.get('PORT','9877'),timeout=4)" || exit 1
CMD ["node", "web/server.js"]
