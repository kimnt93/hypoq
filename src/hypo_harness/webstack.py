"""`hph web`: the dashboard in one command.

    hph web                      dashboard on HPH_HOST:HPH_PORT (defaults 0.0.0.0:9877)
    HPH_PORT=9000 HPH_HOST=127.0.0.1 hph web
    hph web --dev                Next.js dev server with hot reload (source checkout)

The dashboard is a Node process. Every one of its API routes runs `hph api <endpoint>` (the same CLI, through the warm daemon when there is one) and
never opens the database or the data lake itself. In the Docker image the dashboard is the prebuilt standalone server; in a source checkout `web/` is
installed and built on first use. Standard library only.
"""

from __future__ import annotations

import os
import shutil
import signal
import socket
import subprocess
import sys
from pathlib import Path

from . import config


def web_dir() -> Path:
    return config.repo_root() / "web"


def _newest(path: Path, skip: tuple[str, ...]) -> float:
    latest = 0.0
    for dirpath, dirs, files in os.walk(path):
        dirs[:] = [d for d in dirs if d not in skip]
        for f in files:
            latest = max(latest, os.stat(os.path.join(dirpath, f)).st_mtime)
    return latest


def _node_command(host: str, port: int, dev: bool, log) -> tuple[list[str], Path]:
    web = web_dir()
    standalone = web / "server.js"                      # Docker image: prebuilt Next.js standalone server
    if standalone.exists() and not dev:
        return ["node", str(standalone)], web
    if not (web / "package.json").exists():
        raise SystemExit(f"the dashboard sources are not here ({web}); run hph web from a hypo-harness checkout")
    npm = shutil.which("npm") or sys.exit("npm is needed to build the dashboard (https://nodejs.org). No Node? Use Docker: make up")
    if not (web / "node_modules" / "next").exists():
        log("hph web: installing the dashboard's dependencies (first run only) ...")
        subprocess.run([npm, "install", "--no-audit", "--no-fund"], cwd=web, check=True)
    next_bin = str(web / "node_modules" / ".bin" / "next")
    if dev:
        return [next_bin, "dev", "-H", host, "-p", str(port)], web
    build_id = web / ".next" / "BUILD_ID"
    stale = (not build_id.exists() or _newest(web / "src", ()) > build_id.stat().st_mtime
             or max((web / n).stat().st_mtime for n in ("package.json", "next.config.mjs")) > build_id.stat().st_mtime)
    if stale:
        log("hph web: building the dashboard (first run, or the sources changed) ...")
        subprocess.run([npm, "run", "build"], cwd=web, check=True)
    return [next_bin, "start", "-H", host, "-p", str(port)], web


def _in_use(port: int) -> bool:
    with socket.socket() as sock:
        sock.settimeout(1)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def hph_command() -> str:
    """The `hph` the dashboard runs for its API routes: this very installation."""
    exe = Path(sys.argv[0]).resolve() if sys.argv and sys.argv[0].endswith("hph") else None
    return str(exe) if exe and exe.exists() else (shutil.which("hph") or "hph")


def run(host: str | None, port: int | None, dev: bool = False, log=lambda m: print(m, flush=True)) -> int:
    host, port = config.web_settings(host, port)
    if not shutil.which("node") and not (web_dir() / "server.js").exists():
        raise SystemExit("node >= 22 is needed for the dashboard (https://nodejs.org). No Node? Use Docker: make up")
    cmd, cwd = _node_command(host, port, dev, log)
    if _in_use(port):
        raise SystemExit(f"port {port} is already in use: choose another with HPH_PORT=<port> hph web")
    env = {**os.environ, "HPH_BIN": hph_command(), "PORT": str(port), "HOSTNAME": host, "NODE_ENV": "development" if dev else "production"}
    child = subprocess.Popen(cmd, cwd=cwd, env=env)
    shown = "localhost" if host in ("0.0.0.0", "::", "") else host
    log(f"hph web: dashboard on http://{shown}:{port}" + ("  (listening on all interfaces, no login: keep it on a trusted network)" if host in ("0.0.0.0", "::") else "")
        + "   Ctrl+C to stop")
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda *_: child.terminate())
    try:
        return child.wait()
    except KeyboardInterrupt:
        child.terminate()
        try:
            child.wait(10)
        except subprocess.TimeoutExpired:
            child.kill()
        return 0
