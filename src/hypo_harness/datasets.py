"""The bridge to data-harness (`dh`): hypo-harness never stores or copies market data, it asks `dh`.

Order of attempts for every call: the `data_harness` Python package if it is importable in this environment (in-process, warm in the daemon),
else the `dh` executable (`dh api <endpoint> '<json>'`, itself fast through its own daemon). Answers are cached for a short time, so the dashboard
and repeated CLI calls do not ask twice. When neither is available the functions answer `{"ok": False, "error": ...}`; they never raise.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from typing import Any

from . import config

CACHE_SECS = 60.0
CALL_TIMEOUT = 120
_CACHE: dict[str, tuple[float, dict]] = {}


def dh_executable() -> str | None:
    explicit = os.environ.get("DH_BIN", "").strip()
    if explicit:
        return explicit if os.access(explicit, os.X_OK) else None
    return shutil.which("dh")


def _in_process():
    try:
        from data_harness import api  # type: ignore[import-not-found]

        return api
    except Exception:
        return None


def lake_info() -> dict[str, Any]:
    """Is data-harness reachable, and is there a lake? Reads the directory only: nothing is loaded."""
    home = config.dh_home()
    data = home / "data"
    tables = 0
    try:
        tables = sum(1 for d in data.iterdir() if d.is_dir()) if data.is_dir() else 0
    except OSError:
        pass
    exe = dh_executable()
    return {"dh_command": exe, "python_package": _in_process() is not None, "home": str(home), "lake": data.is_dir() and tables > 0,
            "table_dirs": tables, "dashboard": config.dh_url(), "available": bool(exe or _in_process())}


def call(endpoint: str, params: dict | None = None, *, cache: bool = True) -> dict:
    """-> {"ok": True, "data": ...} or {"ok": False, "error": ...} exactly as `dh api` answers."""
    params = params or {}
    key = endpoint + "\0" + json.dumps(params, sort_keys=True)
    hit = _CACHE.get(key)
    if cache and hit and time.monotonic() - hit[0] < CACHE_SECS:
        return hit[1]
    result = _call_uncached(endpoint, params)
    if cache and result.get("ok"):
        _CACHE[key] = (time.monotonic(), result)
        if len(_CACHE) > 256:
            _CACHE.pop(next(iter(_CACHE)))
    return result


def clear_cache() -> None:
    _CACHE.clear()


def _call_uncached(endpoint: str, params: dict) -> dict:
    api = _in_process()
    if api is not None:
        try:
            return api.call(endpoint, params, actions=False)
        except Exception as exc:
            return {"ok": False, "error": f"data-harness: {type(exc).__name__}: {str(exc)[:300]}"}
    exe = dh_executable()
    if exe is None:
        return {"ok": False, "error": "data-harness is not available: install it (the `dh` command) and run `dh install`; hypo-harness never keeps market data of its own"}
    try:
        proc = subprocess.run([exe, "api", endpoint, json.dumps(params)], capture_output=True, text=True, timeout=CALL_TIMEOUT, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"ok": False, "error": f"data-harness call failed: {type(exc).__name__}: {exc}"}
    try:
        out = json.loads(proc.stdout)
    except ValueError:
        return {"ok": False, "error": f"data-harness answered something that is not JSON (exit {proc.returncode}): {(proc.stderr or proc.stdout)[:300].strip()}"}
    return out if isinstance(out, dict) else {"ok": False, "error": "unexpected data-harness answer"}


# ------------------------------------------------------------------------------------------------ the two operations the harness offers
def list_tables(domain: str | None = None) -> dict:
    """Tables of the lake with coverage (id, title, domain, freq, rows, from, to, sources, ...)."""
    res = call("tables", {"domain": domain} if domain else {})
    if res.get("ok"):
        res = {"ok": True, "data": [{k: t.get(k) for k in ("id", "title", "domain", "freq", "rows", "from", "to", "symbols", "mb", "columns", "stale", "age_days")}
                                    for t in res["data"]]}
    return res


def preview(table: str, market: str | None = None, limit: int = 20) -> dict:
    """The first rows of one table: {"table", "total", "columns", "rows"}."""
    if not isinstance(table, str) or not table.replace("_", "").isalnum():
        return {"ok": False, "error": f"invalid table id {table!r}"}
    limit = max(1, min(int(limit), 1000))
    params: dict[str, Any] = {"table": table, "limit": limit}
    if market:
        params["market"] = market
    res = call("rows", params)
    if res.get("ok"):
        d = res["data"]
        res = {"ok": True, "data": {"table": d.get("table", table), "total": d.get("total"), "returned": d.get("returned"),
                                    "columns": d.get("columns", []), "rows": d.get("rows", [])}}
    return res
