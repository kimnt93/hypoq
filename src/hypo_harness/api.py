"""The JSON API behind `hph api <endpoint> ['{"k":"v"}']`, the exact shape of `dh api`: {"ok": true, "data": ...} or {"ok": false, "error": ...}.

The Next.js dashboard, scripts and agents all use these endpoints; nothing reads the database or the data lake behind them.

    healthz                              liveness: touches nothing
    status                               backend, vector engine, embedding model, daemon and data-harness
    hypotheses  {status, domain, limit, q}   list, or semantic search when q is given
    hypothesis  {id}
    search      {q, limit, domain, status, min_score}
    datasets    {domain}                 tables of the data-harness lake
    dataset_preview {table, market, limit}   first rows of one table
    reports                              compiled research PDFs under researches/
    report_file {path}                   validated absolute path of one PDF (the dashboard streams it)
"""

from __future__ import annotations

import glob
from datetime import datetime
import json
import os
from typing import Any, Callable

from . import __version__, config

MAX_LIMIT = 200


def _int(params: dict, key: str, default: int, lo: int = 1, hi: int = MAX_LIMIT) -> int:
    try:
        n = int(params.get(key, default))
    except (TypeError, ValueError):
        raise ValueError(f"'{key}' must be an integer") from None
    return max(lo, min(n, hi))


def _str(params: dict, key: str) -> str | None:
    v = params.get(key)
    return str(v).strip() or None if v is not None else None


# ------------------------------------------------------------------------------------------------ status
def status_info(deep: bool = False) -> dict[str, Any]:
    """Everything `hph status` / `hph doctor` / the dashboard header show. Never loads the embedding model and never raises."""
    from . import daemon, datasets, embeddings

    info: dict[str, Any] = {"version": __version__}
    try:
        kind = config.backend()
        dsn = config.redact(config.dsn())
        db_info: dict[str, Any] = {"backend": kind, "dsn": dsn, "reachable": False}
    except config.ConfigError as exc:
        info["database"] = {"backend": None, "reachable": False, "error": str(exc)}
        db_info = info["database"]
        kind = None
    info["database"] = db_info
    info["vector"] = {"engine": None, "available": False}
    if kind:
        try:
            from . import db

            db.init_db()
            conn = db.get_connection()
            try:
                n = conn.rows("SELECT COUNT(*) AS n FROM hypotheses")[0]["n"]
                emb = conn.rows("SELECT COUNT(*) AS n FROM hypothesis_embeddings WHERE model_name = ?", (embeddings.get_model_id(),))[0]["n"]
            finally:
                conn.close()
            db_info.update(reachable=True, hypotheses=n, embedded=emb)
            info["vector"] = db.vector_engine()
        except Exception as exc:
            db_info["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
    model = embeddings.get_model_name()
    info["embedding"] = {"model": model, "model_id": embeddings.get_model_id(), "cached": embeddings.model_cached(model), "language": "English only",
                         "dimension": 384 if model == config.DEFAULT_EMBEDDING_MODEL else None}
    d = daemon.active_status()
    if d is None:
        d = daemon.ping(daemon.RunPaths())
    info["daemon"] = ({"running": True, "pid": d["pid"], "uptime": d["uptime"], "requests": d["requests"], "idle_left": d["idle_left"], "socket": d["socket"]}
                      if d else {"running": False, "disabled": config.daemon_disabled(), "socket": str(daemon.RunPaths().sock)})
    lake = datasets.lake_info()
    info["data_harness"] = lake
    if deep and lake["available"]:
        res = datasets.call("health", {})
        info["data_harness"]["health"] = res.get("data") if res.get("ok") else {"error": res.get("error")}
    info["dh_url"] = config.dh_url()
    return info


# ------------------------------------------------------------------------------------------------ endpoints
def healthz(params: dict) -> dict:
    return {"status": "ok", "service": "hypo-harness", "version": __version__}


def status(params: dict) -> dict:
    return status_info()


def hypotheses(params: dict) -> list[dict]:
    from . import db

    limit = _int(params, "limit", 100)
    q = _str(params, "q")
    if q:
        return db.search_hypotheses(q, top_k=limit, domain=_str(params, "domain"), status=_str(params, "status"))
    return db.list_hypotheses(status=_str(params, "status"), domain=_str(params, "domain"), limit=limit)


def hypothesis(params: dict) -> dict:
    from . import db

    try:
        hid = int(params["id"])
    except (KeyError, TypeError, ValueError):
        raise ValueError("'id' (integer) is required") from None
    row = db.get_hypothesis(hid)
    if row is None:
        raise KeyError(f"no hypothesis with id {hid}")
    return row


def search(params: dict) -> list[dict]:
    from . import db

    q = _str(params, "q")
    if not q:
        raise ValueError("'q' (an English query) is required")
    try:
        min_score = float(params.get("min_score", 0.0))
    except (TypeError, ValueError):
        raise ValueError("'min_score' must be a number") from None
    return db.search_hypotheses(q, top_k=_int(params, "limit", 10), min_score=min_score, domain=_str(params, "domain"), status=_str(params, "status"))


def _unwrap(res: dict) -> Any:
    if not res.get("ok"):
        raise ValueError(res.get("error", "data-harness error"))
    return res["data"]


def datasets_list(params: dict) -> Any:
    from . import datasets

    return _unwrap(datasets.list_tables(_str(params, "domain")))


def dataset_preview(params: dict) -> Any:
    from . import datasets

    table = _str(params, "table")
    if not table:
        raise ValueError("'table' is required")
    return _unwrap(datasets.preview(table, _str(params, "market"), _int(params, "limit", 20, 1, 1000)))


def resolve_inside(rel_path: str, subdir: str, suffix: str, root: str | None = None) -> str | None:
    """Absolute path of rel_path under <root>/<subdir> when it is an existing file with `suffix` inside that folder, else None."""
    base = str(root or config.repo_root())
    top = os.path.realpath(os.path.join(base, subdir))
    target = os.path.realpath(os.path.join(base, rel_path))
    try:
        if os.path.commonpath([top, target]) != top:
            return None
    except ValueError:
        return None
    if not target.lower().endswith(suffix) or not os.path.isfile(target):
        return None
    return target


def reports_inventory(root: str | None = None) -> list[dict]:
    base = str(root or config.repo_root())
    out = []
    for pdf in sorted(glob.glob(os.path.join(base, "researches", "*", "main.pdf"))):
        folder = os.path.dirname(pdf)
        title, decision = os.path.basename(folder).replace("_", " "), None
        try:
            with open(os.path.join(folder, "results", "empirical_results.json"), encoding="utf-8") as f:
                res = json.load(f)
            title, decision = res.get("title") or title, res.get("decision")
        except (OSError, ValueError):
            pass
        st = os.stat(pdf)
        out.append({"id": os.path.basename(folder), "title": title, "decision": decision, "pdf_path": os.path.relpath(pdf, base),
                    "size_kb": round(st.st_size / 1024), "updated": datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d")})
    return out


def reports(params: dict) -> list[dict]:
    return reports_inventory()


def report_file(params: dict) -> dict:
    rel = _str(params, "path")
    if not rel:
        raise ValueError("'path' is required")
    target = resolve_inside(rel, "researches", ".pdf")
    if target is None:
        raise KeyError("PDF file not found")
    return {"path": target, "name": os.path.basename(target), "size": os.path.getsize(target)}


ENDPOINTS: dict[str, Callable[[dict], Any]] = {
    "healthz": healthz, "status": status, "hypotheses": hypotheses, "hypothesis": hypothesis, "search": search, "datasets": datasets_list,
    "dataset_preview": dataset_preview, "reports": reports, "report_file": report_file,
}


def call(endpoint: str, params: dict | None = None) -> dict:
    """-> {"ok": True, "data": ...} or {"ok": False, "error": ...}. Never raises."""
    fn = ENDPOINTS.get(endpoint)
    if fn is None:
        return {"ok": False, "error": f"unknown endpoint '{endpoint}'. Endpoints: {', '.join(ENDPOINTS)}"}
    if not isinstance(params, dict):
        return {"ok": False, "error": "parameters must be a JSON object"}
    try:
        return {"ok": True, "data": fn(params)}
    except KeyError as e:
        return {"ok": False, "error": str(e.args[0]) if e.args else "not found"}
    except (ValueError, config.ConfigError) as e:
        return {"ok": False, "error": str(e)[:400]}
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {str(e)[:400]}"}


def dumps(obj: Any) -> str:
    return json.dumps(obj, default=str, separators=(",", ":"))
