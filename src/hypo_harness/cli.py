"""`hph`: the command line of hypo-harness.

This module imports the standard library only. Heavy libraries (numpy, fastembed, psycopg, polars) are imported inside the command that needs them,
so `hph --help` and the daemon client answer in a few milliseconds. Read commands are sent to the warm daemon (see `hypo_harness.daemon`).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from . import __version__, config, daemon

EPILOG = """\
hph doctor | status                          is everything in place? database, vector engine, embedding model, daemon, data-harness
hph search "<english query>" [--limit N] [--domain D] [--status S] [--json]    semantic + keyword search (English only: translate first)
hph list [--status S] [--domain D] [--json]  hypotheses            hph show ID [--json]   one hypothesis in full
hph audit                                    research integrity audit of researches/*
hph db-import | db-migrate [--force] | db-export    load records into the database | re-embed after a model change | back-fill records
hph run --agents claude,codex --topic "..." [--execute]    launch the agent CLIs on a protocol prompt
hph datasets [--domain D] [--json]           tables of data-harness            hph dataset preview TABLE [--market M] [--limit N] [--json]
hph reports [--json]                         compiled research PDFs            hph api ENDPOINT ['{"k":"v"}']   the JSON API the dashboard uses
hph web [--host H] [--port P]                dashboard + API (default 0.0.0.0:9877)
hph daemon start|stop|status|run             warm local daemon (auto-starts after the first read command; HPH_NO_DAEMON=1 turns it off)
hph install | uninstall                      the skills in every agent harness
"""

STATUSES = ["PENDING", "RUNNING", "ACCEPTED", "REJECTED", "INCONCLUSIVE"]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="hph", description="hph - hypo-harness: autonomous quantitative research on top of data-harness (dh).",
                                epilog=EPILOG, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", action="version", version=f"hph {__version__}")
    sub = p.add_subparsers(dest="cmd", metavar="COMMAND")

    def add(name, help_, **kw):
        return sub.add_parser(name, help=help_, description=help_, **kw)

    for name in ("status", "doctor"):
        s = add(name, "backend, vector engine, embedding model, daemon and data-harness" if name == "status" else "checks with a verdict; exit 1 when something blocks research")
        s.add_argument("--json", action="store_true")
    s = add("search", "semantic + keyword search of past hypotheses (English queries only)")
    s.add_argument("query", help="an English quantitative research query (translate other languages first)")
    s.add_argument("--limit", type=int, default=10)
    s.add_argument("--domain")
    s.add_argument("--status", choices=STATUSES, type=str.upper)
    s.add_argument("--min-score", type=float, default=0.0)
    s.add_argument("--json", action="store_true")
    s = add("list", "list hypotheses")
    s.add_argument("--status", choices=STATUSES, type=str.upper)
    s.add_argument("--domain")
    s.add_argument("--limit", type=int, default=100)
    s.add_argument("--json", action="store_true")
    s = add("show", "one hypothesis in full")
    s.add_argument("id", type=int)
    s.add_argument("--json", action="store_true")
    add("audit", "research integrity audit: code, results JSON, PDF and database must agree")
    s = add("db-import", "load researches/*/results/hypothesis_record.json into the configured database and embed them")
    s.add_argument("--records-dir", help="default: <repo>/researches")
    s = add("db-migrate", "re-embed hypotheses after changing HPH_EMBEDDING_MODEL")
    s.add_argument("--force", action="store_true", help="recompute every vector")
    add("db-export", "back-fill hypothesis_record.json files from the database")
    s = add("run", "write one protocol prompt per agent (dry run) or launch the agent CLIs")
    s.add_argument("--agents", help="comma-separated: claude,codex,pi,omp,hermes")
    s.add_argument("--agent")
    s.add_argument("--topic")
    s.add_argument("--domain")
    s.add_argument("--execute", action="store_true", help="launch the agent CLIs, then audit new research folders")
    s = add("datasets", "tables of the data-harness lake (delegates to dh; no data is stored here)")
    s.add_argument("--domain")
    s.add_argument("--json", action="store_true")
    s = add("dataset", "one data-harness table")
    dsub = s.add_subparsers(dest="action", metavar="preview", required=True)
    pv = dsub.add_parser("preview", help="first rows of a table")
    pv.add_argument("table")
    pv.add_argument("--market")
    pv.add_argument("--limit", type=int, default=20)
    pv.add_argument("--json", action="store_true")
    s = add("reports", "compiled research reports (PDF) under researches/")
    s.add_argument("--json", action="store_true")
    s = add("api", "the JSON API of the dashboard: hph api ENDPOINT ['{\"k\":\"v\"}']")
    s.add_argument("endpoint")
    s.add_argument("params", nargs="?", default="{}")
    s = add("web", "the dashboard (Next.js) and the API it calls")
    s.add_argument("--host")
    s.add_argument("--port", type=int)
    s.add_argument("--dev", action="store_true", help="Next.js dev server with hot reload")
    s = add("daemon", "warm local daemon: start | stop | status | run")
    s.add_argument("action", choices=["start", "stop", "status", "run"])
    s = add("install", "install the skills (hph-manager, hph-search, hph-loop) in every detected agent harness")
    s.add_argument("--agent", help="comma-separated harness names (default: detected ones)")
    s.add_argument("--all", action="store_true", help="every known harness")
    s.add_argument("--scope", choices=["user", "project"], default="user")
    s.add_argument("--dry-run", action="store_true")
    s = add("uninstall", "remove the skills hph installed")
    s.add_argument("--agent")
    s.add_argument("--yes", action="store_true")
    s.add_argument("--dry-run", action="store_true")
    return p


# ------------------------------------------------------------------------------------------------ output helpers
def _p(*a, **kw) -> None:
    print(*a, **kw)


def table(rows: list[dict], headers: list[str], keys: list[str], widths: dict[str, int] | None = None) -> None:
    if not rows:
        _p("No records found.")
        return
    cap = widths or {}
    cells = [[_fmt(r.get(k), cap.get(k, 60)) for k in keys] for r in rows]
    w = [max(len(h), *(len(c[i]) for c in cells)) for i, h in enumerate(headers)]
    _p(" | ".join(h.ljust(w[i]) for i, h in enumerate(headers)))
    _p("-+-".join("-" * x for x in w))
    for c in cells:
        _p(" | ".join(v.ljust(w[i]) for i, v in enumerate(c)))


def _fmt(v, cap: int) -> str:
    s = "" if v is None else (f"{v:.4g}" if isinstance(v, float) else str(v))
    return s if len(s) <= cap else s[: cap - 3] + "..."


def _json(obj) -> None:
    _p(json.dumps(obj, indent=2, default=str))


def _result(res: dict, as_json: bool, printer) -> int:
    if not res.get("ok"):
        print(f"hph: {res.get('error')}", file=sys.stderr)
        return 1
    if as_json:
        _json(res["data"])
    else:
        printer(res["data"])
    return 0


# ------------------------------------------------------------------------------------------------ commands
def cmd_status(a) -> int:
    from . import api

    info = api.status_info()
    if a.json:
        _json(info)
        return 0
    d, v, e, dm, dh = info["database"], info["vector"], info["embedding"], info["daemon"], info["data_harness"]
    _p(f"hph {info['version']}")
    _p(f"database    : {d.get('backend')}  {d.get('dsn', '')}  " + (f"{d.get('hypotheses', 0)} hypotheses, {d.get('embedded', 0)} embedded" if d["reachable"] else f"NOT REACHABLE {d.get('error', '')}"))
    _p(f"vector      : {v.get('engine') or '-'} {v.get('version') or ''}".rstrip())
    _p(f"embeddings  : {e['model']} ({e['language']}), model {'cached' if e['cached'] else 'not downloaded yet (first search downloads ~67 MB)'}")
    _p("daemon      : " + (f"running, pid {dm['pid']}, {dm['requests']} request(s)" if dm["running"] else ("disabled (HPH_NO_DAEMON)" if dm.get("disabled") else "not running (starts after the first read command)")))
    _p(f"data-harness: " + (f"dh {dh['dh_command'] or '(python package)'}; lake {'found' if dh['lake'] else 'EMPTY or missing'} at {dh['home']}" if dh["available"] else "dh NOT INSTALLED (hph datasets will not work)"))
    return 0


def cmd_doctor(a) -> int:
    from . import api

    info = api.status_info(deep=True)
    checks = []

    def check(name: str, ok: bool, detail: str, blocking: bool = True) -> None:
        checks.append({"check": name, "ok": ok, "detail": detail, "blocking": blocking})

    d, v, e, dm, dh = info["database"], info["vector"], info["embedding"], info["daemon"], info["data_harness"]
    check("database", d["reachable"], f"{d.get('backend')} {d.get('dsn', '')}" + ("" if d["reachable"] else f" - {d.get('error')}"))
    check("vector engine", bool(v.get("available")) or v.get("engine") == "numpy", f"{v.get('engine')} {v.get('version') or ''} {v.get('note', '')}".strip(), blocking=False)
    check("hypotheses loaded", d.get("hypotheses", 0) > 0, f"{d.get('hypotheses', 0)} (run `hph db-import` to load researches/*/results/hypothesis_record.json)", blocking=False)
    check("embeddings current", d.get("hypotheses", 0) == d.get("embedded", 0), f"{d.get('embedded', 0)}/{d.get('hypotheses', 0)} with {e['model_id']} (`hph db-migrate` re-embeds)", blocking=False)
    check("embedding model", e["cached"], f"{e['model']} " + ("on disk" if e["cached"] else "will download (~67 MB) on first use"), blocking=False)
    check("daemon", dm["running"] or bool(dm.get("disabled")), "running" if dm["running"] else ("disabled" if dm.get("disabled") else "not running: starts after the first read command"), blocking=False)
    check("data-harness command", bool(dh["available"]), str(dh["dh_command"] or "python package" if dh["available"] else "install data-harness: `dh doctor`"), blocking=False)
    check("data-harness lake", bool(dh["lake"]), dh["home"], blocking=False)
    if a.json:
        _json({"ok": all(c["ok"] or not c["blocking"] for c in checks), "checks": checks})
    else:
        for c in checks:
            _p(f"{'ok  ' if c['ok'] else ('FAIL' if c['blocking'] else 'warn')}  {c['check']:<22} {c['detail']}")
    return 0 if all(c["ok"] or not c["blocking"] for c in checks) else 1


def cmd_search(a) -> int:
    from . import api

    res = api.call("search", {"q": a.query, "limit": a.limit, "domain": a.domain, "status": a.status, "min_score": a.min_score})

    def show(hits):
        if not hits:
            _p("No matching hypotheses. Is the database loaded? `hph status`, `hph db-import`.")
            return
        _p(f'Search: "{a.query}"  ({len(hits)} hit(s), ranked by hybrid semantic + keyword score)\n')
        table(hits, ["ID", "Status", "Score", "Match", "Domain", "Metric", "p-val", "Title"],
              ["id", "status", "similarity_score", "match", "domain", "metric_value", "p_value", "title"], {"title": 70, "domain": 28})
        top = hits[0]
        _p(f"\nTop match: #{top['id']} {top['title']}\nH0: {top['null_hypothesis']}\nH1: {top['alt_hypothesis']}\nFindings: {top.get('summary_findings') or 'N/A'}")
        if top.get("pdf_path"):
            _p(f"PDF: {top['pdf_path']}")

    return _result(res, a.json, show)


def cmd_list(a) -> int:
    from . import api

    res = api.call("hypotheses", {"status": a.status, "domain": a.domain, "limit": a.limit})
    return _result(res, a.json, lambda rows: table(rows, ["ID", "Status", "Agent", "Domain", "Metric", "p-val", "Title"],
                                                   ["id", "status", "agent_name", "domain", "metric_value", "p_value", "title"], {"title": 70, "domain": 28}))


def cmd_show(a) -> int:
    from . import api

    def show(h):
        for k in ("id", "title", "status", "domain", "agent_name", "metric_name", "metric_value", "p_value", "confidence_level", "report_dir", "pdf_path"):
            _p(f"{k:<17}: {h.get(k)}")
        for k in ("statement", "null_hypothesis", "alt_hypothesis", "methodology", "summary_findings", "dataset_dependencies"):
            _p(f"\n{k}:\n{h.get(k)}")

    return _result(api.call("hypothesis", {"id": a.id}), a.json, show)


def cmd_audit(a) -> int:
    from .harness import audit_research, list_research_dirs, print_audit

    reports = [audit_research(d) for d in list_research_dirs()]
    print_audit(reports)
    return 0 if all(r["ok"] for r in reports) else 1


def cmd_db_import(a) -> int:
    import glob

    from . import db

    root = config.repo_root()
    rdir = a.records_dir or str(root / "researches")
    paths = sorted(glob.glob(os.path.join(rdir, "*", "results", "hypothesis_record.json")))
    if not paths:
        print(f"hph: no records under {rdir}/*/results/hypothesis_record.json (run a pipeline or `hph db-export`)", file=sys.stderr)
        return 1
    db.init_db()
    failed = 0
    for path in paths:
        rel = os.path.relpath(path, root)
        try:
            with open(path, encoding="utf-8") as f:
                hid = db.import_record(json.load(f))
            _p(f"  imported #{hid:<3} {rel}")
        except Exception as exc:
            failed += 1
            _p(f"  FAILED       {rel}: {exc}")
    try:
        stats = db.reembed_all()
    except Exception as exc:
        print(f"hph: records imported but embeddings are missing: {exc}\n     fix the embedding setup, then run `hph db-migrate`", file=sys.stderr)
        return 1
    _p(f">>> {len(paths) - failed}/{len(paths)} records in {config.redact(config.dsn())}; embedding model {stats['model']} ({stats['total']} hypotheses embedded)")
    return 1 if failed else 0


def cmd_db_migrate(a) -> int:
    from . import db

    try:
        stats = db.reembed_all(force=a.force)
    except Exception as exc:
        print(f"hph: {exc}", file=sys.stderr)
        return 1
    _p(f">>> embedding model {stats['model']}: re-embedded {stats['re_embedded']}/{stats['total']} hypotheses (previous: {stats['previous_models']})")
    return 0


def cmd_db_export(a) -> int:
    from . import db

    root, n = config.repo_root(), 0
    for h in db.list_hypotheses(limit=100000):
        rd = h.get("report_dir") or ""
        results_path = root / rd / "results" / "empirical_results.json"
        if not rd.startswith("researches/") or not results_path.is_file():
            continue
        record = db.build_record(h, json.loads(results_path.read_text(encoding="utf-8")), f"{rd}/code/run_pipeline.py")
        (root / rd / "results" / "hypothesis_record.json").write_text(json.dumps(record, indent=2, default=str) + "\n", encoding="utf-8")
        n += 1
        _p(f"  wrote {rd}/results/hypothesis_record.json")
    _p(f">>> {n} records written")
    return 0


def cmd_run(a) -> int:
    from .harness import ResearchSession

    agents = [x.strip() for x in a.agents.split(",") if x.strip()] if a.agents else ([a.agent.strip()] if a.agent else [])
    if not agents:
        print("hph run: give --agents claude,codex,... (or --agent)", file=sys.stderr)
        return 2
    try:
        ResearchSession(agents=agents, topic=a.topic, domain=a.domain).run(verbose=True, execute=a.execute)
    except ValueError as exc:
        print(f"hph run: {exc}", file=sys.stderr)
        return 2
    return 0


def cmd_datasets(a) -> int:
    from . import api

    def show(rows):
        _p(f"data-harness tables ({len(rows)}); a table is read with `hph dataset preview <id>` or `dh get <id>`\n")
        table(rows, ["Table", "Domain", "Freq", "Rows", "From", "To", "Title"], ["id", "domain", "freq", "rows", "from", "to", "title"], {"title": 60})

    return _result(api.call("datasets", {"domain": a.domain}), a.json, show)


def cmd_dataset(a) -> int:
    from . import api

    def show(d):
        _p(f"{d['table']}: {d.get('total')} rows total, showing {d.get('returned')}\n")
        cols = [c["name"] if isinstance(c, dict) else c for c in d.get("columns", [])]
        table(d.get("rows", []), cols, cols, {c: 24 for c in cols})

    return _result(api.call("dataset_preview", {"table": a.table, "market": a.market, "limit": a.limit}), a.json, show)


def cmd_reports(a) -> int:
    from . import api

    return _result(api.call("reports", {}), a.json, lambda rows: table(rows, ["Study", "Decision", "KB", "Updated", "Title"], ["id", "decision", "size_kb", "updated", "title"], {"title": 80}))


def cmd_api(a) -> int:
    from . import api

    try:
        params = json.loads(a.params)
    except ValueError:
        print(api.dumps({"ok": False, "error": "parameters must be a JSON object, e.g. '{\"q\":\"volatility\"}'"}))
        return 2
    res = api.call(a.endpoint, params)
    _p(api.dumps(res))
    return 0 if res.get("ok") else 1


def cmd_web(a) -> int:
    from . import webstack

    return webstack.run(a.host, a.port, dev=a.dev)


def cmd_daemon(a) -> int:
    return daemon.cli(a.action)


def cmd_install(a) -> int:
    from . import install

    return install.install(a.agent, a.all, a.scope, a.dry_run)


def cmd_uninstall(a) -> int:
    from . import install

    return install.uninstall(a.agent, a.yes, a.dry_run)


COMMANDS = {"status": cmd_status, "doctor": cmd_doctor, "search": cmd_search, "list": cmd_list, "show": cmd_show, "audit": cmd_audit,
            "db-import": cmd_db_import, "db-migrate": cmd_db_migrate, "db-export": cmd_db_export, "run": cmd_run, "datasets": cmd_datasets,
            "dataset": cmd_dataset, "reports": cmd_reports, "api": cmd_api, "web": cmd_web, "daemon": cmd_daemon, "install": cmd_install,
            "uninstall": cmd_uninstall}


def run(argv: list[str]) -> int:
    """Run one command in this process (what the daemon calls for every request)."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.cmd:
        parser.print_help()
        return 0
    try:
        return int(COMMANDS[args.cmd](args) or 0)
    except config.ConfigError as exc:
        print(f"hph: {exc}", file=sys.stderr)
        return 2
    except BrokenPipeError:
        return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    code = daemon.try_client(argv)
    if code is not None:
        return code
    return run(argv)


if __name__ == "__main__":
    sys.exit(main())
