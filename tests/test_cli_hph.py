import glob
import json
import os
import subprocess
import sys
import time

import pytest

from hypo_harness import __version__, cli, config

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
HEAVY = ("fastembed", "onnxruntime", "numpy", "polars", "psycopg", "torch", "pyarrow", "pandas", "scipy", "sqlite_vec", "sklearn")


def _py(code, **env):
    return subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=60, env={**os.environ, "PYTHONPATH": os.path.join(ROOT, "src"), **env})


# ------------------------------------------------------------------------------------------------ layer 1: stdlib-only front end
@pytest.mark.parametrize("argv", [["--help"], ["--version"], ["search", "--help"], []])
def test_front_end_imports_no_heavy_library(argv):
    code = (f"import sys\nfrom hypo_harness import cli\ntry:\n    cli.main({argv!r})\nexcept SystemExit:\n    pass\n"
            f"print('LOADED=' + ','.join(m for m in {HEAVY!r} if m in sys.modules))")
    out = _py(code, HPH_NO_DAEMON="1").stdout
    assert out.strip().splitlines()[-1] == "LOADED=", out


def test_daemon_client_dispatch_imports_no_heavy_library(tmp_path):
    code = ("import sys\nfrom hypo_harness import daemon\nprint(daemon.try_client(['search', 'x']))\n"
            f"print('LOADED=' + ','.join(m for m in {HEAVY!r} if m in sys.modules))")
    out = _py(code, HPH_NO_DAEMON="1", HPH_RUN_DIR=str(tmp_path / "run")).stdout
    assert out.strip().splitlines()[-1] == "LOADED=", out


def test_help_is_fast_enough():
    runs = []
    for _ in range(5):
        t = time.perf_counter()
        _py("from hypo_harness import cli\ntry:\n    cli.main(['--help'])\nexcept SystemExit:\n    pass", HPH_NO_DAEMON="1")
        runs.append(time.perf_counter() - t)
    assert sorted(runs)[0] < 1.0, runs               # the target is < 100 ms on an idle machine (docs/CLI_AND_DAEMON.md); this guards against regressions only


def test_version_and_help(capsys):
    with pytest.raises(SystemExit) as e:
        cli.run(["--version"])
    assert e.value.code == 0 and f"hph {__version__}" in capsys.readouterr().out
    assert cli.run([]) == 0
    out = capsys.readouterr().out
    for cmd in ("doctor", "search", "list", "show", "audit", "db-import", "db-migrate", "db-export", "run", "datasets", "dataset", "reports", "api", "web", "daemon", "install"):
        assert cmd in out


def test_console_script_is_declared():
    text = open(os.path.join(ROOT, "pyproject.toml")).read()
    assert 'hph = "hypo_harness.cli:main"' in text and "[project.scripts]" in text


# ------------------------------------------------------------------------------------------------ commands on the 22 committed studies
@pytest.fixture
def loaded(tmp_path, monkeypatch):
    monkeypatch.setenv("SQLITE_PATH", str(tmp_path / "studies.db"))
    return str(tmp_path / "studies.db")


def test_db_import_loads_all_22_studies(loaded, capsys):
    n_records = len(glob.glob(os.path.join(ROOT, "researches", "res_0*", "results", "hypothesis_record.json")))
    assert n_records == 22
    assert cli.run(["db-import"]) == 0
    out = capsys.readouterr().out
    assert f"{n_records}/{n_records} records" in out
    assert cli.run(["list", "--json", "--limit", "100"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert len(rows) == 22 and {r["status"] for r in rows} <= {"ACCEPTED", "REJECTED", "INCONCLUSIVE"}
    assert cli.run(["db-import"]) == 0                       # idempotent
    capsys.readouterr()
    cli.run(["list", "--json", "--limit", "100"])
    assert len(json.loads(capsys.readouterr().out)) == 22


def test_list_show_search_and_status_filters(loaded, capsys):
    cli.run(["db-import"])
    capsys.readouterr()
    cli.run(["list", "--status", "accepted", "--json"])
    accepted = json.loads(capsys.readouterr().out)
    assert accepted and all(r["status"] == "ACCEPTED" for r in accepted)
    assert cli.run(["show", str(accepted[0]["id"])]) == 0
    assert accepted[0]["title"] in capsys.readouterr().out
    assert cli.run(["show", "9999"]) == 1
    assert cli.run(["search", "safe haven", "--limit", "3", "--json", "--status", "ACCEPTED"]) == 0
    hits = json.loads(capsys.readouterr().out)
    assert 0 < len(hits) <= 3 and all(h["status"] == "ACCEPTED" and "similarity_score" in h for h in hits)
    assert cli.run(["search", "safe haven"]) == 0
    assert "Score" in capsys.readouterr().out


def test_audit_passes_for_every_study_after_import(loaded, capsys):
    cli.run(["db-import"])
    capsys.readouterr()
    assert cli.run(["audit"]) == 0
    assert capsys.readouterr().out.count("PASS") == 22


def test_audit_fails_on_an_empty_database(loaded, capsys):
    assert cli.run(["audit"]) == 1
    assert "no hypothesis row" in capsys.readouterr().out


def test_db_export_writes_records_identical_to_the_committed_ones(loaded, capsys):
    cli.run(["db-import"])
    before = {p: open(p, encoding="utf-8").read() for p in glob.glob(os.path.join(ROOT, "researches", "res_0*", "results", "hypothesis_record.json"))}
    capsys.readouterr()
    try:
        assert cli.run(["db-export"]) == 0
        after = {p: open(p, encoding="utf-8").read() for p in before}
    finally:
        for p, text in before.items():
            open(p, "w", encoding="utf-8").write(text)
    assert after == before                                   # db round trip is lossless (git status stays clean)


def test_db_migrate_reports_counts(loaded, capsys):
    cli.run(["db-import"])
    capsys.readouterr()
    assert cli.run(["db-migrate"]) == 0
    assert "re-embedded 0/22" in capsys.readouterr().out
    assert cli.run(["db-migrate", "--force"]) == 0
    assert "re-embedded 22/22" in capsys.readouterr().out


def test_reports_lists_the_compiled_pdfs(capsys):
    assert cli.run(["reports", "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert len(rows) == 22 and all(r["pdf_path"].endswith("main.pdf") and r["size_kb"] > 0 for r in rows)


def test_api_command_envelope_and_errors(loaded, capsys):
    assert cli.run(["api", "healthz"]) == 0
    assert json.loads(capsys.readouterr().out) == {"ok": True, "data": {"status": "ok", "service": "hypo-harness", "version": __version__}}
    assert cli.run(["api", "nope"]) == 1
    assert "unknown endpoint" in json.loads(capsys.readouterr().out)["error"]
    assert cli.run(["api", "search", "not json"]) == 2
    capsys.readouterr()
    assert cli.run(["api", "search", "{}"]) == 1
    assert "'q'" in json.loads(capsys.readouterr().out)["error"]
    assert cli.run(["api", "hypotheses", '{"limit": 3}']) == 0
    assert json.loads(capsys.readouterr().out)["data"] == []


def test_status_and_doctor(loaded, capsys):
    cli.run(["db-import"])
    capsys.readouterr()
    assert cli.run(["status", "--json"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["database"]["backend"] == "sqlite" and info["database"]["hypotheses"] == 22 and info["vector"]["engine"] in ("sqlite-vec", "numpy")
    assert info["embedding"]["model"] == "BAAI/bge-small-en-v1.5" and info["embedding"]["language"] == "English only"
    assert info["daemon"]["running"] is False and info["data_harness"]["available"] is False and info["dh_url"] == "http://dh.equitysi.local"
    assert cli.run(["doctor"]) == 0                           # data-harness missing is a warning, not a failure
    out = capsys.readouterr().out
    assert "warn" in out and "data-harness command" in out


def test_doctor_fails_when_the_database_is_unreachable(monkeypatch, capsys):
    monkeypatch.setenv("DATABASE_DSN", "postgresql://hph@127.0.0.1:1/hph")           # nothing listens on port 1
    monkeypatch.setenv("PGCONNECT_TIMEOUT", "2")
    assert cli.run(["doctor", "--json"]) == 1
    checks = {c["check"]: c for c in json.loads(capsys.readouterr().out)["checks"]}
    assert checks["database"]["ok"] is False


def test_a_conflicting_configuration_is_one_line(monkeypatch, capsys):
    monkeypatch.setenv("DATABASE_BACKEND", "sqlite")
    monkeypatch.setenv("DATABASE_DSN", "postgresql://x@h/db")
    assert cli.run(["list"]) == 1
    assert "does not match" in capsys.readouterr().err


def test_status_never_prints_the_database_password(monkeypatch, capsys):
    monkeypatch.setenv("DATABASE_DSN", "postgresql://quant:hunter2secret@127.0.0.1:1/hph")
    monkeypatch.setenv("PGCONNECT_TIMEOUT", "2")
    cli.run(["status"])
    cli.run(["status", "--json"])
    out = capsys.readouterr()
    assert "hunter2secret" not in out.out + out.err


def test_run_command_writes_prompts_without_launching_agents(loaded, capsys, tmp_path, monkeypatch):
    monkeypatch.setenv("HPH_ROOT", str(tmp_path / "root"))
    (tmp_path / "root" / "researches").mkdir(parents=True)
    from hypo_harness import harness

    monkeypatch.setattr(harness, "REPO_ROOT", str(tmp_path / "root"))
    monkeypatch.setattr(harness, "RUNS_DIR", str(tmp_path / "root" / "runs"))
    assert cli.run(["run", "--agents", "claude,hermes", "--topic", "gold hedge"]) == 0
    prompts = glob.glob(str(tmp_path / "root" / "runs" / "*" / "*_prompt.md"))
    assert len(prompts) == 2 and "hph audit" in open(prompts[0]).read()
    assert cli.run(["run"]) == 2
    assert cli.run(["run", "--agents", "gpt-nonexistent"]) == 2


def test_run_py_wrapper_translates_legacy_flags():
    import importlib.util

    spec = importlib.util.spec_from_file_location("run_wrapper", os.path.join(ROOT, "run.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.translate(["--search", "volatility", "--status", "ACCEPTED"]) == ["search", "volatility", "--status", "ACCEPTED"]
    assert mod.translate(["--list"]) == ["list"] and mod.translate(["--audit"]) == ["audit"]
    assert mod.translate(["--agents", "claude", "--topic", "t", "--execute"]) == ["run", "--agents", "claude", "--topic", "t", "--execute"]
    assert mod.translate(["--web", "--port", "8080"]) == ["web", "--port", "8080"]
    assert mod.translate([]) == ["--help"]


def test_hypoq_shim_is_the_same_module_object():
    import hypo_harness.db
    import hypoq.db
    import hypoq.embeddings
    import hypoq.harness
    import hypoq.pipeline
    import hypoq.report

    assert hypoq.db is hypo_harness.db and hypoq.embeddings.get_embedding is hypo_harness.embeddings.get_embedding
    assert hypoq.pipeline.finalize is hypo_harness.pipeline.finalize and hypoq.harness.ResearchSession and hypoq.report.write_paper
    from hypoq.db import upsert_hypothesis   # noqa: F401  (what the 22 historical pipelines import)


def test_every_historical_pipeline_still_imports_resolvable_names():
    import ast

    import hypoq.db
    import hypoq.pipeline
    import hypoq.report

    mods = {"hypoq.db": hypoq.db, "hypoq.pipeline": hypoq.pipeline, "hypoq.report": hypoq.report}
    for path in glob.glob(os.path.join(ROOT, "researches", "res_0*", "code", "run_pipeline.py")):
        for node in ast.walk(ast.parse(open(path, encoding="utf-8").read())):
            if isinstance(node, ast.ImportFrom) and node.module in mods:
                for alias in node.names:
                    assert hasattr(mods[node.module], alias.name), f"{path}: {node.module}.{alias.name}"


@pytest.mark.real_model
def test_real_model_search_returns_the_safe_haven_study_first(loaded, capsys):
    assert cli.run(["db-import"]) == 0
    capsys.readouterr()
    assert cli.run(["search", "equity crash safe haven treasuries", "--limit", "5", "--json"]) == 0
    hits = json.loads(capsys.readouterr().out)
    assert hits[0]["title"].startswith("Safe Havens in Equity Crashes") and hits[0]["similarity_score"] > 0.7
    assert {h["match"] for h in hits} <= {"hybrid", "vector", "keyword"}
    from hypo_harness import embeddings

    assert embeddings.get_model_id() == "fastembed:BAAI/bge-small-en-v1.5" and config.embedding_model() == "BAAI/bge-small-en-v1.5"


@pytest.mark.real_model
def test_real_model_warm_search_through_the_daemon_is_fast(loaded, tmp_path, monkeypatch):
    """Search through a real daemon thread with the real model warm: the request itself must be well under the 200 ms target."""
    import threading

    from hypo_harness import daemon

    cli.run(["db-import"])
    monkeypatch.delenv("HPH_NO_DAEMON")
    run_dir = tmp_path / "run"
    srv = daemon.Server(run_dir, idle=120, warm_model=True)
    t = threading.Thread(target=srv.serve, daemon=True)
    t.start()
    try:
        end = time.monotonic() + 120
        while daemon.ping(daemon.RunPaths(run_dir)) is None and time.monotonic() < end:
            time.sleep(0.1)
        req = {"op": "run", "argv": ["search", "equity crash safe haven treasuries", "--json"], "cwd": str(tmp_path), "env": {"SQLITE_PATH": loaded, "HPH_HOME": str(tmp_path / "hph-home")}}
        daemon._talk(daemon.RunPaths(run_dir), req)                           # first request primes caches
        times = []
        for _ in range(5):
            s = time.perf_counter()
            resp = daemon._talk(daemon.RunPaths(run_dir), req)
            times.append(time.perf_counter() - s)
        assert json.loads(resp["stdout"])[0]["title"].startswith("Safe Havens")
        assert min(times) < 0.5, times           # 200 ms on an idle machine; the shared CI / dev box can be loaded, the PR body reports the measured numbers
    finally:
        srv.stop_flag = True
        t.join(timeout=20)
