import json
import os
import re
import stat
import sys
import types

import pytest

from hypo_harness import api, cli, datasets

TABLES = [{"id": "us_equities_daily", "title": "US equities, daily", "domain": "equities", "freq": "1d", "rows": 1000, "from": "2000-01-03", "to": "2026-12-17",
           "symbols": 10, "mb": 1.5, "columns": 9, "stale": False, "age_days": 1, "grain": ["market", "symbol", "date"], "sources": [{"id": "x"}]}]


def _fake_dh(tmp_path, answers, log=None):
    """A `dh` executable that answers `dh api <endpoint> <json>` from a table and records every call."""
    script = tmp_path / "fake-dh"
    log = log or tmp_path / "dh-calls.log"
    script.write_text(f"""#!{sys.executable}
import json, sys
argv = sys.argv[1:]
open({str(log)!r}, "a").write(json.dumps(argv) + "\\n")
answers = json.loads({json.dumps(json.dumps(answers))})
assert argv[0] == "api", argv
print(json.dumps(answers.get(argv[1], {{"ok": False, "error": "unknown endpoint " + argv[1]}})))
""")
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return script, log


@pytest.fixture(autouse=True)
def _fresh_cache():
    datasets.clear_cache()
    yield
    datasets.clear_cache()


def test_no_data_harness_gives_a_clear_error_not_a_crash():
    res = datasets.list_tables()
    assert res["ok"] is False and "data-harness is not available" in res["error"] and "never keeps market data" in res["error"]
    assert datasets.lake_info()["available"] is False


def test_tables_are_listed_through_dh_api_and_trimmed(tmp_path, monkeypatch):
    script, log = _fake_dh(tmp_path, {"tables": {"ok": True, "data": TABLES}})
    monkeypatch.setenv("DH_BIN", str(script))
    res = datasets.list_tables("equities")
    assert res["ok"] and res["data"][0]["id"] == "us_equities_daily" and "grain" not in res["data"][0] and "sources" not in res["data"][0]
    assert json.loads(log.read_text().splitlines()[0]) == ["api", "tables", '{"domain": "equities"}']


def test_answers_are_cached_for_a_short_time(tmp_path, monkeypatch):
    script, log = _fake_dh(tmp_path, {"tables": {"ok": True, "data": TABLES}})
    monkeypatch.setenv("DH_BIN", str(script))
    datasets.list_tables()
    datasets.list_tables()
    assert len(log.read_text().splitlines()) == 1
    datasets.clear_cache()
    datasets.list_tables()
    assert len(log.read_text().splitlines()) == 2


def test_errors_are_not_cached(tmp_path, monkeypatch):
    script, log = _fake_dh(tmp_path, {})
    monkeypatch.setenv("DH_BIN", str(script))
    assert datasets.list_tables()["ok"] is False
    datasets.list_tables()
    assert len(log.read_text().splitlines()) == 2


def test_preview_passes_table_market_and_limit(tmp_path, monkeypatch):
    rows = {"ok": True, "data": {"table": "us_equities_daily", "total": 123, "returned": 2, "columns": [{"name": "symbol", "type": "String"}], "rows": [{"symbol": "A"}, {"symbol": "B"}],
                                 "sql": "SELECT ..."}}
    script, log = _fake_dh(tmp_path, {"rows": rows})
    monkeypatch.setenv("DH_BIN", str(script))
    res = datasets.preview("us_equities_daily", market="us", limit=2)
    assert res["ok"] and res["data"]["total"] == 123 and "sql" not in res["data"]
    assert json.loads(json.loads(log.read_text().splitlines()[0])[2]) == {"table": "us_equities_daily", "limit": 2, "market": "us"}


@pytest.mark.parametrize("bad", ["a b", "x;rm -rf /", "../etc", "", "t'--"])
def test_preview_rejects_unsafe_table_ids_before_calling_dh(bad, tmp_path, monkeypatch):
    script, log = _fake_dh(tmp_path, {"rows": {"ok": True, "data": {}}})
    monkeypatch.setenv("DH_BIN", str(script))
    assert datasets.preview(bad)["ok"] is False
    assert not log.exists()


def test_the_python_package_is_preferred_when_importable(monkeypatch):
    calls = []
    fake = types.ModuleType("data_harness")
    fake_api = types.ModuleType("data_harness.api")
    fake_api.call = lambda endpoint, params=None, actions=True: calls.append((endpoint, params, actions)) or {"ok": True, "data": TABLES}
    fake.api = fake_api
    monkeypatch.setitem(sys.modules, "data_harness", fake)
    monkeypatch.setitem(sys.modules, "data_harness.api", fake_api)
    res = datasets.list_tables()
    assert res["ok"] and calls == [("tables", {}, False)]                 # actions=False: hypo-harness can never start a dh update
    assert datasets.lake_info()["python_package"] is True


def test_dh_that_prints_garbage_is_reported(tmp_path, monkeypatch):
    script = tmp_path / "bad-dh"
    script.write_text(f"#!{sys.executable}\nprint('not json at all')\n")
    script.chmod(0o755)
    monkeypatch.setenv("DH_BIN", str(script))
    res = datasets.call("tables", {})
    assert res["ok"] is False and "not JSON" in res["error"]


def test_lake_info_reads_directories_only(tmp_path, monkeypatch):
    home = tmp_path / "lake"
    (home / "data" / "equities__us").mkdir(parents=True)
    monkeypatch.setenv("DH_HOME", str(home))
    info = datasets.lake_info()
    assert info["lake"] is True and info["table_dirs"] == 1 and info["dashboard"] == "http://dh.equitysi.local"


def test_cli_datasets_and_preview_delegate_to_dh(tmp_path, monkeypatch, capsys):
    rows = {"ok": True, "data": {"table": "us_equities_daily", "total": 5, "returned": 1, "columns": [{"name": "symbol", "type": "String"}, {"name": "close", "type": "Float64"}],
                                 "rows": [{"symbol": "AAPL", "close": 123.5}]}}
    script, log = _fake_dh(tmp_path, {"tables": {"ok": True, "data": TABLES}, "rows": rows})
    monkeypatch.setenv("DH_BIN", str(script))
    assert cli.run(["datasets", "--domain", "equities"]) == 0
    assert "us_equities_daily" in capsys.readouterr().out
    assert cli.run(["datasets", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)[0]["rows"] == 1000
    assert cli.run(["dataset", "preview", "us_equities_daily", "--market", "us", "--limit", "1"]) == 0
    assert "AAPL" in capsys.readouterr().out
    assert cli.run(["dataset", "preview", "bad table"]) == 1


def test_api_endpoints_wrap_dh_errors_into_the_envelope(tmp_path, monkeypatch):
    res = api.call("datasets", {})
    assert res["ok"] is False and "data-harness is not available" in res["error"]
    assert api.call("dataset_preview", {})["error"] == "'table' is required"


def test_no_market_data_is_stored_in_the_repository():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    assert not os.path.isdir(os.path.join(root, "data"))
    leftovers = []
    for base, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in (".git", ".venv", "node_modules", ".next", ".pytest_cache")]
        leftovers += [os.path.join(base, f) for f in files if f.endswith(".parquet")]
    assert not leftovers, leftovers
    for name in ("download_all.py", "build_datasets.py", "verify_datasets.py", "update_data_docs.py"):
        assert not os.path.exists(os.path.join(root, "scripts", name))


DH_ARCHIVE = "https://github.com/EquitySI/data-harness/archive/refs/heads/main.tar.gz"


def _repo_file(name):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, name), encoding="utf-8") as fh:
        return fh.read()


def test_docker_build_installs_data_harness_by_default():
    assert f'ARG DATA_HARNESS_SPEC="{DH_ARCHIVE}"' in _repo_file("Dockerfile")
    compose = _repo_file("docker-compose.yml")
    assert "DATA_HARNESS_SPEC: ${DATA_HARNESS_SPEC:-" + DH_ARCHIVE + "}" in compose
    assert "DH_HOME: /var/lib/hph/dh" in compose
    assert "${HOME}/.cache/equitysi-dh:/var/lib/hph/dh:ro" in compose
    assert "DATA_HARNESS_SPEC=" + DH_ARCHIVE in _repo_file(".env.example")


def test_runtime_image_has_no_git():
    runtime = _repo_file("Dockerfile").split("AS runtime", 1)[1]
    assert "git" not in runtime.replace("github", "").lower()


LEGACY_DH_SKILL = re.compile(
    r"/dh:(manager|catalog|load|conventions|point-in-time|panel|validate|ingest|extract|pdf-understand|equities|"
    r"indices-etf-factors|market-structure|commodities|fx-crypto|macro|fundamentals|vietnam-market|events-text)\b"
)


def test_no_legacy_data_harness_skill_references():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    paths = [os.path.join(root, name) for name in ("AGENTS.md", "DATA.md", "README.md")]
    for top in ("skills", ".agents/skills", "src/hypo_harness"):
        for base, dirs, files in os.walk(os.path.join(root, top)):
            dirs[:] = [d for d in dirs if d != "__pycache__"]
            paths += [os.path.join(base, f) for f in files if f.endswith((".md", ".py", ".txt", ".toml", ".yaml", ".yml", ".json"))]
    assert len(paths) > 10
    hits = []
    for path in paths:
        with open(path, encoding="utf-8") as fh:
            for no, line in enumerate(fh, 1):
                if LEGACY_DH_SKILL.search(line):
                    hits.append(f"{os.path.relpath(path, root)}:{no}: {line.strip()}")
    assert not hits, "\n".join(hits)


def test_hph_skills_and_agent_skills_stay_in_sync():
    for name in ("hph-manager", "hph-loop", "hph-search"):
        assert _repo_file(f"skills/{name}/SKILL.md") == _repo_file(f".agents/skills/{name}/SKILL.md"), name
