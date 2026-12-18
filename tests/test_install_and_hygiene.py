import os
import re
import subprocess

import pytest

from hypo_harness import install

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


@pytest.fixture
def fake_home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    (home / ".claude").mkdir(parents=True)
    (home / ".hermes").mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("PATH", str(tmp_path / "empty-bin"))
    return home


def test_install_copies_the_three_skills_into_detected_harnesses(fake_home, capsys):
    assert install.install(None, False, "user", False) == 0
    for root in (fake_home / ".claude" / "skills", fake_home / ".hermes" / "skills"):
        assert sorted(p.name for p in root.iterdir()) == ["hph-loop", "hph-manager", "hph-search"]
        assert (root / "hph-search" / "SKILL.md").is_file() and (root / "hph-search" / install.MARKER).is_file()
    assert not (fake_home / ".codex").exists() and not (fake_home / ".agents").exists()


def test_install_is_idempotent_and_leaves_foreign_directories_alone(fake_home, capsys):
    foreign = fake_home / ".claude" / "skills" / "hph-search"
    foreign.mkdir(parents=True)
    (foreign / "SKILL.md").write_text("someone else's skill")
    install.install(None, False, "user", False)
    install.install(None, False, "user", False)
    assert (foreign / "SKILL.md").read_text() == "someone else's skill" and not (foreign / install.MARKER).exists()
    assert "not installed by hph" in capsys.readouterr().out
    assert (fake_home / ".claude" / "skills" / "hph-manager" / install.MARKER).exists()


def test_uninstall_removes_only_marked_hph_skills(fake_home, capsys):
    install.install(None, False, "user", False)
    keep = fake_home / ".claude" / "skills" / "other-skill"
    keep.mkdir()
    (keep / "SKILL.md").write_text("x")
    assert install.uninstall(None, False, False) == 1                       # needs --yes
    assert install.uninstall(None, True, False) == 0
    assert keep.exists() and not (fake_home / ".claude" / "skills" / "hph-manager").exists()


def test_dry_run_changes_nothing(fake_home):
    install.install("claude", False, "user", True)
    assert not (fake_home / ".claude" / "skills").exists()


def test_unknown_harness_is_an_error(fake_home):
    with pytest.raises(SystemExit):
        install.install("no-such-agent", False, "user", False)


# ------------------------------------------------------------------------------------------------ the repository is public
def _tracked_files():
    out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, text=True)
    if out.returncode != 0:
        pytest.skip("not a git checkout")
    return [f for f in out.stdout.split("\0") if f]


FORBIDDEN = [re.compile(p) for p in (r"/ho" + r"me/", r"/Us" + r"ers/", r"/ro" + r"ot/", r"viet" + r"quant", r"vq" + r"-op", r"C:\\Us" + r"ers")]
TEXT_SUFFIXES = (".py", ".md", ".ts", ".tsx", ".json", ".yml", ".yaml", ".toml", ".tex", ".bib", ".txt", ".mjs", ".css", ".sh", ".cfg", ".example", "Makefile", "Dockerfile",
                 ".gitignore", ".dockerignore")


def test_no_private_paths_or_foreign_internal_names_in_tracked_text_files():
    hits = []
    for rel in _tracked_files():
        if rel == "uv.lock" or not rel.endswith(TEXT_SUFFIXES) or not os.path.isfile(os.path.join(ROOT, rel)):
            continue
        text = open(os.path.join(ROOT, rel), encoding="utf-8", errors="ignore").read()
        for pat in FORBIDDEN:
            m = pat.search(text)
            if m:
                hits.append(f"{rel}: {m.group(0)}")
    assert not hits, hits


def test_the_historical_studies_and_templates_are_intact():
    studies = sorted(d for d in os.listdir(os.path.join(ROOT, "researches")) if d.startswith("res_0"))
    assert len(studies) == 22 and studies[0].startswith("res_001") and studies[-1].startswith("res_022")
    for d in studies:
        for f in ("results/hypothesis_record.json", "results/empirical_results.json", "main.pdf", "code/run_pipeline.py"):
            assert os.path.isfile(os.path.join(ROOT, "researches", d, f)), (d, f)
    assert os.path.isfile(os.path.join(ROOT, "templates", "main.tex"))
