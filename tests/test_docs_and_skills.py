import ast
import filecmp
import glob
import os
import re
import textwrap

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SKILL_FILES = sorted(glob.glob(os.path.join(ROOT, ".agents", "skills", "*", "SKILL.md")) + glob.glob(os.path.join(ROOT, "skills", "*", "SKILL.md")))
DOCS = ["README.md", "AGENTS.md", "DATA.md", "RESEARCH.md"] + sorted(glob.glob(os.path.join(ROOT, "docs", "*.md"))) + SKILL_FILES


def _read(path):
    return open(os.path.join(ROOT, path) if not os.path.isabs(path) else path, encoding="utf-8").read()


def test_python_snippets_in_skills_are_valid_syntax():
    bad = []
    for path in SKILL_FILES:
        for i, block in enumerate(re.findall(r"```python\n(.*?)```", _read(path), re.S)):
            try:
                ast.parse(textwrap.dedent(block))
            except SyntaxError as exc:
                bad.append(f"{os.path.basename(os.path.dirname(path))} block {i}: {exc}")
    assert not bad, bad


def test_no_documentation_points_at_legacy_data_files():
    """Data comes from data-harness: no doc may reference the removed data/*.parquet files."""
    hits = []
    for path in DOCS:
        hits += [f"{path}: {m.group(0)}" for m in re.finditer(r"\bdata/[A-Za-z_]+/[A-Za-z0-9_*\.]+\.parquet", _read(path))]
    assert not hits, hits
    assert not os.path.exists(os.path.join(ROOT, "data")) or not glob.glob(os.path.join(ROOT, "data", "**", "*.parquet"), recursive=True)


def test_every_skill_has_frontmatter_and_is_listed_in_agents_md():
    agents = _read("AGENTS.md")
    for path in glob.glob(os.path.join(ROOT, ".agents", "skills", "*", "SKILL.md")):
        name = os.path.basename(os.path.dirname(path))
        head = _read(path).split("---")[1]
        assert f"name: {name}" in head and "description:" in head, name
        assert f"`{name}`" in agents, f"{name} missing from AGENTS.md"


def test_hph_skills_are_identical_in_skills_and_agents_dirs():
    for name in ("hph-manager", "hph-search", "hph-loop"):
        top, mirror = os.path.join(ROOT, "skills", name), os.path.join(ROOT, ".agents", "skills", name)
        assert os.path.isdir(top) and os.path.isdir(mirror), name
        cmp = filecmp.dircmp(top, mirror, ignore=["__pycache__"])
        assert not (cmp.left_only or cmp.right_only or cmp.diff_files), f"{name}: {cmp.left_only} {cmp.right_only} {cmp.diff_files}"


def test_hph_search_skill_requires_english_translation():
    text = _read("skills/hph-search/SKILL.md").lower()
    assert "translate" in text and "english" in text and "hph search" in text


def test_no_stale_project_names_or_removed_datasets():
    banned = ["autoresearch.db", "from autoresearch", "vietnam_macro", "vietnam_monetary", "vn_etf_nav_aum", "data/sentiment/", "paper-hub",
              "make download", "make seed", "all-MiniLM", "EMBEDDING_PROVIDER"]
    hits = []
    for path in DOCS:
        if path.endswith("MIGRATION.md"):
            continue
        text = _read(path)
        hits += [f"{path}: {b}" for b in banned if b in text]
    assert not hits, hits
