import os

from api import BASE_DIR, resolve_inside
from hypo_harness import api as hapi


def test_resolve_inside_accepts_real_files():
    pdfs = [os.path.relpath(os.path.join(r, f), BASE_DIR) for r, _, fs in os.walk(os.path.join(BASE_DIR, "researches")) for f in fs if f.endswith(".pdf")]
    assert pdfs
    assert resolve_inside(pdfs[0], "researches", ".pdf") is not None


def test_resolve_inside_blocks_traversal_and_wrong_types():
    assert resolve_inside("../../etc/passwd", "researches", ".pdf") is None
    assert resolve_inside("../.bashrc", "researches", ".pdf") is None
    assert resolve_inside("README.md", "researches", ".pdf") is None
    assert resolve_inside("researches/../README.md", "researches", ".md") is None
    assert resolve_inside("/etc/passwd", "researches", ".pdf") is None


def test_report_file_endpoint_only_serves_pdfs_under_researches():
    rel = hapi.reports_inventory()[0]["pdf_path"]
    ok = hapi.call("report_file", {"path": rel})
    assert ok["ok"] and ok["data"]["path"].endswith("main.pdf") and ok["data"]["size"] > 0
    for bad in ("../README.md", "researches/../README.md", "/etc/passwd", "researches/res_001_x/../../pyproject.toml"):
        res = hapi.call("report_file", {"path": bad})
        assert not res["ok"], bad


def test_symlink_escape_is_blocked(tmp_path):
    root = tmp_path / "repo"
    (root / "researches").mkdir(parents=True)
    secret = tmp_path / "secret.pdf"
    secret.write_text("x")
    (root / "researches" / "link.pdf").symlink_to(secret)
    assert hapi.resolve_inside("researches/link.pdf", "researches", ".pdf", str(root)) is None
