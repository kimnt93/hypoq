"""Compatibility wrapper: the JSON API lives in `hypo_harness.api` and is served by `hph api <endpoint>` / `hph web`.

    python api.py [--port P]    ==    hph web --port P
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.abspath(os.path.dirname(__file__)), "src"))

from hypo_harness.api import call, resolve_inside as _resolve_inside  # noqa: E402,F401
from hypo_harness.config import repo_root  # noqa: E402

BASE_DIR = str(repo_root())


def resolve_inside(rel_path: str, subdir: str, suffix: str):
    """Absolute path of `rel_path` when it is an existing file with `suffix` inside <repo>/<subdir>, else None."""
    return _resolve_inside(rel_path, subdir, suffix, BASE_DIR)


def run_server(port: int = 9877, db_path=None):
    if db_path:
        os.environ["DATABASE_DSN"] = db_path if "://" in db_path else f"sqlite:///{db_path}"
    from hypo_harness.cli import main

    return main(["web", "--port", str(port)])


if __name__ == "__main__":
    port = int(sys.argv[sys.argv.index("--port") + 1]) if "--port" in sys.argv else 9877
    sys.exit(run_server(port))
