#!/usr/bin/env python3
"""Re-run every researches/*/code/run_pipeline.py (each registers itself idempotently), then embed the hypotheses.

The 22 historical studies read the legacy `data/` layout that hypo-harness no longer ships (market data now lives in data-harness). To reproduce them,
restore that folder from the git history first (see docs/MIGRATION.md). To load the committed results without re-running anything use `hph db-import`.
"""
import glob
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))


def seed() -> int:
    from hypo_harness import db

    if not os.path.isdir(os.path.join(ROOT, "data")):
        print("data/ is missing: the historical pipelines need the legacy layout (docs/MIGRATION.md). `hph db-import` loads their committed results.")
        return 1
    db.init_db()
    pipelines = sorted(glob.glob(os.path.join(ROOT, "researches", "*", "code", "run_pipeline.py")))
    failed = [p for p in pipelines if print(f">>> Running {os.path.relpath(p, ROOT)}") or subprocess.run([sys.executable, p], cwd=ROOT).returncode != 0]
    print(f"\nRan {len(pipelines) - len(failed)}/{len(pipelines)} pipelines; embedded {db.sync_all_embeddings()} hypotheses")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(seed())
