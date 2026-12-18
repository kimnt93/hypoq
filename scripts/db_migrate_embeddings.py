#!/usr/bin/env python3
"""Compatibility wrapper: `hph db-migrate [--force]`. Run the `hph` command directly."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from hypo_harness.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(["db-migrate"] + sys.argv[1:]))
