"""Compatibility shim: `hypoq` was renamed to `hypo_harness` (CLI `hph`). Existing studies keep importing `hypoq.db`, `hypoq.pipeline`, ...

Each submodule below is the same module object as its `hypo_harness` twin, so `hypoq.db is hypo_harness.db` and monkeypatching one patches both.
New code imports `hypo_harness` directly.
"""

import os
import sys

try:
    import hypo_harness  # noqa: F401
except ImportError:  # a plain checkout without `uv sync` / `pip install -e .`
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
    import hypo_harness  # noqa: F401

__version__ = hypo_harness.__version__
