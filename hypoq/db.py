"""Compatibility alias of `hypo_harness.db`."""

import sys

from hypo_harness import db as _impl

sys.modules[__name__] = _impl
