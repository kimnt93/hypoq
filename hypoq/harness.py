"""Compatibility alias of `hypo_harness.harness`."""

import sys

from hypo_harness import harness as _impl

sys.modules[__name__] = _impl
