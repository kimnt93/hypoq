"""Compatibility alias of `hypo_harness.pipeline`."""

import sys

from hypo_harness import pipeline as _impl

sys.modules[__name__] = _impl
