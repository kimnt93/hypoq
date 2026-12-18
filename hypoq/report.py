"""Compatibility alias of `hypo_harness.report`."""

import sys

from hypo_harness import report as _impl

sys.modules[__name__] = _impl
