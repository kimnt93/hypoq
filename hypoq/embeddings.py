"""Compatibility alias of `hypo_harness.embeddings`."""

import sys

from hypo_harness import embeddings as _impl

sys.modules[__name__] = _impl
