"""
Tests for medpipe.utils.threads.
"""

from contextlib import nullcontext

import numpy as np
import pytest
from threadpoolctl import threadpool_info

from medpipe.utils.threads import limit_threads


def _pool_sizes() -> list[int]:
    """Return the thread count of every native thread pool loaded."""
    return [pool["num_threads"] for pool in threadpool_info()]


class TestLimitThreads:
    """Unit tests for limit_threads."""

    def test_none_returns_noop_context(self) -> None:
        """Test that None leaves the thread pools untouched."""
        before = _pool_sizes()

        ctx = limit_threads(None)
        assert isinstance(ctx, nullcontext)
        with ctx:
            assert _pool_sizes() == before

    @pytest.mark.parametrize("n_threads", [1, 2])
    def test_caps_thread_pools(self, n_threads: int) -> None:
        """Test that every loaded pool is capped inside the context and
        restored after it."""
        np.ones((2, 2)) @ np.ones((2, 2))  # make sure BLAS is loaded
        before = _pool_sizes()
        assert before, "No native thread pool loaded to test against."

        with limit_threads(n_threads):
            assert all(size <= n_threads for size in _pool_sizes())

        assert _pool_sizes() == before
