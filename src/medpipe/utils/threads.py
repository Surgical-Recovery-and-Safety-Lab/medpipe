"""
medpipe.utils.threads
---------------------

Limits the native thread pools (OpenMP, BLAS) used by models fitted and
evaluated in the main process.
"""

from contextlib import AbstractContextManager, nullcontext
from typing import Any

from threadpoolctl import threadpool_limits


def limit_threads(n_threads: int | None) -> AbstractContextManager[Any]:
    """Return a context manager that caps the native thread pools.

    Estimators such as `HistGradientBoostingClassifier` parallelise with
    OpenMP and use one thread per detected CPU by default. On shared or
    quota-limited machines this makes a single fit much slower than a
    single-threaded one, so medpipe caps these pools for the work it runs
    in the main process.

    Parameters
    ----------
    n_threads : int or None
        Maximum number of threads for the OpenMP and BLAS pools. If None,
        the libraries' defaults are left unchanged.

    Returns
    -------
    contextlib.AbstractContextManager
        A `threadpoolctl.threadpool_limits` context when `n_threads` is
        set, otherwise a no-op context.

    """
    if n_threads is None:
        return nullcontext()
    return threadpool_limits(limits=n_threads)
