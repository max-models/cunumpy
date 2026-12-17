"""BLAS on one thread from the import of cunumpy on, unless the user sets its threads.

NumPy and SciPy load a threaded BLAS (OpenBLAS in the wheels, MKL or BLIS elsewhere)
with one thread per core, next to the OpenMP pool of the compiled kernels. Its threads
spin after each call and the kernels' threads spin after each kernel (`_openmp_env`), so
whichever runs second finds the cores taken: a kernel of about 10 us took 5 ms after a
``vdot``, and a Krylov solve around a compiled multigrid cycle ran 10 to 66 times slower
than with one BLAS thread. Under MPI the BLAS threads of the ranks also oversubscribe
the cores. Applications fixed this one at a time (picnic's and struphy's ``Simulation``,
patchwork's solvers); tests, benchmarks and scripts that skipped them kept the clash.

So the import of cunumpy, before it loads NumPy:

* sets ``OPENBLAS_NUM_THREADS``, ``MKL_NUM_THREADS`` and ``BLIS_NUM_THREADS`` to 1 for
  each library whose variables the user has not set (:data:`BLAS_THREAD_ENV_VARS`): a
  BLAS loaded afterwards (NumPy's, SciPy's own copy) starts with one thread;
* names the variables it set in :data:`MARKER`, so that neither this process nor a
  child process takes them for the user's (a value other than 1 is the user's);
* limits with threadpoolctl a BLAS that was loaded before (NumPy imported first), in
  ``cunumpy/__init__.py`` once :mod:`cunumpy.threads` is there.

A library whose variable the user sets keeps that count (``OPENBLAS_NUM_THREADS=8``
before Python starts). While running, :func:`cunumpy.threads.blas_threads` and
:func:`~cunumpy.threads.limit_blas_threads` set any count. Child processes inherit
the variables, and with them one BLAS thread.
"""

import os
import sys

#: The environment variables that set the threads of each BLAS (threadpoolctl's
#: ``internal_api``). A library whose variable is set keeps its thread count.
BLAS_THREAD_ENV_VARS: dict[str, tuple[str, ...]] = {
    "openblas": ("OPENBLAS_NUM_THREADS", "GOTO_NUM_THREADS"),
    "mkl": ("MKL_NUM_THREADS",),
    "blis": ("BLIS_NUM_THREADS",),
}

#: The environment variable that lists, comma separated, the BLAS variables cunumpy set.
MARKER = "CUNUMPY_SET_BLAS_THREADS"

#: Whether a BLAS may have been loaded before cunumpy (NumPy or SciPy imported first).
LOADED_BEFORE = "numpy" in sys.modules or "scipy" in sys.modules


def set_by_cunumpy() -> frozenset[str]:
    """Return the BLAS thread variables that cunumpy set, not the user."""
    return frozenset(name for name in os.environ.get(MARKER, "").split(",") if name)


def user_sets(internal_api: str) -> bool:
    """Whether the user sets the threads of this BLAS by its environment variables.

    A variable is cunumpy's while :data:`MARKER` names it and it still holds the
    ``1`` cunumpy gave it; a different value is the user's.

    Parameters
    ----------
    internal_api : str
        The library, as threadpoolctl names it (``"openblas"``, ``"mkl"``, ``"blis"``).

    Returns
    -------
    bool
        Whether one of its variables is set by the user.
    """
    ours = set_by_cunumpy()
    for name in BLAS_THREAD_ENV_VARS.get(internal_api, ()):
        value = os.environ.get(name)
        if value and not (name in ours and value == "1"):
            return True
    return False


def set_default_blas_threads() -> tuple[str, ...]:
    """Set the first variable of each BLAS the user leaves alone to 1; return those set."""
    ours = set(set_by_cunumpy())
    changed = []
    for internal_api, names in BLAS_THREAD_ENV_VARS.items():
        if user_sets(internal_api):
            continue
        os.environ[names[0]] = "1"
        ours.add(names[0])
        changed.append(names[0])
    if ours:
        os.environ[MARKER] = ",".join(sorted(ours))
    return tuple(changed)


set_default_blas_threads()
