"""NumPy and CuPy behind one namespace.

``import cunumpy as xp`` gives the functions of the active backend's
``array-api-compat`` module (``xp.zeros``, ``xp.linalg``, ...), replaced when
the backend changes, plus backend selection, array inspection and conversion,
host execution helpers (:func:`host_call`), and :data:`scipy`. Everything else
is in a submodule (:mod:`cunumpy.kernels`, :mod:`cunumpy.cuda`, ...). See
:doc:`/api` for the module layout and :doc:`/guides/backends`.

``xp.numpy_backend`` and ``xp.cupy_backend`` are booleans telling whether the
active backend is NumPy or CuPy (prefer :func:`get_backend` for the name).
"""

# cunumpy/__init__.py
# first: an OpenMP runtime reads how long its threads spin once, when it loads,
# and a BLAS its threads (one, `_blas_env`)
from cunumpy import _blas_env, _openmp_env  # noqa: F401

# isort: split
import re as _re
from importlib import import_module as _import_module

import numpy as _numpy
import scope_profiler as _sp

from cunumpy import xp
from cunumpy._host import evaluate_on_host, host_call, setup_on_host
from cunumpy._numpy_compat import LATE_SUBMODULES as _LATE_SUBMODULES
from cunumpy._profile_tags import _PROFILE_TAGS
from cunumpy._scipy_backend import scipy
from cunumpy._staging import to_host_async
from cunumpy.xp import (
    MIN_CUPY_VERSION,
    as_device_array,
    assert_same_backend,
    backend_info,
    cupy_available,
    cupy_version_supported,
    default_float_dtype,
    get_array_backend,
    get_array_module,
    get_backend,
    is_cpu,
    is_gpu,
    same_backend,
    set_backend,
    synchronize,
    to_cunumpy,
    to_cupy,
    to_numpy,
    use_backend,
)

# cunumpy's scope-profiler regions are off unless the application enables the
# "cunumpy" tag
_sp.register_opt_in_tag(*_PROFILE_TAGS)

#: The submodules that are imported when they are first used, as ``xp.kernels``.
_SUBMODULES = (
    "algorithms",
    "arguments",
    "cuda",
    "integrate",
    "interop",
    "kernels",
    "memory",
    "mpi",
    "optimize",
    "petsc",
    "profiling",
    "rng",
    "threads",
)


def _installed_version() -> str:
    """Return the version of cunumpy; ``"0.0.0+unknown"`` without package metadata."""
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("cunumpy")
    except PackageNotFoundError:
        return "0.0.0+unknown"


def _version_key(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in _re.findall(r"\d+", text.split("+")[0])[:3])


def require_version(minimum: str) -> None:
    """Raise ``ImportError`` if the installed cunumpy is older than `minimum`.

    A clearer error than a later ``AttributeError`` for code that needs a
    feature of a given release. Only the numeric part is compared (``0.4.0``
    and ``0.4.0.dev1`` are equal); nothing is checked when the installed
    version is unknown (cunumpy not installed as a package, ``xp.__version__``
    is then ``"0.0.0+unknown"``).

    Parameters
    ----------
    minimum : str
        The oldest acceptable version, e.g. ``"0.4.0"``.

    Raises
    ------
    ImportError
        If the installed version is older than `minimum`.

    Examples
    --------
    >>> xp.require_version("0.4.0")
    """
    installed = globals().get("__version__") or _installed_version()
    if installed.startswith("0.0.0+unknown"):
        return
    if _version_key(installed) < _version_key(minimum):
        raise ImportError(
            f"cunumpy {minimum} or newer is required, but {installed} is "
            "installed: pip install --upgrade cunumpy",
        )


__all__ = [
    "MIN_CUPY_VERSION",
    "__version__",
    "algorithms",
    "arguments",
    "as_device_array",
    "assert_same_backend",
    "backend_info",
    "cuda",
    "cupy_available",
    "cupy_backend",
    "cupy_version_supported",
    "default_float_dtype",
    "evaluate_on_host",
    "get_array_backend",
    "get_array_module",
    "get_backend",
    "host_call",
    "integrate",
    "interop",
    "is_cpu",
    "is_gpu",
    "kernels",
    "memory",
    "mpi",
    "numpy_backend",
    "optimize",
    "petsc",
    "profiling",
    "require_version",
    "rng",
    "same_backend",
    "scipy",
    "set_backend",
    "setup_on_host",
    "synchronize",
    "threads",
    "to_cunumpy",
    "to_cupy",
    "to_host_async",
    "to_numpy",
    "use_backend",
    "xp",
]
_backend_names: dict[int, dict[str, object]] = {}  # id(module) -> names to copy
_switches: dict[tuple[int, int], tuple[tuple[str, ...], dict[str, object]]] = {}
_synced_module: list[int] = [0]  # id of the module whose names are in the namespace


def __getattr__(name: str):
    """Resolve the names that are not in the namespace: loaded late, or of the backend."""
    if name == "numpy_backend":
        return xp.numpy_backend
    if name == "cupy_backend":
        return xp.cupy_backend
    if name in _SUBMODULES:
        return _import_module(f"cunumpy.{name}")
    if name == "__version__":
        value = globals()["__version__"] = _installed_version()
        return value
    module = xp.xp
    value = getattr(module, name)
    if name in _LATE_SUBMODULES and _synced_module[0] == id(module):
        # NumPy has loaded it now: from here on a normal lookup finds it
        _backend_names[id(module)][name] = globals()[name] = value
        _switches.clear()
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__, *_LATE_SUBMODULES})


# `xp.zeros` must be as fast as `numpy.zeros`. A module-level __getattr__ runs
# only after the normal lookup failed, which costs about 3 us per access, so the
# public names of the active backend module are copied into this namespace, and
# replaced whenever the backend changes. cunumpy's own names are never overwritten.
_OWN_NAMES = frozenset({*globals(), *__all__})
# The creation functions of array-api-compat's NumPy module only add `device=`, at about
# 200 ns per call. NumPy 2 takes `device=` itself ("cpu" or None, else ValueError), so
# the namespace gets NumPy's own functions there.
_CREATION_NAMES = (
    "arange",
    "empty",
    "empty_like",
    "eye",
    "full",
    "full_like",
    "linspace",
    "ones",
    "ones_like",
    "zeros",
    "zeros_like",
)


def _names_of(module) -> dict[str, object]:
    names = _backend_names.get(id(module))
    if names is None:
        names = {
            name: getattr(module, name)
            for name in getattr(module, "__all__", ())
            if not name.startswith("_")
            and name not in _OWN_NAMES
            and name in vars(module)  # not hasattr: it would load the late submodules
        }
        if module.__name__ == "array_api_compat.numpy" and _version_key(
            _numpy.__version__
        ) >= (2,):
            names.update({name: getattr(_numpy, name) for name in _CREATION_NAMES})
        _backend_names[id(module)] = names
    return names


def _sync_backend_namespace(module) -> None:
    new = _names_of(module)
    namespace = globals()
    old_id = _synced_module[0]
    if old_id not in _backend_names:
        namespace.update(new)
    else:
        # per pair of modules: the names to drop and the names whose value
        # changes (NumPy and CuPy share dtypes, constants, ...)
        key = (old_id, id(module))
        switch = _switches.get(key)
        if switch is None:
            old = _backend_names[old_id]
            switch = _switches[key] = (
                tuple(old.keys() - new.keys()),
                {k: v for k, v in new.items() if old.get(k, new) is not v},
            )
        stale, changed = switch
        for name in stale:
            namespace.pop(name, None)
        namespace.update(changed)
    _synced_module[0] = id(module)


xp.array_backend.add_listener(_sync_backend_namespace)

if _blas_env.LOADED_BEFORE:
    # NumPy or SciPy came first: their BLAS read the environment before cunumpy set it
    from cunumpy import threads

    threads._limit_loaded_blas_at_import()
