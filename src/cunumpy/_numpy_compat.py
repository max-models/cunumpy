"""``array_api_compat.numpy``, with NumPy's rarely used submodules loaded on first use.

NumPy loads ``numpy.random``, ``numpy.testing``, ``numpy.f2py`` and others when they are
first accessed. ``array_api_compat.numpy`` copies every public name of NumPy, which
loads all of them, and with them ``unittest`` and more: about a quarter of the time of
``import cunumpy``. Here a stand-in takes their place during that copy, and afterwards
the module looks them up in NumPy when they are used. NumPy itself is left as it was.
"""

import sys
from importlib import import_module
from types import ModuleType
from typing import Any

import numpy

#: The submodules that NumPy 2 loads on first access (NumPy 1 loads most at once).
LATE_SUBMODULES = frozenset(
    {
        "char",
        "core",
        "ctypeslib",
        "f2py",
        "ma",
        "polynomial",
        "random",
        "rec",
        "strings",
        "testing",
    }
)


class _StandIn(ModuleType):
    """Holds the place of a submodule; another thread that meets it gets the real names."""

    def __getattr__(self, name: str) -> Any:
        return getattr(import_module(self.__name__), name)


def _import_compat() -> ModuleType:
    """Import ``array_api_compat.numpy`` without loading :data:`LATE_SUBMODULES`."""
    if "array_api_compat.numpy" in sys.modules:
        return sys.modules["array_api_compat.numpy"]
    stand_ins = {
        name: _StandIn(f"numpy.{name}")
        for name in LATE_SUBMODULES
        if name not in vars(numpy)
    }
    vars(numpy).update(stand_ins)
    try:
        compat = import_module("array_api_compat.numpy")
    finally:
        for name, stand_in in stand_ins.items():
            # a real import in between has put the submodule there itself
            if vars(numpy).get(name) is stand_in:
                delattr(numpy, name)
    for name, stand_in in stand_ins.items():
        if vars(compat).get(name) is stand_in:
            delattr(compat, name)

    def __getattr__(name: str) -> Any:
        if name not in stand_ins:
            raise AttributeError(
                f"module {compat.__name__!r} has no attribute {name!r}"
            )
        value = getattr(numpy, name)
        setattr(compat, name, value)
        return value

    if stand_ins:
        compat.__getattr__ = __getattr__
    return compat


np: Any = _import_compat()
