"""Tests for the submodule layout of cunumpy and the backend names of the top level."""

import importlib
import os
import subprocess
import sys
import timeit
import warnings

import numpy as np
import pytest

import cunumpy as xp

SUBMODULES = (
    "algorithms",
    "arguments",
    "cuda",
    "kernels",
    "memory",
    "mpi",
    "petsc",
    "profiling",
    "rng",
)


@pytest.mark.parametrize("name", SUBMODULES)
def test_submodule_names_do_not_shadow_numpy(name):
    # `import cunumpy as xp` stands in for numpy: a submodule must not hide a numpy name
    assert not hasattr(np, name)
    assert getattr(xp, name) is importlib.import_module(f"cunumpy.{name}")


@pytest.mark.parametrize("name", SUBMODULES)
def test_submodule_exports_resolve(name):
    module = getattr(xp, name)
    for attr in getattr(module, "__all__", ()):
        assert hasattr(module, attr), f"cunumpy.{name}.{attr}"


def test_top_level_is_backend_and_numpy_only():
    for name in xp.__all__:
        assert hasattr(xp, name)


def test_kernel_classes_are_in_kernels_and_arguments():
    from cunumpy import _cuda_kernel, _cuda_structs

    assert xp.kernels.CudaKernel is _cuda_kernel.CudaKernel
    assert xp.kernels.PyccelKernel is not None
    assert xp.arguments.CudaStructArguments is _cuda_structs.CudaStructArguments
    for name in ("CudaKernel", "CudaStruct"):
        assert not hasattr(xp.cuda, name)
        assert name not in vars(xp)


def test_numpy_names_do_not_warn():
    with warnings.catch_warnings(), xp.use_backend("numpy"):
        warnings.simplefilter("error")
        assert xp.zeros(2).shape == (2,)
        assert xp.random is not None
        assert xp.testing.assert_allclose is not None


def test_unknown_name_raises():
    with pytest.raises(AttributeError):
        _ = xp.no_such_function_in_cunumpy
    with pytest.raises(AttributeError):
        _ = xp.cuda.no_such_name


def test_kernel_testing_keeps_numpy_testing():
    import cunumpy.kernel_testing  # noqa: F401

    with xp.use_backend("numpy"):
        assert xp.testing is np.testing


def test_backend_names_are_plain_attributes():
    # copied into the namespace: no module __getattr__ call per access
    assert vars(xp)["asarray"] is xp.xp.xp.asarray
    assert "zeros" in dir(xp)
    with xp.use_backend("numpy"):
        assert vars(xp)["testing"] is np.testing


CREATION_CALLS = {
    "arange": (4,),
    "empty": (4,),
    "empty_like": (np.ones(4),),
    "eye": (4,),
    "full": (4, 2.0),
    "full_like": (np.ones(4), 2.0),
    "linspace": (0.0, 1.0, 4),
    "ones": (4,),
    "ones_like": (np.ones(4),),
    "zeros": (4,),
    "zeros_like": (np.ones(4),),
}
numpy_2 = pytest.mark.skipif(
    int(np.__version__.split(".")[0]) < 2, reason="NumPy 1 has no device="
)


@pytest.mark.parametrize("name", CREATION_CALLS)
def test_creation_functions_take_a_device(name):
    args = CREATION_CALLS[name]
    with xp.use_backend("numpy"):
        create = getattr(xp, name)
        for device in ("cpu", None):
            result = create(*args, dtype=np.float32, device=device)
            assert (type(result), result.dtype) == (np.ndarray, np.float32)
            if not name.startswith("empty"):
                expected = getattr(np, name)(*args, dtype=np.float32)
                np.testing.assert_array_equal(result, expected)
        with pytest.raises(ValueError, match="(?i)device"):
            create(*args, device="cuda")


@numpy_2
@pytest.mark.parametrize("name", CREATION_CALLS)
def test_creation_functions_are_numpys_own(name):
    with xp.use_backend("numpy"):
        assert vars(xp)[name] is getattr(np, name)


@numpy_2
@pytest.mark.parametrize("name", ["arange", "empty", "full", "ones", "zeros"])
def test_creation_functions_cost_as_numpys(name):
    # the best of many short repeats, taken in turn, so a busy machine hits both alike
    args = CREATION_CALLS[name]

    def cost(create):
        return timeit.timeit(lambda: create(*args), number=500)

    with xp.use_backend("numpy"):
        times = [(cost(getattr(np, name)), cost(getattr(xp, name))) for _ in range(50)]
    numpys, ours = map(min, zip(*times, strict=True))
    assert ours < 2 * numpys


def test_backend_names_never_hide_cunumpy_names():
    assert xp.cuda is importlib.import_module("cunumpy.cuda")
    assert xp.scipy is importlib.import_module("cunumpy._scipy_backend").scipy


def test_switching_the_backend_replaces_the_names():
    # the fake CuPy of cunumpy._fake_cupy stands in for a GPU, in a fresh process
    code = (
        "import cunumpy as xp\n"
        "numpy_zeros = xp.zeros\n"
        "with xp.use_backend('cupy'):\n"
        "    assert xp.get_backend() == 'cupy'\n"
        "    assert xp.zeros is xp.xp.xp.zeros is not numpy_zeros\n"
        "    assert type(xp.zeros(2)).__module__.startswith('cupy')\n"
        "assert xp.zeros is numpy_zeros\n"
        "xp.set_backend('cupy')\n"
        "assert type(xp.arange(3)).__module__.startswith('cupy')\n"
        "xp.set_backend('numpy')\n"
        "assert type(xp.arange(3)).__module__ == 'numpy'\n"
    )
    env = {**os.environ, "CUNUMPY_FAKE_CUPY": "1", "CUNUMPY_BACKEND": "numpy"}
    subprocess.run([sys.executable, "-c", code], check=True, env=env)


def test_listener_runs_only_when_the_module_changes():
    calls = []
    xp.xp.array_backend.add_listener(calls.append)
    try:
        assert calls == [xp.xp.xp]  # called once when added
        active = xp.get_backend()
        with xp.use_backend(active):
            pass
        xp.set_backend(active)
        assert len(calls) == 1
    finally:
        xp.xp.array_backend._listeners.remove(calls.append)


def _run_python(code, **env):
    env = {**os.environ, "CUNUMPY_BACKEND": "numpy", **env}
    subprocess.run([sys.executable, "-c", code], check=True, env=env, timeout=120)


@numpy_2
def test_import_leaves_the_late_submodules_unloaded():
    _run_python(
        "import sys\n"
        "import cunumpy as xp\n"
        "from cunumpy._numpy_compat import LATE_SUBMODULES\n"
        "import numpy\n"
        "late = {f'numpy.{name}' for name in LATE_SUBMODULES} | {'unittest'}\n"
        "late |= {f'cunumpy.{name}' for name in xp._SUBMODULES}\n"
        "assert not late & set(sys.modules), late & set(sys.modules)\n"
        "assert not LATE_SUBMODULES & set(vars(numpy))\n"
        "assert not LATE_SUBMODULES & set(vars(xp.xp.xp))\n"
        "assert LATE_SUBMODULES | set(xp._SUBMODULES) <= set(dir(xp))\n"
    )


@pytest.mark.parametrize("first", ["cunumpy", "numpy.random._generator, numpy.testing"])
def test_late_numpy_submodules_are_numpys_own(first):
    _run_python(
        f"import {first}\n"
        "import cunumpy as xp\n"
        "import numpy.random._generator, numpy.ma.core\n"
        "import numpy as np\n"
        "from cunumpy._numpy_compat import LATE_SUBMODULES\n"
        "for name in LATE_SUBMODULES - {'core'}:\n"
        "    if hasattr(np, name):\n"
        "        assert getattr(xp, name) is getattr(np, name), name\n"
        "        assert getattr(xp.xp.xp, name) is getattr(np, name), name\n"
        "        assert vars(xp)[name] is getattr(np, name), name\n"
    )


def test_a_late_name_follows_the_backend():
    _run_python(
        "import cunumpy as xp\n"
        "import numpy as np\n"
        "with xp.use_backend('cupy'):\n"
        "    pass\n"
        "assert xp.random is np.random\n"
        "for _ in range(2):\n"
        "    with xp.use_backend('cupy'):\n"
        "        assert xp.random is xp.xp.xp.random is not np.random\n"
        "    assert xp.random is np.random\n",
        CUNUMPY_FAKE_CUPY="1",
    )


def test_a_missing_name_raises_after_the_late_lookup():
    module = xp.get_array_module(np.zeros(1))
    with pytest.raises(AttributeError, match="no_such_name"):
        _ = module.no_such_name
