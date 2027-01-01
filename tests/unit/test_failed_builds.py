"""A C++ version that failed to build, or that was chosen and cannot run a call, is not replaced in silence."""

import warnings

import numpy as np
import pytest

import cunumpy as xp
from cunumpy._c_kernels import MissingCompilerError


def _scale(x: "float[:]", a: float, out: "float[:]") -> None:
    out[:] = a * x


def _kernel(error=None, **options):
    """A kernel with a stand-in C++ version, or one whose load raises `error`."""

    def cpp():
        if error is not None:
            raise error
        return _scale

    loaders = {"cpp": cpp, "numba": lambda: _scale, "python": lambda: _scale}
    return xp.kernels.HostImplementations("scale", loaders, **options)


def _strided():
    return np.arange(6.0)[::2], 2.0, np.zeros(3)


def test_a_failed_build_warns_once_at_the_call_with_its_reason():
    kernel = _kernel(RuntimeError("building failed: no member 'foo'"))
    x, a, out = _strided()
    with pytest.warns(RuntimeWarning, match="'numba' version.*'cpp'.*'foo'") as caught:
        kernel(x, a, out)
    assert caught[0].filename == __file__
    np.testing.assert_array_equal(out, [0.0, 4.0, 8.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        kernel(x, a, out)
    # with the check every call raises, also after the warning
    with xp.kernels.use_layout_check(True):
        for _ in range(2):
            with pytest.raises(RuntimeError, match="'foo'"):
                kernel(x, a, out)


def test_a_machine_without_a_compiler_is_silent():
    kernel = _kernel(MissingCompilerError("no compiler 'c++'"))
    with warnings.catch_warnings(), xp.kernels.use_layout_check(True):
        warnings.simplefilter("error")
        assert kernel.selected() == "numba"


@pytest.mark.parametrize("package", [None, "pkg"])
def test_a_chosen_version_refuses_strided_arrays_without_the_check(package):
    x, a, out = _strided()
    with xp.kernels.use_host_kernel_implementation("cpp", package=package):
        with pytest.raises(xp.kernels.StridedArrayError, match="'cpp' one"):
            _kernel(package="pkg")(x, a, out)
        assert not out.any()
        _kernel(package="pkg", strided=True)(x, a, out)  # on purpose
    assert out.any()


def test_a_missing_compiler_is_told_from_a_failed_build(tmp_path):
    with pytest.raises(MissingCompilerError, match="no compiler"):
        xp.kernels.CCache._compiler_version([str(tmp_path / "no-such-compiler")])
