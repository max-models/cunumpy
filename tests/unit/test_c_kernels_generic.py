"""C and C++ host kernels in float32 and generic over the element type (Pyccel ``TypeVar``).

Builds need a C compiler (``cc``), the C++ ones also ``c++``; those tests are skipped without them.
"""

import shutil
import sys
import typing

import numpy as np
import pytest

import cunumpy as xp
from cunumpy import _c_kernels as c_kernels

COMPILER = shutil.which("cc")
needs_compiler = pytest.mark.skipif(COMPILER is None, reason="no C compiler")
needs_cxx = pytest.mark.skipif(
    COMPILER is None or shutil.which("c++") is None, reason="no C and C++ compilers"
)

T = typing.TypeVar("T", "float32[:]", "float64[:]")  # noqa: F821 -- Pyccel types
M = typing.TypeVar("M", "float32[:,:]", "float64[:,:]")  # noqa: F821 -- Pyccel types

PYCCEL_SOURCE = '''\
from typing import TypeVar

T = TypeVar("T", "float32[:]", "float64[:]")


def scale(x: "T", factor: float, n: int) -> None:
    """x[:n] *= factor, in the element type of x."""
    for i in range(n):
        x[i] *= factor
'''

C_SOURCE = """\
#include <stdint.h>
#define SCALE(type, suffix)                                                        \\
    void scale_##suffix(type *x, const int64_t *x_shape, double factor, int64_t n) { \\
        (void)x_shape;                                                             \\
        for (int64_t i = 0; i < n; ++i) x[i] = (type)(x[i] * factor);              \\
    }
SCALE(float, float32)
SCALE(double, float64)
"""

CPP_SOURCE = """\
#include <cstdint>

// stored in Real, computed in double
template <typename Real>
void scale(Real *x, const int64_t *x_shape, double factor, int64_t n) {
    (void)x_shape;
    for (int64_t i = 0; i < n; ++i) x[i] = static_cast<Real>(x[i] * factor);
}
"""


def _package(tmp_path, monkeypatch, *, c_source=None, cpp_source=None):
    """A package ``gpkg`` with one generic kernel folder ``scale``."""
    root = tmp_path / "src"
    folder = root / "gpkg" / "kernels" / "scale"
    folder.mkdir(parents=True)
    (root / "gpkg" / "__init__.py").write_text("")
    (root / "gpkg" / "kernels" / "__init__.py").write_text("")
    (folder / "__init__.py").write_text(
        "import cunumpy as xp\n"
        "PACKAGE = xp.kernels.KernelPackage('gpkg-test')\n"
        "kernel = PACKAGE.from_folder(__name__)\n"
    )
    (folder / "scale_pyccel.py").write_text(PYCCEL_SOURCE)
    if c_source is not None:
        (folder / "scale_c.c").write_text(c_source)
    if cpp_source is not None:
        (folder / "scale_cpp.cpp").write_text(cpp_source)
    monkeypatch.syspath_prepend(str(root))
    monkeypatch.setenv("GPKG_TEST_KERNEL_CACHE", str(tmp_path / "cache"))
    for name in [m for m in sys.modules if m == "gpkg" or m.startswith("gpkg.")]:
        monkeypatch.delitem(sys.modules, name)
    from gpkg.kernels.scale import kernel

    return kernel, folder


# The signature -----------------------------------------------------------------------#


def test_float32_parameters():
    def kernel(x: "float32[:,:]", a: "float32") -> None:  # noqa: F821 -- Pyccel types
        pass

    parameters = c_kernels.c_parameters(kernel)
    assert [(p.c_type, p.itemsize, p.ndim) for p in parameters] == [
        ("float", 4, 2),
        ("float", 4, 0),
    ]
    source = c_kernels.wrapper_source("kernel", "kernel_c", parameters)
    assert "void kernel(float *x, const int64_t *x_shape, float a);" in source


def test_type_variables_give_one_instance_per_element_type():
    def push(x: "T", v: T, field: "float[:,:]", markers: M, dt: float) -> None:
        pass

    signature = c_kernels.c_signature(push)
    assert signature.generic
    assert signature.type_vars == ("T", "M")
    assert signature.deduced_from == (0, 3)
    assert [i.function for i in signature.instances] == [
        "push_float32_float32",
        "push_float32_float64",
        "push_float64_float32",
        "push_float64_float64",
    ]
    second = signature.instances[1].parameters
    assert [(p.name, p.c_type, p.ndim) for p in second] == [
        ("x", "float", 1),
        ("v", "float", 1),
        ("field", "double", 2),
        ("markers", "double", 2),
        ("dt", "double", 0),
    ]
    cxx = c_kernels.c_signature(push, "push", cxx=True)
    assert cxx.instances[0].function == "cunumpy_push_float32_float32"
    source = c_kernels.wrapper_source("push", "push_cpp", cxx)
    assert source.count("static PyObject *cunumpy_call_") == 4  # one per instance
    instances = c_kernels.instances_source(c_kernels.Path("/k/push.cpp"), "push", cxx)
    assert '#include "/k/push.cpp"' in instances
    assert "    push(x, x_shape, v, v_shape, field, field_shape," in instances


def test_c_parameters_refuses_a_generic_kernel():
    def scale(x: T) -> None:
        pass

    with pytest.raises(NotImplementedError, match="use c_signature"):
        c_kernels.c_parameters(scale)


@pytest.mark.parametrize(
    "constraints",
    [("float32", "float64"), ("float[:]", "float64[:]"), ("complex[:]", "float[:]")],
)
def test_type_variables_need_distinct_array_constraints(constraints):
    var = typing.TypeVar("var", *constraints)

    def scale(x: var) -> None:  # type: ignore[valid-type]
        pass

    with pytest.raises(NotImplementedError):
        c_kernels.c_signature(scale)


# Builds -------------------------------------------------------------------------------#


@needs_compiler
def test_a_float32_c_kernel(tmp_path, monkeypatch):
    source = tmp_path / "half_c.c"
    source.write_text(
        "#include <stdint.h>\n"
        "void half(float *x, const int64_t *x_shape, float a) {\n"
        "    for (int64_t i = 0; i < x_shape[0]; ++i) x[i] *= a;\n}\n"
    )

    def half(x: "float32[:]", a: "float32") -> None:  # noqa: F821 -- Pyccel types
        pass

    monkeypatch.setenv("GPKG_TEST_KERNEL_CACHE", str(tmp_path / "cache"))
    compiled = xp.kernels.CCache("gpkg-test").compile(source, "half", half)
    x = np.arange(4, dtype=np.float32)
    compiled(x, 0.5)
    assert x.tolist() == [0.0, 0.5, 1.0, 1.5]
    with pytest.raises(TypeError, match="element type 'd'"):
        compiled(np.arange(4.0), 0.5)


@needs_compiler
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_a_generic_c_kernel(tmp_path, monkeypatch, dtype):
    kernel, _ = _package(tmp_path, monkeypatch, c_source=C_SOURCE)
    x = np.arange(5, dtype=dtype)
    kernel(x, 0.5, 4)
    assert kernel.selected() == "c"
    assert x.dtype == dtype
    np.testing.assert_array_equal(x, np.array([0, 0.5, 1, 1.5, 4], dtype=dtype))


@needs_compiler
def test_a_generic_kernel_refuses_other_element_types(tmp_path, monkeypatch):
    kernel, _ = _package(tmp_path, monkeypatch, c_source=C_SOURCE)
    compiled = kernel.host_kernel.kernel.get("c")
    with pytest.raises(TypeError, match=r"no instance \(float32, float64\) takes x"):
        compiled(np.arange(4), 0.5, 4)
    with pytest.raises(TypeError, match="C-contiguous"):
        compiled(np.arange(8.0)[::2], 0.5, 4)
    with pytest.raises(TypeError, match="takes 3 arguments"):
        compiled(np.arange(4.0))


@needs_cxx
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_a_generic_cpp_kernel_is_a_function_template(tmp_path, monkeypatch, dtype):
    kernel, _ = _package(tmp_path, monkeypatch, cpp_source=CPP_SOURCE)
    x = np.arange(5, dtype=dtype)
    kernel(x, 0.5, 4)
    assert kernel.selected() == "cpp"
    np.testing.assert_array_equal(x, np.array([0, 0.5, 1, 1.5, 4], dtype=dtype))


@needs_cxx
def test_a_generic_cpp_kernel_with_two_type_variables(tmp_path):
    source = tmp_path / "copy_cpp.cpp"
    source.write_text(
        "#include <cstdint>\n"
        "template <typename A, typename B>\n"
        "void copy(A *x, const int64_t *x_shape, B *y, const int64_t *y_shape) {\n"
        "    (void)y_shape;\n"
        "    for (int64_t i = 0; i < x_shape[0]; ++i) y[i] = static_cast<B>(x[i]);\n}\n"
    )
    S = typing.TypeVar("S", "float32[:]", "float64[:]")  # noqa: F821 -- Pyccel types

    def copy(x: T, y: S) -> None:  # type: ignore[valid-type]
        pass

    cache = xp.kernels.CCache("gpkg-test")
    cache.cache_root = lambda: tmp_path / "cache"  # type: ignore[method-assign]
    compiled = cache.compile(source, "copy", copy)
    x = np.arange(3, dtype=np.float64) + 0.25
    y = np.zeros(3, dtype=np.float32)
    compiled(x, y)
    assert y.tolist() == [0.25, 1.25, 2.25]
    back = np.zeros(3)
    compiled(y, back)
    assert back.tolist() == [0.25, 1.25, 2.25]


@needs_compiler
def test_a_c_kernel_without_its_instances_falls_back_to_pyccel(tmp_path, monkeypatch):
    kernel, _ = _package(
        tmp_path, monkeypatch, c_source=C_SOURCE.replace("float32", "f")
    )
    host = kernel.host_kernel.kernel
    assert not host.available("c")
    assert "scale_float32" in str(host.errors["c"])


@needs_compiler
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_pyccel_builds_the_same_generic_kernel(tmp_path, monkeypatch, dtype):
    pytest.importorskip("pyccel")
    # a serial build: a runner may have no OpenMP runtime (macOS without libomp)
    monkeypatch.setenv("GPKG_TEST_OPENMP", "0")
    kernel, _ = _package(tmp_path, monkeypatch)
    pyccel = kernel.host_kernel.kernel.get("pyccel")
    assert not hasattr(pyccel, "__code__")  # the compiled module, not the Python one
    x = np.arange(5, dtype=dtype)
    pyccel(x, 0.5, 4)
    np.testing.assert_array_equal(x, np.array([0, 0.5, 1, 1.5, 4], dtype=dtype))
