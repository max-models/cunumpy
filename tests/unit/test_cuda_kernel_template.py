"""Tests for `CudaKernelTemplate`: CUDA function templates instantiated per argument dtype."""

import importlib
import sys

import numpy as np
import pytest

from cunumpy.arguments import CudaStruct
from cunumpy.cuda import cuda_kernel_from_file, parse_cuda_signature
from cunumpy.kernel_testing import emulated_launches, emulation_compiler
from cunumpy.kernels import BoundLaunch, CudaKernel, CudaKernelTemplate, Kernel

needs_compiler = pytest.mark.skipif(
    emulation_compiler() is None,
    reason="no C++ compiler for the emulation",
)

PUSH = r"""
#include <cunumpy/array_view.cuh>

// the markers are stored in Real, the update is computed in Compute
template <typename Real, typename Compute = double>
__global__ void push(Array2D<Real> x, const Real* __restrict__ v, Compute dt, int n) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < n) {
        x(i, 0) = static_cast<Real>(
            static_cast<Compute>(x(i, 0)) + dt * static_cast<Compute>(v[i]));
    }
}
"""

POWER = r"""
template <typename T, int K>
__global__ void power(T* x, int n) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < n) { T v = x[i]; for (int k = 1; k < K; ++k) x[i] *= v; }
}
"""


def markers(dtype):
    return np.arange(8.0, dtype=dtype).reshape(4, 2), np.full(4, 0.5, dtype=dtype)


# ---------------------------------------------------------------------------
# parsing
# ---------------------------------------------------------------------------


def test_signature_with_a_defaulted_template_parameter():
    params = parse_cuda_signature(PUSH, "push", template_args=["float"])
    assert [(p.name, p.ctype) for p in params] == [
        ("x", "Array2D<float>"),
        ("v", "float"),
        ("dt", "double"),
        ("n", "int"),
    ]
    params = parse_cuda_signature(PUSH, "push", template_args=["float", "float"])
    assert params[2].ctype == "float"


def test_default_naming_an_earlier_parameter():
    source = PUSH.replace("typename Compute = double", "typename Compute = Real")
    params = parse_cuda_signature(source, "push", template_args=[np.float32])
    assert params[2].ctype == "float"


def test_signature_needs_the_parameters_without_default():
    with pytest.raises(ValueError, match=r"2 parameters \(1 without a default\)"):
        parse_cuda_signature(PUSH, "push")
    with pytest.raises(ValueError, match="2 parameters"):
        parse_cuda_signature(PUSH, "push", template_args=["float"] * 3)


# ---------------------------------------------------------------------------
# deduction and instantiation
# ---------------------------------------------------------------------------


def test_deduced_parameters():
    push = CudaKernelTemplate(PUSH, "push")
    assert push.name == "push"
    assert push.source == PUSH
    assert push.template_parameters == ("Real", "Compute")
    assert push.parameter_names == ("x", "v", "dt", "n")
    assert push.deduced == {"Real": "x"}
    assert push.instances == {}
    assert not push.is_compiled
    assert "push" in repr(push)


@pytest.mark.parametrize(
    "declaration",
    [
        "T* x",
        "const T* x",
        "T const* x",
        "const T* __restrict__ x",
        "CArray1D<const T> x",
    ],
)
def test_deduced_from_pointers_and_views(declaration):
    source = (
        "#include <cunumpy/array_view.cuh>\n"
        f"template <typename T> __global__ void f(int n, {declaration}) {{}}"
    )
    assert CudaKernelTemplate(source, "f").deduced == {"T": "x"}


def test_instantiation_per_dtype():
    push = CudaKernelTemplate(PUSH, "push", block_size=64)
    x32, v32 = markers(np.float32)
    x64, v64 = markers(np.float64)
    single = push.kernel_for(x32, v32, 0.1, 4)
    double = push.kernel_for(x64, v64, 0.1, 4)
    assert single.expression == "push<float, double>"
    assert double.expression == "push<double, double>"
    assert single.block_size == 64
    assert push.kernel_for(x32, v32, 0.1, 4) is single  # cached
    assert push.instantiate(Real=np.float32) is single
    assert push.instantiate(Real="double") is double
    assert set(push.instances) == {(np.dtype(np.float32),), (np.dtype(np.float64),)}
    # each instantiation checks its arguments as a CudaKernel does
    with pytest.raises(TypeError, match="float32|float"):
        single.prepare_args(x32, v64, 0.1, 4)


def test_fixed_template_arguments():
    push = CudaKernelTemplate(PUSH, "push", template_args={"Compute": np.float32})
    x32, v32 = markers(np.float32)
    assert push.kernel_for(x32, v32, 0.1, 4).expression == "push<float, float>"
    fixed = CudaKernelTemplate(PUSH, "push", template_args={"Real": "float"})
    assert fixed.deduced == {}
    assert fixed.instantiate().expression == "push<float, double>"


def test_struct_arguments_are_flattened():
    particles = CudaStruct("Particles", [("dt", "double"), ("n", "int")])
    source = (
        particles.declaration
        + "template <typename T> __global__ void f(Particles p, T* out) {}"
    )
    kernel = CudaKernelTemplate(source, "f", structs=[particles])
    value = particles(dt=0.1, n=3)
    out = np.zeros(3, dtype=np.float32)
    assert kernel.kernel_for(value, out).expression == "f<float>"


def test_launch_settings_reach_the_instantiations():
    push = CudaKernelTemplate(PUSH, "push", n_threads_from="first_array", debug=True)
    x32, v32 = markers(np.float32)
    single = push.kernel_for(x32, v32, 0.1, 4)
    assert single.debug is True
    assert single.launch_shape(args=(x32, v32, 0.1, 4)) == ((1,), (128,))
    push.n_threads_from = None
    push.check_finite = True
    assert single.n_threads_from is None and push.n_threads_from is None
    assert single.check_finite and push.check_finite
    later = push.kernel_for(*markers(np.float64), 0.1, 4)
    assert later.n_threads_from is None and later.check_finite


def test_bind_binds_the_instantiation():
    push = CudaKernelTemplate(PUSH, "push")
    x32, v32 = markers(np.float32)
    launch = push.bind(x32, v32, 0.1, 4, n_threads=4)
    assert isinstance(launch, BoundLaunch)
    assert launch.kernel is push.instantiate(Real=np.float32)


def test_errors():
    with pytest.raises(ValueError, match="not a function template"):
        CudaKernelTemplate('extern "C" __global__ void f(double* x) {}', "f")
    with pytest.raises(ValueError, match="no template parameter Scalar"):
        CudaKernelTemplate(PUSH, "push", template_args={"Scalar": "float"})
    with pytest.raises(ValueError, match="cannot deduce the template parameter K"):
        CudaKernelTemplate(POWER, "power")
    with pytest.raises(ValueError, match="cannot deduce the template parameter T"):
        CudaKernelTemplate(
            "template <typename T> __global__ void f(T a, int n) {}", "f"
        )
    with pytest.raises(ValueError, match="cannot parse the template parameter"):
        CudaKernelTemplate("template <typename... T> __global__ void f(int n) {}", "f")
    push = CudaKernelTemplate(PUSH, "push")
    x32, v32 = markers(np.float32)
    with pytest.raises(TypeError, match="takes 4 arguments"):
        push.kernel_for(x32, v32, 0.1)
    with pytest.raises(TypeError, match=r"argument 0 \(x\) must be an array"):
        push.kernel_for([1.0], v32, 0.1, 4)
    with pytest.raises(TypeError, match="exactly the deduced type parameters"):
        push.instantiate(Real=np.float32, Compute=np.float32)


# ---------------------------------------------------------------------------
# launches, emulated on the CPU
# ---------------------------------------------------------------------------


@needs_compiler
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_launch_per_dtype(dtype):
    push = CudaKernelTemplate(PUSH, "push")
    x, v = markers(dtype)
    expected = x[:, 0] + 0.25 * v
    with emulated_launches():
        push(x, v, 0.25, 4, n_threads=4)
    assert x.dtype == dtype
    np.testing.assert_array_equal(x[:, 0], expected)
    assert list(push.instances) == [(np.dtype(dtype),)]


@needs_compiler
def test_launch_with_a_fixed_value_parameter():
    power = CudaKernelTemplate(POWER, "power", template_args={"K": 3})
    x = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    with emulated_launches():
        power(x, 3, n_threads=3)
    assert x.tolist() == [1.0, 8.0, 27.0]


@needs_compiler
def test_compile_without_instantiations_builds_float64():
    push = CudaKernelTemplate(PUSH, "push")
    with emulated_launches():
        push.compile()
    assert list(push.instances) == [(np.dtype(np.float64),)]


# ---------------------------------------------------------------------------
# files and kernel folders
# ---------------------------------------------------------------------------


def test_cuda_kernel_from_file(tmp_path):
    path = tmp_path / "push_cuda.cu"
    path.write_text(PUSH)
    template = cuda_kernel_from_file(path)
    assert isinstance(template, CudaKernelTemplate)
    assert template.name == "push"
    fixed = cuda_kernel_from_file(path, template_args={"Compute": "float"})
    assert isinstance(fixed, CudaKernelTemplate)
    one = cuda_kernel_from_file(path, template_args=("float",))
    assert isinstance(one, CudaKernel) and one.expression == "push<float>"
    plain = tmp_path / "axpy.cu"
    plain.write_text('extern "C" __global__ void axpy(double a, double* x) {}')
    assert isinstance(cuda_kernel_from_file(plain), CudaKernel)


def test_kernel_checks_the_parameter_names():
    def push(x, v, dt, n):
        pass

    Kernel(push, CudaKernelTemplate(PUSH, "push")).check_signature()

    def other(x, w, dt, n):
        pass

    with pytest.raises(ValueError, match=r"the CUDA kernel \(x, v, dt, n\)"):
        Kernel(other, CudaKernelTemplate(PUSH, "push")).check_signature()


@pytest.fixture
def template_folder(tmp_path, monkeypatch):
    root = tmp_path / "demo_template_pkg"
    (root / "push").mkdir(parents=True)
    (root / "__init__.py").write_text("")
    (root / "push" / "push_kernels.py").write_text(
        "def push(x, v, dt, n):\n    x[:n, 0] += dt * v[:n]\n",
    )
    (root / "push" / "push_cuda.cu").write_text(PUSH)
    (root / "push" / "__init__.py").write_text(
        "import cunumpy as xp\n\n"
        "kernel = xp.kernels.Kernel.from_folder(__name__, dispatch='arrays')\n",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    yield importlib.import_module("demo_template_pkg.push")
    for module in [m for m in sys.modules if m.startswith("demo_template_pkg")]:
        del sys.modules[module]


def test_from_folder_makes_a_template(template_folder):
    kernel = template_folder.kernel
    assert isinstance(kernel.cuda_kernel, CudaKernelTemplate)
    kernel.check_signature()
    x, v = markers(np.float32)
    kernel(x, v, 0.5, 4)  # NumPy arrays: the host kernel
    np.testing.assert_array_equal(x[:, 0], np.arange(0.0, 8.0, 2.0) + 0.25)
