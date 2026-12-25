"""Fortran host kernels (``<name>_f.f90``) and the external libraries of a kernel folder.

Builds need a Fortran and a C compiler; without them, or without a BLAS to link with, those
tests are skipped, unless ``CUNUMPY_REQUIRE_FORTRAN=1`` (CI) makes that a failure.
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

import cunumpy as xp
from cunumpy import _c_kernels as c_kernels

FC = xp.kernels.CCache("fpkg").fortran_compiler()
REQUIRED = os.environ.get("CUNUMPY_REQUIRE_FORTRAN") == "1"
HAVE_COMPILERS = bool(shutil.which(FC[0]) and shutil.which("cc"))
HAVE_BLAS = HAVE_COMPILERS and c_kernels._links(
    [*FC, "-shared", "-lblas"], Path(tempfile.mkdtemp())
)
needs_fortran = pytest.mark.skipif(
    not (HAVE_COMPILERS or REQUIRED), reason="no Fortran and C compilers"
)
needs_blas = pytest.mark.skipif(not (HAVE_BLAS or REQUIRED), reason="no BLAS to link")

DOCS = Path(__file__).parents[2] / "docs/src/content/docs/kernels"

PYCCEL_SOURCE = '''\
def fill(x: "float[:,:]", y: "float[:,:]", a: float, n: int, flag: bool, out: "int32[:]") -> None:
    """y[i, j] += a (10 i + j) x[i, j] on the first n rows; out[1] = 1 if flag."""
    for i in range(n):
        for j in range(x.shape[1]):
            y[i, j] += a * (10 * i + j) * x[i, j]
    if flag:
        out[1] = 1
'''

# a module, for its .mod file; out[0] is the size of the OpenMP team
F_SOURCE = """\
module fill_weights
  use, intrinsic :: iso_c_binding
  implicit none
contains
  pure function weight(i, j) result(w)
    integer(c_int64_t), intent(in) :: i, j
    real(c_double) :: w
    include "scale.inc"
    w = scale * real(10 * (i - 1) + (j - 1), c_double)
  end function weight
end module fill_weights

subroutine fill(x, x_shape, y, y_shape, a, n, flag, out, out_shape) bind(C)
  use, intrinsic :: iso_c_binding
  !$ use omp_lib
  use fill_weights
  implicit none
  integer(c_int64_t), intent(in) :: x_shape(2), y_shape(2), out_shape(1)
  real(c_double), intent(in) :: x(x_shape(2), x_shape(1))
  real(c_double), intent(inout) :: y(y_shape(2), y_shape(1))
  real(c_double), value :: a
  integer(c_int64_t), value :: n
  logical(c_bool), value :: flag
  integer(c_int32_t), intent(inout) :: out(out_shape(1))
  integer(c_int64_t) :: i, j

  out(1) = 1
  !$omp parallel num_threads(2)
  !$omp single
  !$ out(1) = omp_get_num_threads()
  !$omp end single
  !$omp do
  do i = 1, n
    do j = 1, x_shape(2)
      y(j, i) = y(j, i) + a * weight(i, j) * x(j, i)
    end do
  end do
  !$omp end do
  !$omp end parallel
  if (flag) out(2) = 1
end subroutine fill
"""

C_SOURCE = """\
#include <stdbool.h>
#include <stdint.h>
void fill(double *x, const int64_t *x_shape, double *y, const int64_t *y_shape,
          double a, int64_t n, bool flag, int32_t *out, const int64_t *out_shape) {
    (void)y_shape; (void)out_shape;
    for (int64_t i = 0; i < n; ++i)
        for (int64_t j = 0; j < x_shape[1]; ++j)
            y[i * x_shape[1] + j] += a * (10 * i + j) * x[i * x_shape[1] + j];
    if (flag) out[1] = 1;
}
"""

SCALE = "real(c_double), parameter :: scale = 1.0_c_double\n"


def _import(root, monkeypatch, module):
    package = module.partition(".")[0]
    monkeypatch.syspath_prepend(str(root))
    for loaded in [m for m in sys.modules if m.partition(".")[0] == package]:
        monkeypatch.delitem(sys.modules, loaded)
    return __import__(module, fromlist=["kernel"]).kernel


def _kernel(tmp_path, monkeypatch, name, files, options=""):
    """The kernel of a folder ``fpkg/kernels/<name>`` with `files`, and the folder."""
    root = tmp_path / "src"
    folder = root / "fpkg" / "kernels" / name
    folder.mkdir(parents=True)
    (root / "fpkg" / "__init__.py").write_text("")
    (root / "fpkg" / "kernels" / "__init__.py").write_text(
        "import cunumpy as xp\nKERNEL_PACKAGE = xp.kernels.KernelPackage('fpkg')\n"
    )
    (folder / "__init__.py").write_text(
        "from fpkg.kernels import KERNEL_PACKAGE\n"
        f"kernel = KERNEL_PACKAGE.from_folder(__name__, {options})\n"
    )
    for file, text in files.items():
        (folder / file).write_text(text)
    monkeypatch.setenv("FPKG_KERNEL_CACHE", str(tmp_path / "cache"))
    return _import(root, monkeypatch, f"fpkg.kernels.{name}"), folder


@pytest.fixture
def make(tmp_path, monkeypatch):
    def make(f_source=F_SOURCE, options="", **more):
        files = {"fill_pyccel.py": PYCCEL_SOURCE, "scale.inc": SCALE}
        files["fill_f.f90"] = f_source
        if more.get("c"):
            files["fill_c.c"] = C_SOURCE
        return _kernel(tmp_path, monkeypatch, "fill", files, options)

    return make


def _arguments():
    """Non-square arrays, so that a wrong axis order changes the result."""
    x = np.arange(1.0, 16.0).reshape(3, 5)
    return x, np.ones((3, 5)), 2.0, 2, True, np.zeros(2, dtype=np.int32)


def _assert_agrees(function, kernel):
    args, expected = _arguments(), _arguments()
    function(*args)
    kernel.host_kernel.kernel.get("python")(*expected)
    np.testing.assert_array_equal(args[1], expected[1])
    assert args[5][1] == 1
    return args[5][0]


# Builds and dispatch ------------------------------------------------------------------#


@needs_fortran
@pytest.mark.parametrize("openmp", ["1", "0"])
def test_the_fortran_version_runs_and_agrees_with_the_python_one(
    make, monkeypatch, openmp
):
    monkeypatch.setenv("FPKG_OPENMP", openmp)
    kernel, _ = make()
    host = kernel.host_kernel.kernel
    assert host.names[:2] == ("fortran", "pyccel")
    assert kernel.selected() == "fortran", host.errors
    # the team: also on macOS, whose C kernels have no OpenMP
    assert _assert_agrees(kernel, kernel) == (2 if openmp == "1" else 1)


@needs_fortran
def test_the_fortran_openmp_runtime_works_next_to_that_of_pyccel(make, monkeypatch):
    # on macOS the Pyccel build may load libomp, the Fortran one loads libgomp
    monkeypatch.setitem(
        globals(),
        "PYCCEL_SOURCE",
        PYCCEL_SOURCE.replace("    for i in", "    #$ omp parallel for\n    for i in"),
    )
    kernel, _ = make()
    host = kernel.host_kernel.kernel
    if not host.available("pyccel"):
        pytest.skip(f"no Pyccel build: {host.errors['pyccel']!r}")
    for _ in range(3):
        _assert_agrees(host.get("pyccel"), kernel)
        assert _assert_agrees(host.get("fortran"), kernel) == 2


@needs_fortran
def test_c_comes_before_fortran_and_a_setting_chooses_the_other(make):
    kernel, _ = make(c=True)
    host = kernel.host_kernel.kernel
    assert host.names[:3] == ("c", "fortran", "pyccel")
    assert kernel.selected() == "c", host.errors
    assert _assert_agrees(kernel, kernel) == 0  # the C version writes no team
    with xp.kernels.use_host_kernel_implementation("fortran", package="fpkg"):
        assert kernel.selected() == "fortran"
        assert _assert_agrees(kernel, kernel) == 2
    assert kernel.compile_host()["fortran"] is None


@needs_fortran
def test_a_strided_array_runs_the_next_implementation(make):
    kernel, _ = make()
    x, _, a, n, flag, out = _arguments()
    storage = np.ones((3, 10))
    kernel(x, storage[:, ::2], a, n, flag, out)
    assert kernel.selected() == "fortran"
    assert out.tolist() == [0, 1]  # not the Fortran version, which writes its team
    expected = _arguments()
    kernel(*expected)
    np.testing.assert_array_equal(storage[:, ::2], expected[1])
    with pytest.raises(TypeError, match="C-contiguous"):
        kernel.host_kernel.kernel.get("fortran")(x, storage[:, ::2], a, n, flag, out)


@needs_fortran
def test_a_generic_kernel_has_one_subroutine_per_element_type(tmp_path, monkeypatch):
    subroutine = """\
subroutine scale_{name}(x, x_shape, factor) bind(C)
  use, intrinsic :: iso_c_binding
  implicit none
  integer(c_int64_t), intent(in) :: x_shape(1)
  real({kind}), intent(inout) :: x(x_shape(1))
  real(c_double), value :: factor
  x = real(x * factor, {kind})
end subroutine
"""
    kernel, _ = _kernel(
        tmp_path,
        monkeypatch,
        "scale",
        {
            "scale_pyccel.py": "from typing import TypeVar\n"
            'T = TypeVar("T", "float32[:]", "float64[:]")\n'
            'def scale(x: "T", factor: float) -> None:\n'
            "    for i in range(x.shape[0]):\n        x[i] *= factor\n",
            "scale_f.f90": subroutine.format(name="float32", kind="c_float")
            + subroutine.format(name="float64", kind="c_double"),
        },
    )
    fortran = kernel.host_kernel.kernel.get("fortran")
    for dtype in (np.float32, np.float64):
        x = np.arange(4, dtype=dtype)
        fortran(x, 0.5)
        np.testing.assert_array_equal(x, 0.5 * np.arange(4))


# Failures -----------------------------------------------------------------------------#


@needs_fortran
def test_module_files_go_to_the_build_folder(make, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FPKG_KERNEL_CACHE", "cache")  # relative: the build runs in it
    kernel, folder = make()
    monkeypatch.setenv("FPKG_KERNEL_CACHE", "cache")
    before = sorted(folder.iterdir())
    kernel.host_kernel.kernel.get("fortran")
    assert sorted(p for p in folder.iterdir() if p.name != "__pycache__") == [
        p for p in before if p.name != "__pycache__"
    ]
    (module,) = tmp_path.rglob("*.mod")
    assert module.name == "fill_weights.mod"
    assert module.parents[2] == tmp_path / "cache"


@needs_fortran
def test_the_message_of_the_compiler_is_in_the_error(make):
    kernel, _ = make(F_SOURCE.replace("out(1) = 1\n", "out(1) = undeclared_name\n"))
    host = kernel.host_kernel.kernel
    assert not host.available("fortran")
    message = str(host.errors["fortran"])
    assert message.startswith("building the Fortran kernel fill_f.f90 failed")
    assert "undeclared_name" in message
    assert kernel.selected() != "fortran"


def test_without_a_fortran_compiler_the_next_version_runs(make, monkeypatch):
    monkeypatch.setenv("FC", "cunumpy-no-such-compiler")
    kernel, _ = make()
    host = kernel.host_kernel.kernel
    assert not host.available("fortran")
    message = str(host.errors["fortran"])
    assert "no compiler 'cunumpy-no-such-compiler'" in message or not HAVE_COMPILERS
    assert "apt install gfortran" in message or not HAVE_COMPILERS
    _assert_agrees(kernel, kernel)
    assert kernel.selected() != "fortran"


# The build key ------------------------------------------------------------------------#


@needs_fortran
def test_every_input_of_the_build_rebuilds(make, tmp_path, monkeypatch):
    kernel, folder = make()
    reference = kernel.host_kernel.kernel.get("python")
    cache = xp.kernels.CCache("fpkg")
    compiler = tmp_path / "fc"  # a compiler whose version can change
    real = " ".join(FC)
    compiler.write_text(
        f'#!/bin/sh\n[ "$1" = --version ] && echo "$FAKE_VERSION" && exit\nexec {real} "$@"\n'
    )
    compiler.chmod(0o755)
    other = tmp_path / "other-fc"
    other.symlink_to(compiler)
    monkeypatch.setenv("FAKE_VERSION", "1")
    monkeypatch.setenv("FC", str(compiler))
    paths = {}

    def builds():
        cache.compile(folder / "fill_f.f90", "fill", reference, **paths)
        return len(list((tmp_path / "cache" / "c").glob("fill_f-*")))

    assert builds() == 1
    assert builds() == 1  # nothing changed: loaded
    (folder / "fill_f.f90").write_text(F_SOURCE + "! a comment\n")
    assert builds() == 2
    (folder / "scale.inc").write_text(SCALE.replace("1.0", "2.0"))
    assert builds() == 3
    monkeypatch.setenv("FAKE_VERSION", "2")
    assert builds() == 4
    monkeypatch.setenv("FC", str(other))
    assert builds() == 5
    monkeypatch.setenv("FPKG_FORTRAN_FLAGS", "-O1")
    assert builds() == 6
    monkeypatch.setenv("FPKG_OPENMP", "0")
    assert builds() == 7
    paths["libraries"] = ["m"]
    assert builds() == 8
    paths["library_dirs"] = [tmp_path]
    assert builds() == 9
    paths["include_dirs"] = [tmp_path]
    assert builds() == 10
    assert builds() == 10


@needs_fortran
def test_processes_building_at_once_share_one_build(make, tmp_path):
    make()
    code = (
        "import numpy as np\n"
        "from fpkg.kernels.fill import kernel\n"
        "y = np.zeros((2, 3))\n"
        "kernel(np.ones((2, 3)), y, 1.0, 2, True, np.zeros(2, np.int32))\n"
        "assert kernel.selected() == 'fortran', kernel.host_kernel.kernel.errors\n"
        "assert y.tolist() == [[0, 1, 2], [10, 11, 12]]\n"
    )
    paths = [str(tmp_path / "src"), str(Path(xp.__file__).parents[1])]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(paths)}
    ranks = [subprocess.Popen([sys.executable, "-c", code], env=env) for _ in range(3)]
    assert [rank.wait() for rank in ranks] == [0, 0, 0]
    (build,) = (tmp_path / "cache" / "c").iterdir()  # and no staging folder is left
    assert build.name.startswith("fill_f-")


# External libraries -------------------------------------------------------------------#

TWICE_PYCCEL = '''\
def twice(x: "float[:]") -> None:
    """x *= 2."""
    for i in range(x.shape[0]):
        x[i] *= 2.0
'''

TWICE_C = """\
#include <stdint.h>
#include "twice.h"
void twice(double *x, const int64_t *x_shape) {
    for (int64_t i = 0; i < x_shape[0]; ++i) x[i] = library_twice(x[i]);
}
"""

TWICE_F = """\
subroutine twice(x, x_shape) bind(C)
  use, intrinsic :: iso_c_binding
  implicit none
  include "twice.inc"
  integer(c_int64_t), intent(in) :: x_shape(1)
  real(c_double), intent(inout) :: x(x_shape(1))
  integer(c_int64_t) :: i
  do i = 1, x_shape(1)
    x(i) = library_twice(x(i))
  end do
end subroutine
"""

TWICE_INC = """\
interface
  function library_twice(x) bind(C) result(y)
    import :: c_double
    real(c_double), value :: x
    real(c_double) :: y
  end function
end interface
"""


@needs_fortran
def test_a_folder_declares_its_libraries_and_paths(tmp_path, monkeypatch):
    kernel, folder = _kernel(
        tmp_path,
        monkeypatch,
        "twice",
        {
            "twice_pyccel.py": TWICE_PYCCEL,
            "twice_c.c": TWICE_C,
            "twice_f.f90": TWICE_F,
        },
        # relative to the folder; the library is found there also when it is loaded
        options="libraries=['twice'], library_dirs=['lib'], include_dirs=['include']",
    )
    (folder / "include").mkdir()
    (folder / "include" / "twice.h").write_text("double library_twice(double);\n")
    (folder / "include" / "twice.inc").write_text(TWICE_INC)
    (folder / "lib").mkdir()
    host = kernel.host_kernel.kernel
    source = tmp_path / "library.c"
    source.write_text("double library_twice(double x) { return 2.0 * x; }\n")
    suffix = "dylib" if sys.platform == "darwin" else "so"
    name = f"libtwice.{suffix}"
    install_name = (
        ["-install_name", f"@rpath/{name}"] if sys.platform == "darwin" else []
    )
    subprocess.run(
        ["cc", "-shared", "-fPIC", *install_name, source, "-o", folder / "lib" / name],
        check=True,
    )
    for implementation in ("c", "fortran"):
        x = np.arange(4.0)
        host.get(implementation)(x)
        assert x.tolist() == [0.0, 2.0, 4.0, 6.0]


@needs_fortran
@pytest.mark.parametrize("implementation", ["c", "fortran"])
def test_a_missing_library_is_named_with_the_folder(make, implementation):
    kernel, folder = make(options="libraries=['m', 'cunumpy-no-such-lib']", c=True)
    host = kernel.host_kernel.kernel
    assert not host.available(implementation)
    first_line = str(host.errors[implementation]).splitlines()[0]
    assert str(folder.resolve()) in first_line
    assert "does not find: cunumpy-no-such-lib (" in first_line


@pytest.mark.parametrize("option", ["libraries", "library_dirs", "include_dirs"])
def test_a_string_instead_of_a_list_is_refused(make, option):
    with pytest.raises(TypeError, match=f"{option} of .* takes a list, got 'blas'"):
        make(options=f"{option}='blas'")


@needs_fortran
def test_a_stored_build_whose_library_is_gone_names_the_folder(make, monkeypatch):
    kernel, folder = make()
    host = kernel.host_kernel.kernel
    host.get("fortran")

    def gone(directory, stem):
        raise ImportError("Library not loaded: libtwice")

    monkeypatch.setattr(c_kernels, "_load_extension", gone)
    with pytest.raises(
        ImportError, match="does not load, delete it .*libtwice"
    ) as info:
        xp.kernels.CCache("fpkg").compile(
            folder / "fill_f.f90",
            "fill",
            host.get("python"),
            [folder.parents[2]],
        )
    assert str(folder.resolve()) in str(info.value)


# The documentation --------------------------------------------------------------------#


@pytest.fixture
def my_sim(tmp_path, monkeypatch):
    """The package ``my_sim`` written from the code blocks of the kernels guide."""
    kernels = tmp_path / "my_sim" / "kernels"
    kernels.mkdir(parents=True)
    (tmp_path / "my_sim" / "__init__.py").write_text("")
    (kernels / "__init__.py").write_text(
        "import cunumpy as xp\nKERNEL_PACKAGE = xp.kernels.KernelPackage('my-sim')\n"
    )
    monkeypatch.setenv("MY_SIM_KERNEL_CACHE", str(tmp_path / "cache"))
    for page in ("fortran-kernel.md", "c-kernel.md"):
        blocks = re.findall(
            r"^```\w+\n((?:#|//|!) (my_sim/kernels/(?:matvec|scale_rows)/\w+\.\w+).*?)^```",
            (DOCS / page).read_text(),
            re.MULTILINE | re.DOTALL,
        )
        assert blocks
        for text, path in blocks:
            (tmp_path / path).parent.mkdir(exist_ok=True)
            (tmp_path / path).write_text(text)
    return lambda name: _import(tmp_path, monkeypatch, f"my_sim.kernels.{name}")


@needs_fortran
def test_the_documented_fortran_kernel(my_sim):
    kernel = my_sim("scale_rows")
    x, w = np.arange(12.0).reshape(3, 4), np.array([1.0, 2.0, 3.0])
    expected = x * w[:, None]
    kernel(x, w)
    assert kernel.selected() == "fortran", kernel.host_kernel.kernel.errors
    np.testing.assert_array_equal(x, expected)


@needs_blas
@pytest.mark.parametrize("implementation", ["c", "fortran"])
@pytest.mark.parametrize("shape", [(5, 3), (5, 0), (0, 3), (0, 0)])
def test_the_documented_blas_kernels_give_the_result_of_numpy(
    my_sim, implementation, shape
):
    kernel = my_sim("matvec")
    rng = np.random.default_rng(1)
    a, x, y = rng.random(shape), rng.random(shape[1]), np.full(shape[0], np.nan)
    kernel.host_kernel.kernel.get(implementation)(a, x, y)
    np.testing.assert_allclose(y, a @ x, rtol=1e-14)
