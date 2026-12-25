"""``cunumpy compile``: every compiled host version of every registered package, built ahead of a call."""

import importlib
import io
import re
import shutil
import sys
import textwrap
import threading
from importlib.metadata import EntryPoint

import pytest

import cunumpy as xp
from cunumpy import _compile

needs_builds = pytest.mark.skipif(
    shutil.which("cc") is None, reason="no C compiler for the C and Pyccel builds"
)

PACKAGE_INIT = """\
import cunumpy as xp

KERNEL_PACKAGE = xp.kernels.KernelPackage("cpkg-compile")
"""

FOLDER_INIT = """\
from cpkg_compile.kernels import KERNEL_PACKAGE

kernel = KERNEL_PACKAGE.from_folder(__name__, missing_cuda="fallback")
"""

AXPY_PYCCEL = '''\
def axpy(x: "float[:]", y: "float[:]", a: float) -> None:
    """y += a x."""
    for i in range(x.shape[0]):
        y[i] += a * x[i]
'''

AXPY_C = """\
#include <stdint.h>
void axpy(double *x, const int64_t *x_shape, double *y, const int64_t *y_shape, double a) {
    (void)y_shape;
    for (int64_t i = 0; i < x_shape[0]; ++i) y[i] += a * x[i];
}
"""

ADD_ONE_PYCCEL = '''\
def add_one(x: "float[:]") -> None:
    """x += 1."""
    for i in range(x.shape[0]):
        x[i] += 1.0
'''

BROKEN_PYCCEL = '''\
import json


def broken(x: "float[:]") -> None:
    """Pyccel cannot translate json."""
    json.dumps(x[0])
'''

PLAIN_INIT = """\
import cunumpy as xp


def plain(x):
    x += 1.0


kernel = xp.kernels.Kernel(plain, name="plain", missing_cuda="fallback")
"""


def _write_package(root, *, broken=False):
    """Write ``cpkg_compile.kernels`` with the kernel folders under `root`."""
    kernels = root / "cpkg_compile" / "kernels"
    kernels.mkdir(parents=True)
    (root / "cpkg_compile" / "__init__.py").write_text("")
    (kernels / "__init__.py").write_text(PACKAGE_INIT)
    folders = {
        "axpy": {"axpy_pyccel.py": AXPY_PYCCEL, "axpy_c.c": AXPY_C},
        "add_one": {"add_one_pyccel.py": ADD_ONE_PYCCEL},
    }
    if broken:
        folders["broken"] = {"broken_pyccel.py": BROKEN_PYCCEL}
    for name, files in folders.items():
        (kernels / name).mkdir()
        (kernels / name / "__init__.py").write_text(FOLDER_INIT)
        for file, text in files.items():
            (kernels / name / file).write_text(textwrap.dedent(text))
    (kernels / "plain").mkdir()
    (kernels / "plain" / "__init__.py").write_text(PLAIN_INIT)
    (kernels / "tests").mkdir()
    (kernels / "tests" / "__init__.py").write_text(
        "raise ImportError('tests are not kernels')\n"
    )
    importlib.invalidate_caches()


@pytest.fixture
def registered(tmp_path, monkeypatch):
    """Register ``cpkg`` (the package written by `_write_package`), with a fresh cache."""
    monkeypatch.syspath_prepend(str(tmp_path / "src"))
    monkeypatch.setenv("CPKG_COMPILE_KERNEL_CACHE", str(tmp_path / "cache"))
    # serial builds: the macOS runners have no libomp for an OpenMP Pyccel build
    monkeypatch.setenv("CPKG_COMPILE_OPENMP", "0")
    points = [EntryPoint("cpkg", "cpkg_compile.kernels", _compile.ENTRY_POINT_GROUP)]
    monkeypatch.setattr(_compile, "entry_points", lambda group: points)
    yield tmp_path
    for name in [name for name in sys.modules if name.startswith("cpkg_compile")]:
        del sys.modules[name]


def _parse(argv):
    import argparse

    parser = argparse.ArgumentParser()
    _compile.add_compile_arguments(parser)
    return parser.parse_args(argv)


def _run(*argv):
    out = io.StringIO()
    args = _parse(argv)
    status = (
        _compile.list_packages(out)
        if args.list
        else _compile.compile_packages(
            args.packages, jobs=args.jobs, cuda=args.cuda, out=out
        )
    )
    return status, out.getvalue()


def test_the_catalog_takes_the_kernels_of_the_folders(registered):
    _write_package(registered / "src")
    catalog = xp.kernels.KernelCatalog.from_kernel_folders("cpkg_compile.kernels")
    assert sorted(catalog) == ["add_one", "axpy", "plain"]
    axpy = catalog["axpy"].host_kernel.kernel
    assert axpy.compiled_names == ("c", "pyccel")
    assert catalog["add_one"].host_kernel.kernel.compiled_names == ("pyccel",)


def test_numpy_only_kernel_is_not_a_failure(registered):
    _write_package(registered / "src")
    catalog = xp.kernels.KernelCatalog.from_kernel_folders("cpkg_compile.kernels")
    assert catalog["plain"].compile_host() == {}
    assert _compile._describe({}) == (True, "nothing to compile")


@needs_builds
def test_both_host_versions_are_built(registered):
    pytest.importorskip("pyccel", reason="pyccel is not installed")
    _write_package(registered / "src")
    status, out = _run("cpkg", "--jobs", "1")
    assert status == 0, out
    assert "ok     cpkg.axpy: c, pyccel" in out
    assert "ok     cpkg.add_one: pyccel" in out
    assert "ok     cpkg.plain: nothing to compile" in out
    cache = registered / "cache"
    assert any((cache / "c").iterdir())
    assert any(path.name.startswith("axpy_pyccel") for path in cache.iterdir())


@needs_builds
def test_a_second_run_loads_the_builds(registered):
    pytest.importorskip("pyccel", reason="pyccel is not installed")
    _write_package(registered / "src")
    assert _run("cpkg")[0] == 0
    cache = registered / "cache"
    before = {path: path.stat().st_mtime_ns for path in cache.rglob("*.so")}
    for name in [name for name in sys.modules if name.startswith("cpkg_compile")]:
        del sys.modules[name]
    status, out = _run("cpkg", "--jobs", "4")
    assert status == 0, out
    assert {path: path.stat().st_mtime_ns for path in cache.rglob("*.so")} == before


@needs_builds
def test_a_failure_does_not_stop_the_others(registered):
    pytest.importorskip("pyccel", reason="pyccel is not installed")
    _write_package(registered / "src", broken=True)
    status, out = _run("--jobs", "3")
    assert status == 1, out
    assert "FAILED cpkg.broken: pyccel:" in out
    assert "ok     cpkg.add_one: pyccel" in out
    assert "ok     cpkg.axpy: c, pyccel" in out


def test_a_package_that_does_not_import(registered, monkeypatch):
    points = [EntryPoint("gone", "no_such_package.kernels", _compile.ENTRY_POINT_GROUP)]
    monkeypatch.setattr(_compile, "entry_points", lambda group: points)
    status, out = _run()
    assert status == 1
    assert (
        "FAILED gone: cannot import no_such_package.kernels: ModuleNotFoundError" in out
    )
    status, out = _run("--list")
    assert status == 1
    assert "gone (no_such_package.kernels): cannot import" in out


def test_an_unknown_package_names_the_registered_ones(registered):
    status, out = _run("nope")
    assert status == 2
    assert "unknown kernel package(s): nope (registered: cpkg)" in out


def test_no_registered_package(monkeypatch):
    monkeypatch.setattr(_compile, "entry_points", lambda group: [])
    assert _run() == (
        0,
        "no kernel packages registered (entry point group 'cunumpy.kernels')\n",
    )
    assert _run("--list")[0] == 0
    assert xp.kernels.registered_kernel_packages() == {}


def test_the_list_counts_the_kernels(registered):
    pytest.importorskip("pyccel")  # the key holds the compiler's identity
    _write_package(registered / "src")
    status, out = _run("--list")
    assert status == 0
    first, second = out.splitlines()
    assert first == (
        "cpkg (cpkg_compile.kernels): 3 kernels, 2 with compiled host versions, 0 with CUDA"
    )
    assert second.startswith("  pyccel compile --language c; compiler ")


def test_cuda_without_a_gpu(registered, monkeypatch):
    import cunumpy.xp

    monkeypatch.setattr(cunumpy.xp, "cupy_available", lambda: False)
    status, out = _run("--cuda")
    assert status == 2
    assert "--cuda needs CuPy and a GPU" in out


def test_jobs_must_be_positive(registered, capsys):
    _write_package(registered / "src")
    catalog = xp.kernels.KernelCatalog.from_kernel_folders("cpkg_compile.kernels")
    with pytest.raises(ValueError, match="jobs must be positive"):
        catalog.compile_host(0)
    assert _compile.main(["compile", "--jobs", "0"]) == 2
    assert "--jobs must be positive" in capsys.readouterr().out


def test_main_lists(registered, capsys):
    pytest.importorskip("pyccel")  # the key holds the compiler's identity
    _write_package(registered / "src")
    assert _compile.main(["compile", "--list"]) == 0
    assert "cpkg (cpkg_compile.kernels): 3 kernels" in capsys.readouterr().out


def test_the_report_names_the_first_line_of_the_error():
    error = RuntimeError("\n  pyccel failed\n  more detail\n")
    assert _compile._describe({"c": None, "pyccel": error}) == (
        False,
        "pyccel: RuntimeError: pyccel failed",
    )
    assert _compile._first_line(KeyError()) == "KeyError"


def test_a_compiled_host_kernel_reports_its_error():
    def fails(module):
        raise RuntimeError("no compiler")

    host = xp.kernels.CompiledHostKernel("json", "dumps", fails)
    kernel = xp.kernels.Kernel(
        xp.kernels.PyccelKernel(host), name="dumps", missing_cuda="fallback"
    )
    result = kernel.compile_host()
    assert list(result) == ["pyccel"]
    assert isinstance(result["pyccel"], RuntimeError)


def _recording_catalog(count):
    """A catalog of `count` kernels whose compiler records the thread it runs in."""
    threads = []

    def record(module):
        threads.append(threading.get_ident())
        raise RuntimeError("recorded")

    kernels = {
        f"k{i}": xp.kernels.Kernel(
            xp.kernels.PyccelKernel(
                xp.kernels.CompiledHostKernel("json", "dumps", record)
            ),
            name=f"k{i}",
            missing_cuda="fallback",
        )
        for i in range(count)
    }
    return xp.kernels.KernelCatalog(kernels), threads


def test_one_job_compiles_in_the_calling_thread():
    catalog, threads = _recording_catalog(3)
    seen = []
    results = catalog.compile_host(on_result=lambda name, result: seen.append(name))
    assert seen == ["k0", "k1", "k2"]
    assert list(results) == ["k0", "k1", "k2"]
    assert threads == [threading.get_ident()] * 3


def test_several_jobs_compile_in_threads():
    catalog, threads = _recording_catalog(3)
    seen = []
    results = catalog.compile_host(3, on_result=lambda name, result: seen.append(name))
    assert sorted(seen) == ["k0", "k1", "k2"]
    assert list(results) == ["k0", "k1", "k2"]
    assert all(
        isinstance(result["pyccel"], RuntimeError) for result in results.values()
    )
    assert threading.get_ident() not in threads


def test_a_single_kernel_needs_no_thread():
    catalog, threads = _recording_catalog(1)
    catalog.compile_host(4)
    assert threads == [threading.get_ident()]


def test_main_accepts_one_job(registered, capsys):
    pytest.importorskip("pyccel")  # the key holds the compiler's identity
    _write_package(registered / "src")
    assert _compile.main(["compile", "--list", "--jobs", "1"]) == 0


def test_two_kernels_two_jobs_use_threads():
    catalog, threads = _recording_catalog(2)
    catalog.compile_host(2)
    assert len(threads) == 2
    assert threading.get_ident() not in threads


def test_all_cpus_by_default(monkeypatch):
    import cunumpy._dispatch

    monkeypatch.setattr(cunumpy._dispatch.os, "cpu_count", lambda: 4)
    catalog, threads = _recording_catalog(3)
    catalog.compile_host(None)
    assert threading.get_ident() not in threads
    monkeypatch.setattr(cunumpy._dispatch.os, "cpu_count", lambda: None)
    catalog, threads = _recording_catalog(3)
    catalog.compile_host(None)
    assert threads == [threading.get_ident()] * 3


def test_the_package_line_gives_the_time(registered):
    _write_package(registered / "src")
    with xp.kernels.use_host_kernel_implementation("python"):
        out = io.StringIO()
        _compile.compile_packages(["cpkg"], jobs=1, out=out)
    seconds = re.search(r"cpkg: 3 kernels in ([0-9.]+) s", out.getvalue())
    assert seconds is not None, out.getvalue()
    assert 0 <= float(seconds.group(1)) < 3600


def test_the_help_describes_the_command(capsys):
    with pytest.raises(SystemExit):
        _compile.main(["compile", "--help"])
    assert "Compile the kernels of the installed packages" in capsys.readouterr().out


def test_the_result_is_the_build_error_not_the_lookup():
    def python():
        return lambda x: None

    def fails():
        raise RuntimeError("compiler crashed")

    host = xp.kernels.HostImplementations("k", {"python": python, "c": fails})
    result = host.compile()
    assert list(result) == ["c"]
    assert isinstance(result["c"], RuntimeError)
    assert str(result["c"]) == "compiler crashed"
