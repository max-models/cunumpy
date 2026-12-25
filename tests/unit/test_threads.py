"""Tests for `cunumpy.threads`: the BLAS limit, its restore, and the thread report.

The limit is checked on the BLAS that NumPy and SciPy load; the oversubscription
logic on synthetic pools, so it does not depend on the machine.
"""

import ctypes
import ctypes.util
import json
import os
import subprocess
import sys
import warnings

import numpy as np
import pytest

import cunumpy as xp
from cunumpy import threads
from cunumpy.kernel_testing import emulation_compiler

threadpoolctl = pytest.importorskip("threadpoolctl")


def _blas_counts():
    return {
        pool.filepath: pool.num_threads
        for pool in threads.thread_pools()
        if pool.user_api == "blas"
    }


@pytest.fixture
def blas():
    """The loaded BLAS pools at two threads or more (skip without a controllable BLAS)."""
    np.dot(np.ones(4), np.ones(4))  # make sure NumPy's BLAS is loaded
    counts = _blas_counts()
    if not counts:
        pytest.skip("no BLAS that threadpoolctl controls")
    controller = threadpoolctl.ThreadpoolController()
    before = {lib.filepath: lib.num_threads for lib in controller.lib_controllers}
    for lib in controller.lib_controllers:
        if lib.user_api == "blas":
            lib.set_num_threads(2)
    yield counts
    for lib in threadpoolctl.ThreadpoolController().lib_controllers:
        if lib.filepath in before:
            lib.set_num_threads(before[lib.filepath])


@pytest.fixture
def no_blas_env(monkeypatch):
    for names in threads.BLAS_THREAD_ENV_VARS.values():
        for name in names:
            monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv(xp._blas_env.MARKER, raising=False)


def test_module_is_part_of_the_namespace():
    assert xp.threads is threads
    assert "threads" in xp.__all__


def test_limit_and_restore(blas, no_blas_env):
    previous = threads.limit_blas_threads(1)
    assert set(previous) == set(blas)
    assert set(previous.values()) == {2}
    assert set(_blas_counts().values()) == {1}
    threads.restore_blas_threads(previous)
    assert set(_blas_counts().values()) == {2}


def test_context_manager_restores(blas, no_blas_env):
    with threads.blas_threads(1) as previous:
        assert previous
        assert set(_blas_counts().values()) == {1}
    assert set(_blas_counts().values()) == {2}


def test_a_library_set_in_the_environment_keeps_its_threads(blas, monkeypatch):
    for names in threads.BLAS_THREAD_ENV_VARS.values():
        for name in names:
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "2")
    previous = threads.limit_blas_threads(1)
    pools = {pool.filepath: pool for pool in threads.thread_pools()}
    for path in blas:
        if pools[path].internal_api == "openblas":
            assert path not in previous
            assert pools[path].num_threads == 2
    # an MKL setting does not exempt OpenBLAS
    monkeypatch.delenv("OPENBLAS_NUM_THREADS")
    monkeypatch.setenv("MKL_NUM_THREADS", "4")
    previous = threads.limit_blas_threads(1)
    threads.restore_blas_threads(previous)
    assert all(
        path in previous
        for path, pool in pools.items()
        if pool.internal_api == "openblas"
    )


def test_openmp_pool_is_not_changed(blas, no_blas_env):
    path = ctypes.util.find_library("gomp")
    if path is None:
        pytest.skip("no libgomp")
    ctypes.CDLL(path)
    before = {
        pool.filepath: pool.num_threads
        for pool in threads.thread_pools()
        if pool.user_api == "openmp"
    }
    if not before:
        pytest.skip("threadpoolctl does not see the OpenMP runtime")
    with threads.blas_threads(1):
        after = {
            pool.filepath: pool.num_threads
            for pool in threads.thread_pools()
            if pool.user_api == "openmp"
        }
    assert after == before


def test_limit_rejects_zero_threads():
    with pytest.raises(ValueError, match="at least 1"):
        threads.limit_blas_threads(0)


def test_without_threadpoolctl_nothing_changes(monkeypatch):
    monkeypatch.setattr(threads, "_threadpoolctl", lambda: None)
    assert threads.thread_pools() == []
    with pytest.warns(RuntimeWarning, match="threadpoolctl"):
        assert threads.limit_blas_threads(1) == {}
    report = threads.thread_report()
    assert report.threadpoolctl is False
    assert report.blas_threads == 0


def _pools(openmp, blas):
    pools = []
    if openmp:
        pools.append(threads.ThreadPool("openmp", "openmp", "libgomp", openmp))
    if blas:
        pools.append(threads.ThreadPool("blas", "openblas", "libopenblas", blas))
    return pools


@pytest.mark.parametrize(
    ("cores", "ranks", "openmp", "blas", "oversubscribed", "competes"),
    [
        (8, 1, 8, 1, False, False),  # one rank on all cores, BLAS limited
        (8, 1, 8, 8, False, True),  # BLAS threads next to the OpenMP kernels
        (8, 4, 8, 1, True, False),  # four unbound ranks with eight threads each
        (8, 4, 2, 1, False, False),  # four ranks with two threads: fits
        (8, 2, 4, 1, False, False),
    ],
)
def test_report_flags(
    monkeypatch, cores, ranks, openmp, blas, oversubscribed, competes
):
    monkeypatch.setattr(threads, "thread_pools", lambda: _pools(openmp, blas))
    monkeypatch.setattr(threads, "available_cores", lambda: cores)
    monkeypatch.setattr(threads, "ranks_per_node", lambda comm: ranks)
    monkeypatch.setattr(threads.os, "cpu_count", lambda: cores)
    report = threads.thread_report()
    assert (report.oversubscribed, report.blas_competes) == (oversubscribed, competes)
    assert report.openmp_threads == openmp
    assert report.blas_threads == blas
    json.dumps(report.as_dict())  # plain data
    assert f"{ranks} rank(s) per node" in report.summary()


def test_bound_ranks_are_judged_by_their_own_cores(monkeypatch):
    """Four ranks bound to two cores each of an eight-core node, with two threads each."""
    monkeypatch.setattr(threads, "thread_pools", lambda: _pools(2, 1))
    monkeypatch.setattr(threads, "available_cores", lambda: 2)
    monkeypatch.setattr(threads, "ranks_per_node", lambda comm: 4)
    monkeypatch.setattr(threads.os, "cpu_count", lambda: 8)
    assert not threads.thread_report().oversubscribed
    monkeypatch.setattr(threads, "thread_pools", lambda: _pools(4, 1))
    assert threads.thread_report().oversubscribed


def test_openmp_threads_from_the_environment(monkeypatch):
    monkeypatch.setattr(threads, "thread_pools", list)
    monkeypatch.setenv("OMP_NUM_THREADS", "3,2")
    assert threads.thread_report().openmp_threads == 3


def test_configure_threads_warns_when_oversubscribed(monkeypatch):
    monkeypatch.setattr(threads, "limit_blas_threads", lambda n: {})
    monkeypatch.setattr(threads, "thread_pools", lambda: _pools(8, 1))
    monkeypatch.setattr(threads, "available_cores", lambda: 8)
    monkeypatch.setattr(threads, "ranks_per_node", lambda comm: 4)
    monkeypatch.setattr(threads.os, "cpu_count", lambda: 8)
    with pytest.warns(threads.OversubscriptionWarning, match="OMP_NUM_THREADS"):
        report = threads.configure_threads()
    assert report.oversubscribed
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        threads.configure_threads(warn=False)


@pytest.mark.parametrize("name", ["OMP_PROC_BIND", "OMP_PLACES"])
def test_a_binding_variable_explains_the_oversubscription(monkeypatch, name):
    monkeypatch.setattr(threads, "limit_blas_threads", lambda n: {})
    monkeypatch.setattr(threads, "thread_pools", lambda: _pools(8, 1))
    monkeypatch.setattr(threads, "available_cores", lambda: 1)  # the bound main thread
    monkeypatch.setattr(threads, "ranks_per_node", lambda comm: 1)
    monkeypatch.setattr(threads.os, "cpu_count", lambda: 20)
    monkeypatch.setenv(name, "close" if name == "OMP_PROC_BIND" else "cores")
    with pytest.warns(threads.OversubscriptionWarning, match="taskset"):
        threads.configure_threads()
    monkeypatch.setenv(name, "false")
    with pytest.warns(threads.OversubscriptionWarning, match="set OMP_NUM_THREADS"):
        threads.configure_threads()


def test_configure_threads_limits_blas(blas, no_blas_env, monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    report = threads.configure_threads()
    try:
        assert report.blas_threads == 1
        assert not report.blas_competes
        assert report.blas_limited
        assert report.env["OMP_NUM_THREADS"] == "1"
    finally:
        threadpoolctl.threadpool_limits(limits=2, user_api="blas")


def test_ranks_per_node_without_mpi():
    from maybempi import MPI

    assert threads.ranks_per_node(None) == 1
    assert threads.ranks_per_node(MPI.COMM_WORLD) == MPI.COMM_WORLD.Get_size()


def test_command_line_prints_the_report(capsys, blas, no_blas_env):
    threads.main(["--limit"])
    out = capsys.readouterr().out
    assert "rank(s) per node" in out
    assert "blas" in out
    threads.main(["--json"])
    assert json.loads(capsys.readouterr().out)["cores"] >= 1


@pytest.fixture
def openmp(monkeypatch):
    """libgomp loaded and seen by threadpoolctl; the OpenMP threads restored afterwards.

    Other OpenMP runtimes may be loaded too (LLVM's libomp by another library):
    the counts are set through `set_openmp_threads`, which sets all of them, and
    read from libgomp, which runs the Pyccel kernels built with GCC.
    """
    path = ctypes.util.find_library("gomp")
    if path is None:
        pytest.skip("no libgomp")
    gomp = ctypes.CDLL(path)
    if threads.openmp_threads() is None:
        pytest.skip("threadpoolctl does not see the OpenMP runtime")
    before = threads.openmp_threads()
    yield gomp
    threads.set_openmp_threads(before)


def test_set_openmp_threads_sets_what_the_kernels_read(openmp):
    threads.set_openmp_threads(3)
    assert openmp.omp_get_max_threads() == 3
    assert threads.set_openmp_threads(1) == 3
    # omp_get_max_threads() is what a kernel's parallel region uses
    assert openmp.omp_get_max_threads() == 1
    assert threads.openmp_threads() == 1
    assert threads.set_openmp_threads(2) == 1
    assert openmp.omp_get_max_threads() == 2


def test_openmp_threads_reads_the_runtime(openmp):
    threads.set_openmp_threads(2)
    assert threads.openmp_threads() == 2


def test_the_largest_count_of_the_runtimes_is_reported(openmp):
    """With several runtimes loaded the former count is the largest of them."""
    if len(threads._openmp_libs()) < 2:
        pytest.skip("one OpenMP runtime loaded")
    threads.set_openmp_threads(2)
    openmp.omp_set_num_threads(5)  # libgomp alone
    assert threads.openmp_threads() == 5
    assert threads.set_openmp_threads(1) == 5


def test_without_an_openmp_runtime_nothing_changes(monkeypatch):
    monkeypatch.setattr(threads, "_threadpoolctl", lambda: None)
    assert threads.openmp_threads() is None
    assert threads.set_openmp_threads(1) is None


def test_a_runtime_loaded_later_is_found(monkeypatch):
    """Every call looks at the loaded libraries again."""
    monkeypatch.setattr(threads, "_threadpoolctl", lambda: None)
    assert threads.openmp_threads() is None
    monkeypatch.undo()
    path = ctypes.util.find_library("gomp")
    if path is None:
        pytest.skip("no libgomp")
    ctypes.CDLL(path)
    if not [p for p in threads.thread_pools() if p.user_api == "openmp"]:
        pytest.skip("threadpoolctl does not see the OpenMP runtime")
    assert threads.openmp_threads() is not None


def test_set_openmp_threads_rejects_zero_threads():
    with pytest.raises(ValueError, match="at least 1"):
        threads.set_openmp_threads(0)


@pytest.mark.parametrize(
    ("environment", "expected"),
    [
        ({}, "10000000"),
        ({"GOMP_SPINCOUNT": "5"}, "5"),
        ({"OMP_WAIT_POLICY": "passive"}, None),
    ],
)
def test_import_sets_the_spin_of_idle_openmp_threads_unless_configured(
    environment, expected
):
    import os
    import subprocess
    import sys

    env = {
        key: value
        for key, value in os.environ.items()
        if key not in ("GOMP_SPINCOUNT", "OMP_WAIT_POLICY")
    }
    env.update(environment)
    out = subprocess.run(
        [
            sys.executable,
            "-c",
            "import os, cunumpy; print(os.environ.get('GOMP_SPINCOUNT'))",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()[-1]
    assert out == str(expected)


_BLAS_AFTER_IMPORT = """
import json, os, sys
if sys.argv[1] == "numpy":
    import numpy, scipy.linalg
import cunumpy as xp
import scipy.linalg
from threadpoolctl import threadpool_info

def counts():
    # by library, and which OpenBLAS builds use their own threads (not OpenMP's)
    return sorted(
        (i["internal_api"], i.get("threading_layer"), i["num_threads"])
        for i in threadpool_info()
        if i["user_api"] == "blas"
    )

result = {"after": counts(), "marker": os.environ.get(xp._blas_env.MARKER, "")}
with xp.threads.blas_threads(2):
    result["inside"] = counts()
result["restored"] = counts()
print(json.dumps(result))
"""


def _blas_after_import(first: str, **environment: str) -> dict:
    import os
    import subprocess
    import sys

    env = {
        key: value
        for key, value in os.environ.items()
        if key != xp._blas_env.MARKER
        and not any(key in names for names in threads.BLAS_THREAD_ENV_VARS.values())
    }
    env.update(environment)
    out = subprocess.run(
        [sys.executable, "-c", _BLAS_AFTER_IMPORT, first],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()[-1]
    return json.loads(out)


def _threads_of(pools: list, library: str) -> set[int]:
    """The thread counts of the pthreads builds of ``library`` (OpenMP ones share the kernels' pool)."""
    return {n for api, layer, n in pools if api == library and layer != "openmp"}


def _two_cores() -> None:
    if threads.available_cores() < 2:
        pytest.skip("needs two cores")
    if not _blas_counts():
        pytest.skip("no BLAS that threadpoolctl controls")


@pytest.mark.parametrize("first", ["cunumpy", "numpy"])
def test_import_puts_blas_on_one_thread_and_blas_threads_raises_it(first):
    _two_cores()
    result = _blas_after_import(first)
    if first == "cunumpy":
        # every BLAS, whichever library: each read its variable when it loaded
        assert {n for *_, n in result["after"]} == {1}
    else:
        # loaded before: threadpoolctl limits the builds with their own threads
        # (one that shares the kernels' OpenMP pool is left alone, on purpose)
        assert _threads_of(result["after"], "openblas") <= {1}
    assert "OPENBLAS_NUM_THREADS" in result["marker"].split(",")
    if not _threads_of(result["after"], "openblas"):
        pytest.skip("no OpenBLAS with its own threads to raise")
    # SciPy's own copy too: loaded before the count was raised
    assert _threads_of(result["inside"], "openblas") == {2}
    assert _threads_of(result["restored"], "openblas") == {1}


def test_a_blas_thread_count_set_by_the_user_is_kept():
    _two_cores()
    result = _blas_after_import("cunumpy", OPENBLAS_NUM_THREADS="2")
    if not _threads_of(result["after"], "openblas"):
        pytest.skip("no OpenBLAS with its own threads")
    assert _threads_of(result["after"], "openblas") == {2}
    assert "OPENBLAS_NUM_THREADS" not in result["marker"].split(",")
    assert _threads_of(result["restored"], "openblas") == {2}
    # another library keeps cunumpy's default: an OpenBLAS setting does not exempt MKL
    assert {n for api, _, n in result["after"] if api != "openblas"} <= {1}


def test_the_variables_cunumpy_set_are_not_taken_for_the_users(monkeypatch):
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "1")
    monkeypatch.setenv(xp._blas_env.MARKER, "MKL_NUM_THREADS,OPENBLAS_NUM_THREADS")
    assert not threads._env_overrides("openblas")
    monkeypatch.setenv(xp._blas_env.MARKER, "MKL_NUM_THREADS")
    assert threads._env_overrides("openblas")
    monkeypatch.setenv("GOTO_NUM_THREADS", "3")  # the user's, whatever the marker says
    monkeypatch.setenv(xp._blas_env.MARKER, "OPENBLAS_NUM_THREADS")
    assert threads._env_overrides("openblas")
    monkeypatch.delenv("GOTO_NUM_THREADS")
    monkeypatch.setenv(
        "OPENBLAS_NUM_THREADS", "2"
    )  # changed from cunumpy's 1: the user's
    assert threads._env_overrides("openblas")


def test_the_default_leaves_a_library_the_user_set(monkeypatch):
    for names in threads.BLAS_THREAD_ENV_VARS.values():
        for name in names:
            monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv(xp._blas_env.MARKER, raising=False)
    monkeypatch.setenv("MKL_NUM_THREADS", "4")
    changed = xp._blas_env.set_default_blas_threads()
    assert changed == ("OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS")
    assert xp._blas_env.set_by_cunumpy() == {"OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS"}
    import os

    assert os.environ["MKL_NUM_THREADS"] == "4"
    # a second call (a child process) sets the same, not the user's
    assert xp._blas_env.set_default_blas_threads() == changed


FORK = r"""
import ctypes
import multiprocessing
import sys

import numpy as np

import cunumpy as xp
from cunumpy._kernels_src.radix_argsort import kernel


def sort():
    keys = np.random.default_rng(0).integers(0, 1000, 300_000)
    order = np.empty(keys.size, dtype=np.int64)
    kernel(keys, order)
    np.testing.assert_array_equal(order, np.argsort(keys, kind="stable"))
    assert xp.threads.openmp_threads() == expected


def in_child():
    child = multiprocessing.get_context("fork").Process(target=sort)
    child.start()
    child.join(30)
    exitcode = child.exitcode
    child.kill()
    return exitcode


expected = 1
if sys.argv[2] == "other":  # a threaded kernel of the parent, not the child's
    assert ctypes.CDLL(sys.argv[1]).team() == 3
else:
    expected = 3
    sort()
    expected = 1
assert in_child() == 0, "the forked child does not finish"
assert xp.threads.openmp_threads() == 3, "the fork changed the parent"
print("ok")
"""


@pytest.mark.skipif(sys.platform != "linux", reason="forks after libgomp ran")
@pytest.mark.parametrize("parent", ["same", "other"])
def test_a_forked_child_runs_kernels_the_parent_did_and_did_not_load(tmp_path, parent):
    if emulation_compiler() is None:
        pytest.skip("no C++ compiler")
    source, library = tmp_path / "team.c", tmp_path / "team.so"
    source.write_text(
        "#include <omp.h>\n"
        "int team(void) {\n"
        "    int size = 0;\n"
        "#pragma omp parallel\n"
        "#pragma omp single\n"
        "    size = omp_get_num_threads();\n"
        "    return size;\n"
        "}\n"
    )
    build = ["cc", "-fopenmp", "-shared", "-fPIC", str(source), "-o", str(library)]
    subprocess.run(build, check=True)
    env = os.environ | {"OMP_NUM_THREADS": "3", "CUNUMPY_OPENMP": "1"}
    result = subprocess.run(
        [sys.executable, "-c", FORK, str(library), parent],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.stdout.split() == ["ok"], result.stderr
