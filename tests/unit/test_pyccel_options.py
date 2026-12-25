"""Every ``pyccel compile`` option for the cached builds: parsed, passed on and keyed."""

import json
import shutil
import sys
import textwrap
from pathlib import Path

import pytest

import cunumpy as xp
from cunumpy import _pyccel_cache, _pyccel_options
from cunumpy._pyccel_options import PyccelOptions

needs_pyccel = pytest.mark.skipif(
    shutil.which("cc") is None, reason="no C compiler for the Pyccel builds"
)

SOURCE = '''\
def add_one(x: "float[:]") -> None:
    """x += 1."""
    for i in range(x.shape[0]):
        x[i] += 1.0
'''


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    """No Pyccel arguments from the environment of the test run."""
    for name in (
        "CUNUMPY_PYCCEL_ARGS",
        "OPTS_PYCCEL_ARGS",
        "OPTS_FLAGS",
        "PYCCEL_DEBUG_MODE",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPTS_OPENMP", "0")
    _pyccel_options._compiler_identity.cache_clear()


@pytest.fixture
def module(tmp_path, monkeypatch):
    """A module ``opts_kernel`` with one Pyccel kernel; its key needs Pyccel installed."""
    pytest.importorskip("pyccel")
    (tmp_path / "opts_kernel.py").write_text(SOURCE)
    monkeypatch.syspath_prepend(str(tmp_path))
    import importlib

    importlib.invalidate_caches()
    module = importlib.import_module("opts_kernel")
    yield module
    sys.modules.pop("opts_kernel", None)


@pytest.fixture
def config(tmp_path):
    """A JSON compiler configuration with the C compiler ``cc``."""
    path = tmp_path / "compiler.json"
    path.write_text(json.dumps({"c": {"exec": "cc", "mpi_exec": "mpicc"}}))
    return path


def _parse(*args, language="c"):
    return PyccelOptions.parse([("ARGS", list(args))], language=language)


def test_the_command_carries_every_option(config):
    options = _parse(
        "--language=c",
        "--compiler-config",
        str(config),
        "--flags=-O3",
        "--flags",
        "-march=native",
        "--wrapper-flags=-O2",
        "--debug",
        "--include",
        "/inc",
        "--libdir",
        "/lib",
        "--libs",
        "m",
        "blas",
        "--mpi",
        "--openmp",
        "-vv",
        "--developer-mode",
        "--conda-warnings",
        "off",
        "--time-execution",
    )
    assert options.command() == [
        "--language",
        "c",
        "--compiler-config",
        str(config),
        "--flags=-O3 -march=native",
        "--wrapper-flags=-O2",
        "--debug",
        "--include",
        "/inc",
        "--libdir",
        "/lib",
        "--libs",
        "m",
        "blas",
        "--mpi",
        "--openmp",
        "-vv",
        "--developer-mode",
        "--conda-warnings",
        "off",
        "--time-execution",
    ]
    family = _parse("--compiler-family", "intel", "--no-debug", "--language", "Fortran")
    assert family.command() == [
        "--language",
        "fortran",
        "--compiler-family",
        "intel",
        "--no-debug",
    ]


def test_the_defaults_are_c_and_nothing_else():
    assert _parse().command() == ["--language", "c"]
    assert PyccelOptions.parse([]).language == "c"


def test_the_config_contents_are_in_the_key(config, module, monkeypatch):
    cache = xp.kernels.PyccelCache("opts")
    monkeypatch.setenv("CUNUMPY_PYCCEL_ARGS", f"--compiler-config {config}")
    first = cache.build_key(module)
    config.write_text(json.dumps({"c": {"exec": "cc", "mpi_exec": "mpicc", "x": 1}}))
    assert cache.build_key(module) != first


def test_the_compiler_is_in_the_key(module, monkeypatch):
    cache = xp.kernels.PyccelCache("opts")
    monkeypatch.setattr(_pyccel_options, "compiler_identity", lambda options: "gcc 15")
    first = cache.build_key(module)
    monkeypatch.setattr(_pyccel_options, "compiler_identity", lambda options: "gcc 16")
    assert cache.build_key(module) != first


@pytest.mark.parametrize(
    "args",
    [
        ["--compiler-family", "LLVM"],
        ["--flags=-O1"],
        ["--wrapper-flags=-g"],
        ["--debug"],
        ["--include", "/inc"],
        ["--libdir", "/lib"],
        ["--libs", "m"],
        ["--mpi"],
        ["--openmp"],
        ["--language", "fortran"],
    ],
)
def test_each_build_option_changes_the_key(args, module, monkeypatch):
    monkeypatch.setattr(_pyccel_options, "compiler_identity", lambda options: "cc")
    cache = xp.kernels.PyccelCache("opts")
    plain = cache.build_key(module)
    monkeypatch.setenv("OPTS_PYCCEL_ARGS", " ".join(args))
    assert cache.build_key(module) != plain


def test_output_options_leave_the_key(module, monkeypatch):
    monkeypatch.setattr(_pyccel_options, "compiler_identity", lambda options: "cc")
    cache = xp.kernels.PyccelCache("opts")
    plain = cache.build_key(module)
    monkeypatch.setenv(
        "OPTS_PYCCEL_ARGS",
        "-vvv --developer-mode --conda-warnings verbose --time-execution",
    )
    assert cache.build_key(module) == plain


def test_pyccel_debug_mode_counts_without_a_flag(module, monkeypatch):
    monkeypatch.setattr(_pyccel_options, "compiler_identity", lambda options: "cc")
    cache = xp.kernels.PyccelCache("opts")
    plain = cache.build_key(module)
    monkeypatch.setenv("PYCCEL_DEBUG_MODE", "1")
    debug = cache.build_key(module)
    assert debug != plain
    monkeypatch.setenv("OPTS_PYCCEL_ARGS", "--no-debug")
    assert cache.build_key(module) == plain


def test_family_and_config_together_are_refused(config):
    with pytest.raises(
        ValueError, match="ARGS: --compiler-family and --compiler-config"
    ):
        _parse("--compiler-family", "GNU", "--compiler-config", str(config))


def test_a_later_source_replaces_the_compiler_choice(config):
    options = PyccelOptions.parse(
        [
            ("A", ["--compiler-family", "intel"]),
            ("B", ["--compiler-config", str(config)]),
        ]
    )
    assert (options.compiler_family, options.compiler_config) == (None, config)
    options = PyccelOptions.parse(
        [
            ("A", ["--compiler-config", str(config)]),
            ("B", ["--compiler-family", "LLVM"]),
        ]
    )
    assert (options.compiler_family, options.compiler_config) == ("LLVM", None)


@pytest.mark.parametrize(
    ("arg", "reason"),
    [
        ("-x", "stops before the build"),
        ("--semantic-only", "stops before the build"),
        ("-t", "stops before the build"),
        ("--output=/tmp/x", "the cache sets the output folder"),
        ("--export-compiler-config", "writes a file"),
    ],
)
def test_options_without_a_build_are_refused(arg, reason):
    with pytest.raises(
        ValueError, match=f"ARGS: {arg.split('=')[0]} is not supported.*{reason}"
    ):
        _parse(arg)


def test_python_is_not_a_cached_language():
    with pytest.raises(ValueError, match="--language python is not supported"):
        _parse("--language", "Python")


def test_unknown_options_and_values_name_the_source(tmp_path):
    with pytest.raises(ValueError, match="ARGS: unrecognized arguments: --fast"):
        _parse("--fast")
    with pytest.raises(ValueError, match="unknown compiler family 'gcc'"):
        _parse("--compiler-family", "gcc")
    with pytest.raises(ValueError, match="no compiler configuration"):
        _parse("--compiler-config", str(tmp_path / "missing.json"))


def test_the_package_then_global_then_package_variable(monkeypatch):
    monkeypatch.setenv("CUNUMPY_PYCCEL_ARGS", "--compiler-family intel --libs a")
    monkeypatch.setenv("OPTS_PYCCEL_ARGS", "--compiler-family LLVM --libs b")
    monkeypatch.setenv("OPTS_FLAGS", "-march=native")
    cache = xp.kernels.PyccelCache(
        "opts",
        pyccel_args=["--compiler-family", "nvidia", "--libs", "own", "--flags=-O3"],
    )
    options = cache.options()
    assert options.compiler_family == "LLVM"
    assert options.libs == ("own", "a", "b")
    assert options.flags == "-O3 -march=native"
    assert options.sources == (
        "pyccel_args of PyccelCache('opts', env_prefix='OPTS')",
        "CUNUMPY_PYCCEL_ARGS",
        "OPTS_PYCCEL_ARGS",
    )
    assert cache.args_env == "OPTS_PYCCEL_ARGS"


def test_openmp_from_the_switch_or_an_argument(monkeypatch):
    cache = xp.kernels.PyccelCache("opts")
    assert not cache.options().openmp
    monkeypatch.setenv("OPTS_OPENMP", "1")
    assert cache.options().openmp
    monkeypatch.setenv("OPTS_OPENMP", "0")
    monkeypatch.setenv("OPTS_PYCCEL_ARGS", "--openmp")
    assert cache.options().openmp


def test_the_kernel_package_passes_its_arguments():
    package = xp.kernels.KernelPackage("opts", pyccel_args=["--libs", "m"])
    assert package.cache.pyccel_args == ("--libs", "m")
    assert package.cache.options().libs == ("m",)


def test_the_compiler_comes_from_the_config(config):
    identity = _pyccel_options.compiler_identity(
        _parse("--compiler-config", str(config))
    )
    assert identity.startswith("cc: ")
    mpi = _pyccel_options.compiler_identity(
        _parse("--compiler-config", str(config), "--mpi")
    )
    assert mpi.startswith("mpicc: ")


def test_an_unknown_compiler(tmp_path):
    path = tmp_path / "missing_exec.json"
    path.write_text(json.dumps({"c": {"exec": "cunumpy-no-such-cc"}}))
    identity = _pyccel_options.compiler_identity(_parse("--compiler-config", str(path)))
    assert identity == "cunumpy-no-such-cc: unknown version"
    broken = tmp_path / "broken.json"
    broken.write_text(json.dumps({"fortran": {"exec": "gfortran"}}))
    assert _pyccel_options.compiler_identity(
        _parse("--compiler-config", str(broken))
    ).endswith(": unknown compiler")


def test_the_family_compiler_from_pyccel():
    pytest.importorskip("pyccel", reason="pyccel is not installed")
    identity = _pyccel_options.compiler_identity(_parse())
    assert identity.split(":")[0] in ("gcc", "GNU")


def test_describe(config):
    options = _parse("--compiler-config", str(config), "--libs", "m")
    text = options.describe()
    assert text.startswith(
        f"pyccel compile --language c --compiler-config {config} --libs m; "
    )
    assert "compiler cc: " in text


def test_args_from_env_splits_like_a_shell(monkeypatch):
    monkeypatch.setenv("OPTS_PYCCEL_ARGS", "--flags '-O3 -march=native' --libs m")
    assert _pyccel_options.args_from_env("OPTS_PYCCEL_ARGS") == [
        "--flags",
        "-O3 -march=native",
        "--libs",
        "m",
    ]
    assert _pyccel_options.args_from_env("CUNUMPY_NO_SUCH_VARIABLE") == []


def test_the_build_runs_pyccel_with_the_options(module, monkeypatch, tmp_path, config):
    seen = []

    def run(source, options, output, staging):
        seen.append(options)
        raise RuntimeError("stop")

    monkeypatch.setattr(_pyccel_cache.PyccelCache, "_run_pyccel", staticmethod(run))
    monkeypatch.setenv("OPTS_KERNEL_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv(
        "OPTS_PYCCEL_ARGS", f"--compiler-config {config} --wrapper-flags=-g"
    )
    cache = xp.kernels.PyccelCache("opts")
    with pytest.raises(RuntimeError, match="stop"):
        cache.compile(module)
    assert seen[0].compiler_config == config
    assert seen[0].wrapper_flags == "-g"
    with pytest.raises(RuntimeError, match="stop"):
        cache.compile(module, language="fortran")
    assert seen[1].language == "fortran"


@needs_pyccel
@pytest.mark.skipif(
    shutil.which("meson") is None or shutil.which("ninja") is None,
    reason="Pyccel builds its STC library with meson and ninja for a compiler configuration",
)
def test_a_real_build_with_a_compiler_config(module, monkeypatch, tmp_path):
    pytest.importorskip("pyccel", reason="pyccel is not installed")
    import subprocess

    exported = tmp_path / "gnu.json"
    subprocess.run(
        [*_pyccel_cache._pyccel_command(), "config", "export", str(exported)],
        check=True,
        cwd=tmp_path,
        capture_output=True,
    )
    monkeypatch.setenv("OPTS_KERNEL_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("OPTS_PYCCEL_ARGS", f"--compiler-config {exported}")
    compiled = xp.kernels.PyccelCache("opts").compile(module)
    x = xp.zeros(3)
    compiled.add_one(x)
    assert x.tolist() == [1.0, 1.0, 1.0]
    assert Path(compiled.__file__).parent.parent == tmp_path / "cache"


def test_the_list_shows_the_options(tmp_path, monkeypatch, capsys):
    from importlib.metadata import EntryPoint

    from cunumpy import _compile

    package = tmp_path / "opts_pkg" / "kernels"
    package.mkdir(parents=True)
    (tmp_path / "opts_pkg" / "__init__.py").write_text("")
    (package / "__init__.py").write_text(
        textwrap.dedent(
            """\
            import cunumpy as xp

            KERNEL_PACKAGE = xp.kernels.KernelPackage("opts", pyccel_args=["--libs", "m"])
            """
        )
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    import importlib

    importlib.invalidate_caches()
    monkeypatch.setattr(_pyccel_options, "compiler_identity", lambda options: "cc 1")
    point = EntryPoint("opts", "opts_pkg.kernels", _compile.ENTRY_POINT_GROUP)
    monkeypatch.setattr(_compile, "entry_points", lambda group: [point])
    try:
        assert _compile.list_packages() == 0
        out = capsys.readouterr().out
        assert "  pyccel compile --language c --libs m; compiler cc 1\n" in out
        monkeypatch.setenv("OPTS_PYCCEL_ARGS", "-x")
        assert _compile.list_packages() == 1
        assert (
            "  pyccel options: OPTS_PYCCEL_ARGS: -x is not supported"
            in capsys.readouterr().out
        )
        assert _compile.compile_packages() == 1
        assert (
            "FAILED opts: pyccel options: OPTS_PYCCEL_ARGS: -x"
            in capsys.readouterr().out
        )
    finally:
        for name in [name for name in sys.modules if name.startswith("opts_pkg")]:
            del sys.modules[name]
