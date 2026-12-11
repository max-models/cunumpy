"""The options of ``pyccel compile`` for the kernels :class:`~cunumpy.kernels.PyccelCache` builds.

The options come, in this order (a later one wins), from the package
(``PyccelCache(..., pyccel_args=[...])``), from ``CUNUMPY_PYCCEL_ARGS`` (every
package) and from ``<PREFIX>_PYCCEL_ARGS`` (one package); both variables hold
arguments as on the command line (``"--compiler-family intel --debug"``). The
options that change a build are part of the cache key, with the compiler and its
version.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import os
import shlex
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

GLOBAL_ARGS_ENV = "CUNUMPY_PYCCEL_ARGS"
"""The environment variable with Pyccel arguments for every package."""

LANGUAGES = ("c", "fortran")
"""The target languages a cached build can have (Pyccel's ``Python`` gives no extension)."""

COMPILER_FAMILIES = ("GNU", "intel", "PGI", "nvidia", "LLVM")
"""Pyccel's compiler families (``--compiler-family``)."""

_REFUSED = {
    "-x": "stops before the build",
    "--syntax-only": "stops before the build",
    "-e": "stops before the build",
    "--semantic-only": "stops before the build",
    "-t": "stops before the build",
    "--convert-only": "stops before the build",
    "--output": "the cache sets the output folder",
    "--export-compiler-config": "writes a file instead of building",
}


class _Parser(argparse.ArgumentParser):
    """An argument parser that raises instead of exiting."""

    def error(self, message: str) -> None:  # type: ignore[override]
        raise ValueError(message)


def _parser() -> _Parser:
    """Return a parser of the build options of ``pyccel compile`` (Pyccel 2.2)."""
    parser = _Parser(prog="pyccel compile", add_help=False, allow_abbrev=False)
    parser.add_argument("--language", type=str.lower)
    parser.add_argument("--compiler-family")
    parser.add_argument("--compiler-config")
    parser.add_argument("--flags", action="append", default=[])
    parser.add_argument("--wrapper-flags", action="append", default=[])
    parser.add_argument("--debug", action="store_true", default=None)
    parser.add_argument("--no-debug", dest="debug", action="store_false")
    parser.add_argument("--include", nargs="*", action="extend", default=[])
    parser.add_argument("--libdir", nargs="*", action="extend", default=[])
    parser.add_argument("--libs", nargs="*", action="extend", default=[])
    parser.add_argument("--mpi", action="store_true", default=None)
    parser.add_argument("--openmp", action="store_true", default=None)
    parser.add_argument("-v", "--verbose", action="count", default=0)
    parser.add_argument("--developer-mode", action="store_true", default=None)
    parser.add_argument("--conda-warnings", choices=("off", "basic", "verbose"))
    parser.add_argument("--time-execution", action="store_true", default=None)
    return parser


def _join_flag_values(args: Sequence[str]) -> list[str]:
    """Write ``--flags X`` as ``--flags=X``, so a value starting with ``-`` is not an option."""
    joined: list[str] = []
    args = list(args)
    i = 0
    while i < len(args):
        if args[i] in ("--flags", "--wrapper-flags") and i + 1 < len(args):
            joined.append(f"{args[i]}={args[i + 1]}")
            i += 2
        else:
            joined.append(args[i])
            i += 1
    return joined


def _file_digest(path: Path | None) -> str:
    """Return a digest of a file's contents, or ``"none"``."""
    if path is None:
        return "none"
    return hashlib.sha256(path.read_bytes()).hexdigest()[:20]


@dataclass(frozen=True)
class PyccelOptions:
    """The options of one ``pyccel compile`` call, besides the file and the output folder.

    Built by :meth:`parse` (``cache.options()`` for a
    :class:`~cunumpy.kernels.PyccelCache`).

    Attributes
    ----------
    language : str
        ``"c"`` or ``"fortran"``.
    compiler_family : str or None
        One of :data:`COMPILER_FAMILIES`; None for Pyccel's default (GNU).
    compiler_config : Path or None
        A JSON compiler configuration (``pyccel config export``); excludes
        `compiler_family`.
    flags : str
        Extra compiler flags of the module.
    wrapper_flags : str
        Extra compiler flags of its Python wrapper.
    debug : bool or None
        ``--debug`` / ``--no-debug``; None leaves it to ``PYCCEL_DEBUG_MODE``.
    include : tuple of str
        Extra include directories.
    libdir : tuple of str
        Extra library directories.
    libs : tuple of str
        Extra libraries.
    mpi : bool
        Build with MPI.
    openmp : bool
        Build with OpenMP.
    verbose : int
        Pyccel's verbosity (``-v``); not part of the key.
    developer_mode : bool
        Pyccel's internal messages; not part of the key.
    conda_warnings : str or None
        ``off``, ``basic`` or ``verbose``; not part of the key.
    time_execution : bool
        Pyccel's timings; not part of the key.
    sources : tuple of str
        Where the arguments came from (the variables), for messages.

    Examples
    --------
    >>> options = xp.kernels.PyccelOptions.parse([("ARGS", ["--libs", "m", "--debug"])])
    >>> options.command()
    ['--language', 'c', '--debug', '--libs', 'm']
    """

    language: str = "c"
    compiler_family: str | None = None
    compiler_config: Path | None = None
    flags: str = ""
    wrapper_flags: str = ""
    debug: bool | None = None
    include: tuple[str, ...] = ()
    libdir: tuple[str, ...] = ()
    libs: tuple[str, ...] = ()
    mpi: bool = False
    openmp: bool = False
    verbose: int = 0
    developer_mode: bool = False
    conda_warnings: str | None = None
    time_execution: bool = False
    sources: tuple[str, ...] = field(default=(), compare=False)

    @classmethod
    def parse(
        cls,
        groups: Sequence[tuple[str, Sequence[str]]],
        *,
        language: str = "c",
    ) -> PyccelOptions:
        """Parse groups of arguments, later groups overriding earlier ones.

        Parameters
        ----------
        groups : sequence of (str, sequence of str)
            Where the arguments come from (for the error messages) and the
            arguments.
        language : str, optional
            The language when no group sets one.

        Returns
        -------
        PyccelOptions
            The merged options.

        Raises
        ------
        ValueError
            For an unknown or refused option, both a compiler family and a
            configuration, a missing configuration file or an unknown language
            or family; the message names the source.
        """
        parser = _parser()
        values = vars(parser.parse_args([]))
        sources = []
        for source, args in groups:
            args = _join_flag_values(args)
            if not args:
                continue
            sources.append(source)
            for arg in args:
                name = arg.split("=", 1)[0]
                if name in _REFUSED:
                    raise ValueError(
                        f"{source}: {name} is not supported ({_REFUSED[name]})"
                    )
            try:
                group = vars(parser.parse_args(args))
            except ValueError as error:
                raise ValueError(f"{source}: {error}") from None
            if (
                group["compiler_family"] is not None
                and group["compiler_config"] is not None
            ):
                raise ValueError(
                    f"{source}: --compiler-family and --compiler-config exclude each other"
                )
            if group["compiler_family"] is not None:
                values["compiler_config"] = None
            if group["compiler_config"] is not None:
                values["compiler_family"] = None
            for key, value in group.items():
                if key in ("flags", "wrapper_flags", "include", "libdir", "libs"):
                    values[key] = [*values[key], *value]
                elif key == "verbose":
                    values[key] += value
                elif value is not None:
                    values[key] = value
        lang = values["language"] or language
        if lang not in LANGUAGES:
            raise ValueError(
                f"{', '.join(sources) or 'language'}: --language {lang} is not supported "
                f"(a cached build needs one of {', '.join(LANGUAGES)})"
            )
        family = values["compiler_family"]
        if family is not None and family not in COMPILER_FAMILIES:
            raise ValueError(
                f"{', '.join(sources)}: unknown compiler family {family!r} "
                f"(one of {', '.join(COMPILER_FAMILIES)})"
            )
        config = values["compiler_config"]
        if config is not None:
            config = Path(config).expanduser().absolute()
            if not config.is_file():
                raise ValueError(
                    f"{', '.join(sources)}: no compiler configuration {config}"
                )
        return cls(
            language=lang,
            compiler_family=family,
            compiler_config=config,
            flags=" ".join(" ".join(values["flags"]).split()),
            wrapper_flags=" ".join(" ".join(values["wrapper_flags"]).split()),
            debug=values["debug"],
            include=tuple(values["include"]),
            libdir=tuple(values["libdir"]),
            libs=tuple(values["libs"]),
            mpi=bool(values["mpi"]),
            openmp=bool(values["openmp"]),
            verbose=values["verbose"],
            developer_mode=bool(values["developer_mode"]),
            conda_warnings=values["conda_warnings"],
            time_execution=bool(values["time_execution"]),
            sources=tuple(sources),
        )

    def with_flags(self, flags: str) -> PyccelOptions:
        """Return the options with `flags` appended to :attr:`flags`.

        Parameters
        ----------
        flags : str
            Extra compiler flags.

        Returns
        -------
        PyccelOptions
            The new options.
        """
        return replace(self, flags=" ".join(f"{self.flags} {flags}".split()))

    def command(self) -> list[str]:
        """Return the ``pyccel compile`` arguments of these options.

        Returns
        -------
        list of str
            The options, without the file and ``--output``.
        """
        command = ["--language", self.language]
        if self.compiler_family is not None:
            command += ["--compiler-family", self.compiler_family]
        if self.compiler_config is not None:
            command += ["--compiler-config", str(self.compiler_config)]
        if self.flags:
            command.append(f"--flags={self.flags}")
        if self.wrapper_flags:
            command.append(f"--wrapper-flags={self.wrapper_flags}")
        if self.debug is not None:
            command.append("--debug" if self.debug else "--no-debug")
        for option, values in (
            ("--include", self.include),
            ("--libdir", self.libdir),
            ("--libs", self.libs),
        ):
            if values:
                command += [option, *values]
        if self.mpi:
            command.append("--mpi")
        if self.openmp:
            command.append("--openmp")
        if self.verbose:
            command.append("-" + "v" * self.verbose)
        if self.developer_mode:
            command.append("--developer-mode")
        if self.conda_warnings is not None:
            command += ["--conda-warnings", self.conda_warnings]
        if self.time_execution:
            command.append("--time-execution")
        return command

    def debug_mode(self) -> bool:
        """Whether the build has debug flags: ``--debug``, else ``PYCCEL_DEBUG_MODE``.

        Returns
        -------
        bool
            The debug setting Pyccel uses.
        """
        if self.debug is not None:
            return self.debug
        return os.environ.get("PYCCEL_DEBUG_MODE", "").lower() in (
            "1",
            "true",
            "yes",
            "on",
        )

    def key_parts(self) -> tuple[str, ...]:
        """Return the parts of the cache key: every option that changes the build.

        Returns
        -------
        tuple of str
            Language, compiler family, configuration contents, the compiler and
            its version, flags, wrapper flags, debug, include and library
            options, MPI and OpenMP; not the output options.
        """
        return (
            f"language={self.language}",
            f"family={self.compiler_family}",
            f"config={_file_digest(self.compiler_config)}",
            f"compiler={compiler_identity(self)}",
            f"flags={self.flags}",
            f"wrapper_flags={self.wrapper_flags}",
            f"debug={self.debug_mode()}",
            f"include={self.include}",
            f"libdir={self.libdir}",
            f"libs={self.libs}",
            f"mpi={self.mpi}",
            f"openmp={self.openmp}",
        )

    def describe(self) -> str:
        """Return the options and the compiler in one line, e.g. for ``cunumpy compile --list``.

        Returns
        -------
        str
            ``"pyccel compile --language c --openmp; compiler gcc (GCC) 15.2.0"``.
        """
        return f"pyccel compile {shlex.join(self.command())}; compiler {compiler_identity(self)}"


def args_from_env(name: str) -> list[str]:
    """Return the arguments in environment variable `name` (split as a shell would).

    Parameters
    ----------
    name : str
        The variable.

    Returns
    -------
    list of str
        The arguments; empty if the variable is unset or empty.
    """
    return shlex.split(os.environ.get(name, ""))


def _compiler_settings(family: str | None, config: str | None) -> dict:
    """Return Pyccel's compiler settings: the configuration file, or the family's export."""
    if config is not None:
        return json.loads(Path(config).read_text())
    from cunumpy._pyccel_cache import _pyccel_command

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "compiler.json"
        subprocess.run(
            [
                *_pyccel_command(),
                "config",
                "export",
                str(path),
                "--compiler-family",
                family or "GNU",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=60,
            cwd=folder,
        )
        return json.loads(path.read_text())


@functools.cache
def _compiler_identity(
    language: str,
    mpi: bool,
    family: str | None,
    config: str | None,
    digest: str,
) -> str:
    """Return :func:`compiler_identity`, cached (`digest`: an edited configuration is new)."""
    del digest
    try:
        settings = _compiler_settings(family, config)
        section = settings[language]
        executable = section["mpi_exec" if mpi else "exec"]
    except (OSError, KeyError, ValueError, subprocess.SubprocessError):
        return f"{family or config or 'GNU'}: unknown compiler"
    try:
        result = subprocess.run(
            [executable, "--version"],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return f"{executable}: unknown version"
    lines = [line.strip() for line in (result.stdout + result.stderr).splitlines()]
    first = next((line for line in lines if line), "")
    return f"{executable}: {first or 'unknown version'}"


def compiler_identity(options: PyccelOptions) -> str:
    """Return the compiler a build uses and the first line of its ``--version``.

    The executable comes from the JSON configuration, or from ``pyccel config
    export`` for the compiler family (GNU by default); with ``--mpi`` it is the
    MPI wrapper.

    Parameters
    ----------
    options : PyccelOptions
        The build options.

    Returns
    -------
    str
        ``"<executable>: <first line of --version>"``; ``"unknown version"``
        in place of the line if the compiler cannot be run.
    """
    digest = _file_digest(options.compiler_config)
    return _compiler_identity(
        options.language,
        options.mpi,
        options.compiler_family,
        str(options.compiler_config) if options.compiler_config else None,
        digest,
    )
