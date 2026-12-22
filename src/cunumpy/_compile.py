"""Compile the kernels of the installed packages ahead of their first call: ``cunumpy compile``.

A package with kernel folders (``<pkg>/kernels/<name>/``, built with
:class:`~cunumpy.kernels.KernelPackage`) registers the package that holds them
under the entry point group ``cunumpy.kernels`` in its ``pyproject.toml``::

    [project.entry-points."cunumpy.kernels"]
    my-sim = "my_sim.kernels"

``cunumpy compile`` then builds the C++, C, Fortran and Pyccel versions of every kernel of
every registered package (or of the packages named), so that no run or test
compiles them at its first call; ``--cuda`` also compiles the CUDA kernels.
"""

from __future__ import annotations

import argparse
import importlib
import sys
import time
from collections.abc import Callable, Sequence
from importlib.metadata import entry_points
from typing import TextIO

from cunumpy._dispatch import KernelCatalog
from cunumpy._pyccel_options import PyccelOptions

ENTRY_POINT_GROUP = "cunumpy.kernels"
"""The entry point group under which packages register their kernel folders."""


def registered_kernel_packages() -> dict[str, str]:
    """Return the packages registered under the ``cunumpy.kernels`` entry points.

    Returns
    -------
    dict of str to str
        For each registered name, the dotted name of the package that holds
        its kernel folders, sorted by name.
    """
    found = {point.name: point.value for point in entry_points(group=ENTRY_POINT_GROUP)}
    return dict(sorted(found.items()))


def _first_line(error: BaseException) -> str:
    """Return the error type and the first non-empty line of its message."""
    lines = [line.strip() for line in str(error).splitlines() if line.strip()]
    return f"{type(error).__name__}: {lines[0]}" if lines else type(error).__name__


def _describe(results: dict[str, BaseException | None]) -> tuple[bool, str]:
    """Return whether every build of one kernel worked, and its report."""
    if not results:
        return True, "nothing to compile"
    failed = {name: error for name, error in results.items() if error is not None}
    if not failed:
        return True, ", ".join(results)
    return False, "; ".join(
        f"{name}: {_first_line(error)}" for name, error in failed.items()
    )


def _pyccel_options(package: str) -> PyccelOptions | None:
    """Return the Pyccel options of a package's `KernelPackage`, if it has one.

    Raises
    ------
    ValueError
        If the options are invalid.
    """
    from cunumpy._kernel_package import KernelPackage

    module = importlib.import_module(package)
    for value in vars(module).values():
        if isinstance(value, KernelPackage):
            return value.cache.options()
    return None


def compile_packages(
    names: Sequence[str] | None = None,
    *,
    jobs: int | None = None,
    cuda: bool = False,
    out: TextIO | None = None,
) -> int:
    """Compile the kernels of the registered packages, one line per kernel.

    Parameters
    ----------
    names : sequence of str, optional
        Registered package names; all of them by default.
    jobs : int or None, optional
        Kernels compiled at a time; None uses the number of CPUs.
    cuda : bool, optional
        Also compile the CUDA kernels (needs CuPy and a GPU).
    out : file-like, optional
        Where the report goes; standard output by default.

    Returns
    -------
    int
        The exit status: 0 if every kernel compiled, 1 if one failed or a
        package did not import, 2 for an unknown package or ``cuda`` without a
        GPU.
    """
    out = sys.stdout if out is None else out
    registered = registered_kernel_packages()
    if names:
        unknown = [name for name in names if name not in registered]
        if unknown:
            known = ", ".join(registered) or "none"
            print(
                f"unknown kernel package(s): {', '.join(unknown)} (registered: {known})",
                file=out,
            )
            return 2
        selected = {name: registered[name] for name in names}
    else:
        selected = registered
    if not selected:
        print(
            f"no kernel packages registered (entry point group {ENTRY_POINT_GROUP!r})",
            file=out,
        )
        return 0
    if cuda:
        from cunumpy.xp import cupy_available

        if not cupy_available():
            print("--cuda needs CuPy and a GPU, and none is available", file=out)
            return 2

    failed = False
    for name, package in selected.items():
        start = time.perf_counter()
        try:
            catalog = KernelCatalog.from_kernel_folders(package)
        except Exception as error:  # noqa: BLE001 -- reported, the others go on
            print(
                f"FAILED {name}: cannot import {package}: {_first_line(error)}",
                file=out,
            )
            failed = True
            continue
        try:
            _pyccel_options(package)
        except ValueError as error:
            print(f"FAILED {name}: pyccel options: {error}", file=out)
            failed = True
            continue

        def report(
            kernel: str,
            results: dict[str, BaseException | None],
            name: str = name,
        ) -> None:
            nonlocal failed
            ok, text = _describe(results)
            failed |= not ok
            print(
                f"{'ok' if ok else 'FAILED':6} {name}.{kernel}: {text}",
                file=out,
                flush=True,
            )

        catalog.compile_host(jobs, on_result=report)
        if cuda:
            try:
                compiled = catalog.compile_all(jobs)
            except Exception as error:  # noqa: BLE001 -- reported, the others go on
                print(f"FAILED {name} (CUDA): {_first_line(error)}", file=out)
                failed = True
            else:
                print(f"ok     {name}: {len(compiled)} CUDA kernels", file=out)
        print(
            f"{name}: {len(catalog)} kernels in {time.perf_counter() - start:.1f} s",
            file=out,
            flush=True,
        )
    return 1 if failed else 0


def _has_host_builds(kernel: object) -> bool:
    """Whether a kernel has a compiled host version (without building it)."""
    from cunumpy._kernel import CompiledHostKernel, HostImplementations

    host = kernel.host_kernel.kernel  # type: ignore[attr-defined]
    if isinstance(host, HostImplementations):
        return bool(host.compiled_names)
    return isinstance(host, CompiledHostKernel)


def list_packages(out: TextIO | None = None) -> int:
    """Print the registered packages and their kernel counts.

    Parameters
    ----------
    out : file-like, optional
        Where the list goes; standard output by default.

    Returns
    -------
    int
        The exit status: 1 if a package did not import, else 0.
    """
    out = sys.stdout if out is None else out
    registered = registered_kernel_packages()
    if not registered:
        print(
            f"no kernel packages registered (entry point group {ENTRY_POINT_GROUP!r})",
            file=out,
        )
        return 0
    status = 0
    for name, package in registered.items():
        try:
            catalog = KernelCatalog.from_kernel_folders(package)
        except Exception as error:  # noqa: BLE001 -- reported, the others go on
            print(f"{name} ({package}): cannot import: {_first_line(error)}", file=out)
            status = 1
            continue
        compiled = sum(1 for kernel in catalog.values() if _has_host_builds(kernel))
        print(
            f"{name} ({package}): {len(catalog)} kernels, {compiled} with compiled host "
            f"versions, {len(catalog.with_cuda)} with CUDA",
            file=out,
        )
        try:
            options = _pyccel_options(package)
        except ValueError as error:
            print(f"  pyccel options: {error}", file=out)
            status = 1
            continue
        if options is not None:
            print(f"  {options.describe()}", file=out)
    return status


def add_compile_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the arguments of ``cunumpy compile`` to `parser` (also for other tools).

    Parameters
    ----------
    parser : argparse.ArgumentParser
        The parser of the command.
    """
    parser.add_argument(
        "packages",
        nargs="*",
        help="registered kernel packages to compile (default: all)",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="list the registered packages and their kernels, compile nothing",
    )
    parser.add_argument(
        "-j",
        "--jobs",
        type=int,
        default=None,
        help="kernels compiled at a time (default: the number of CPUs)",
    )
    parser.add_argument(
        "--cuda",
        action="store_true",
        help="also compile the CUDA kernels (needs CuPy and a GPU)",
    )


def run_compile(args: argparse.Namespace) -> int:
    """Run ``cunumpy compile`` with parsed arguments.

    Parameters
    ----------
    args : argparse.Namespace
        Arguments from :func:`add_compile_arguments`.

    Returns
    -------
    int
        The exit status.
    """
    if args.jobs is not None and args.jobs < 1:
        print(f"--jobs must be positive, got {args.jobs}", file=sys.stdout)
        return 2
    if args.list:
        return list_packages()
    return compile_packages(args.packages, jobs=args.jobs, cuda=args.cuda)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ``cunumpy`` command.

    Parameters
    ----------
    argv : sequence of str, optional
        The arguments; ``sys.argv[1:]`` by default.

    Returns
    -------
    int
        The exit status.
    """
    parser = argparse.ArgumentParser(prog="cunumpy")
    commands = parser.add_subparsers(dest="command", required=True)
    compile_parser = commands.add_parser(
        "compile",
        help="compile the kernels of the installed packages ahead of their first call",
        description=__doc__.split("\n\n")[0],
    )
    add_compile_arguments(compile_parser)
    handlers: dict[str, Callable[[argparse.Namespace], int]] = {"compile": run_compile}
    args = parser.parse_args(argv)
    return handlers[args.command](args)
