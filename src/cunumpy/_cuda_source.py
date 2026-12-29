"""CUDA source files: the headers shipped with cunumpy, includes and kernel names."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable
from pathlib import Path

__all__ = [
    "cuda_include_dir",
    "cuda_kernel_names",
    "include_hash",
    "resolve_includes",
]

# Headers shipped with cunumpy: #include <cunumpy/array_view.cuh> etc.
_CUDA_INCLUDE_DIR = Path(__file__).resolve().parent / "cuda" / "include"
_ARRAY_VIEW_INCLUDE = '#include "cunumpy/array_view.cuh"'


def cuda_include_dir() -> str:
    """Return the directory of the CUDA headers shipped with cunumpy.

    :class:`~cunumpy.kernels.CudaKernel` always finds these headers:
    ``cunumpy/array_view.cuh`` (strided ``Array1D<T>`` to ``Array16D<T>``
    views), ``cunumpy/index.cuh`` (thread-index macros such as
    ``CUNUMPY_THREAD_1D(i, n)``), ``cunumpy/atomic.cuh`` (atomic adds),
    ``cunumpy/reduce.cuh`` and ``cunumpy/scan.cuh`` (warp and block
    reductions and prefix sums), ``cunumpy/random.cuh`` (Philox random
    numbers) and ``cunumpy/morton.cuh`` (Morton keys). See
    :doc:`/kernels/cuda-headers`.

    Returns
    -------
    str
        The directory, to pass as ``-I<dir>`` to other compilers.

    Examples
    --------
    >>> import os
    >>> os.path.isfile(os.path.join(xp.cuda.cuda_include_dir(), "cunumpy", "atomic.cuh"))
    True
    """
    return str(_CUDA_INCLUDE_DIR)


def _strip_comments(source: str) -> str:
    source = re.sub(r"/\*.*?\*/", " ", source, flags=re.DOTALL)
    return re.sub(r"//[^\n]*", " ", source)


# ``#include "name"``: quoted includes are the project's own headers. Angle
# bracket includes are system headers and are not tracked, except in the
# directories given as ``angle_dirs`` (cunumpy's shipped headers).
_INCLUDE = re.compile(
    r'^[ \t]*#[ \t]*include[ \t]*(?:"([^"\n]+)"|<([^>\n]+)>)',
    re.MULTILINE,
)


def _includes(source: str) -> list[tuple[str, bool]]:
    """Return ``(name, quoted)`` of every ``#include`` in `source`, in order."""
    return [
        (quoted or angle, bool(quoted))
        for quoted, angle in _INCLUDE.findall(_strip_comments(source))
    ]


def resolve_includes(
    source: str,
    include_dirs: Iterable[str | Path] = (),
    *,
    base_dir: str | Path | None = None,
    angle_dirs: Iterable[str | Path] = (),
) -> list[Path]:
    r"""Return the header files a CUDA source includes, recursively.

    Each ``#include "name"`` (comments ignored) is resolved like NVRTC does:
    in `base_dir`, then `include_dirs`, then `angle_dirs`; found headers are
    scanned in turn, relative to their own directory. ``#include <name>`` is
    ignored unless found in `angle_dirs`, and so are includes that cannot be
    found (NVRTC reports them at compile time).

    Parameters
    ----------
    source : str
        CUDA C source code.
    include_dirs : iterable of str or Path, optional
        Directories searched in order (the ``-I`` options).
    base_dir : str or Path, optional
        Directory of the file `source` was read from, searched first.
    angle_dirs : iterable of str or Path, optional
        Directories searched last, also for ``#include <name>``;
        :class:`~cunumpy.kernels.CudaKernel` passes
        :func:`~cunumpy.cuda.cuda_include_dir`.

    Returns
    -------
    list of Path
        The headers, each once, in depth-first order of first inclusion.
        Empty, without touching the file system, if there is nothing to track.

    Examples
    --------
    >>> source = '#include <cunumpy/index.cuh>\n#include <cstdio>'
    >>> [p.name for p in xp.cuda.resolve_includes(source, angle_dirs=[xp.cuda.cuda_include_dir()])]
    ['index.cuh']
    """
    angle = tuple(Path(d) for d in angle_dirs)
    dirs = tuple(Path(d) for d in include_dirs)
    dirs += tuple(d for d in angle if d not in dirs)
    found: list[Path] = []
    seen: set[Path] = set()

    def visit(code: str, directory: Path | None) -> None:
        for name, quoted in _includes(code):
            if quoted:
                candidates = [directory / name] if directory is not None else []
                candidates += [d / name for d in dirs]
            else:
                candidates = [d / name for d in angle]
            for candidate in candidates:
                if candidate.is_file():
                    path = candidate.resolve()
                    if path not in seen:
                        seen.add(path)
                        found.append(candidate)
                        visit(path.read_text(errors="replace"), path.parent)
                    break

    visit(source, None if base_dir is None else Path(base_dir))
    return found


def include_hash(paths: Iterable[str | Path]) -> str:
    """Return a short hex digest of the contents of files, in order.

    Only the contents count: moving a header keeps the hash, editing it
    changes it. Makes CuPy's kernel cache key depend on the included headers,
    see :meth:`CudaKernel.compile_options
    <cunumpy.kernels.CudaKernel.compile_options>`.

    Parameters
    ----------
    paths : iterable of str or Path
        Files to hash, e.g. from :func:`~cunumpy.cuda.resolve_includes`.

    Returns
    -------
    str
        The first 16 hex digits of the SHA-256 digest.

    Examples
    --------
    >>> import os
    >>> header = os.path.join(xp.cuda.cuda_include_dir(), "cunumpy", "index.cuh")
    >>> len(xp.cuda.include_hash([header]))
    16
    """
    digest = hashlib.sha256()
    for path in paths:
        content = Path(path).read_bytes()
        digest.update(len(content).to_bytes(8, "little"))
        digest.update(content)
    return digest.hexdigest()[:16]


_GLOBAL_FUNCTION = re.compile(r"__global__\s+void\s+([A-Za-z_]\w*)\s*\(")


def cuda_kernel_names(source: str) -> list[str]:
    """Return the names of the ``__global__`` functions in a CUDA source.

    Comments are ignored, templates included; a function declared more than
    once is listed once.

    Parameters
    ----------
    source : str
        CUDA C source code.

    Returns
    -------
    list of str
        The kernel names, in order of first appearance.

    Examples
    --------
    >>> source = '''
    ... extern "C" __global__ void scale(double* x) {}
    ... // __global__ void old(double* x) {}
    ... extern "C" __global__ void shift(double* x) {}'''
    >>> xp.cuda.cuda_kernel_names(source)
    ['scale', 'shift']
    """
    return list(dict.fromkeys(_GLOBAL_FUNCTION.findall(_strip_comments(source))))


CUDA_FILE_SUFFIXES = ("_cuda_c.cu", "_cuda.cu", ".cu")
"""File name suffixes stripped to find a kernel's name, longest first."""


def _kernel_name_from_file(file_name: str, source: str, suffix: str | None) -> str:
    """Return the kernel of a CUDA file named by its file name or its only kernel."""
    if suffix is not None:
        if not file_name.endswith(suffix):
            raise ValueError(
                f"{file_name} does not end with {suffix!r}; pass the kernel name",
            )
        return file_name[: -len(suffix)]
    names = cuda_kernel_names(source)
    stem = next(
        (file_name[: -len(s)] for s in CUDA_FILE_SUFFIXES if file_name.endswith(s)),
        None,
    )
    if stem in names:
        return stem
    if len(names) == 1:
        return names[0]
    found = ", ".join(names) if names else "none"
    raise ValueError(
        f"cannot tell the kernel of {file_name}: no __global__ function named "
        f"{stem!r}, and it defines {len(names)} ({found}); pass the kernel name",
    )
