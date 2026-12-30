"""CUDA kernels (``cupy.RawKernel``) called like their NumPy/Pyccel counterparts.

:class:`~cunumpy.kernels.CudaKernel` parses the ``__global__`` signature once
and checks every call against it: argument count, array dtypes and
contiguity, structs, and scalars (cast to the declared C type, or raising
instead of reaching the kernel as a wrong value). Arrays are never copied to
the device. Argument objects (:class:`~cunumpy.arguments.CudaArguments`) are
flattened, C structs (:class:`~cunumpy.arguments.CudaStruct`) are passed by
value, and ``Array2D<T>`` parameters take strided CuPy arrays.
:class:`~cunumpy.kernels.CudaKernelVariants` caches generated kernels per
variant.

CuPy is imported only when a kernel is compiled, so kernels can be created and
signatures parsed without CuPy. See :doc:`/kernels/cuda-kernel`,
:doc:`/kernels/arguments` and :doc:`/kernels/debugging`.
"""

from __future__ import annotations

import math
import operator
import os
import threading
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import scope_profiler as sp

from cunumpy._cuda_checks import _checker, _current_device_id, _view_dtype
from cunumpy._cuda_launch import _device_arrays_in, _is_capturing, _LaunchConfig
from cunumpy._cuda_signature import (
    CudaParameter,
    _max_view_ndim,
    _template_arg,
    parse_cuda_signature,
)
from cunumpy._cuda_source import (
    _kernel_name_from_file,
    cuda_include_dir,
    cuda_kernel_names,
    include_hash,
    resolve_includes,
)
from cunumpy._cuda_structs import CudaStruct
from cunumpy._profile_tags import _PROFILE_TAGS
from cunumpy._transfers import _ACTIVE as _COUNTERS
from cunumpy._transfers import _record_sync

__all__ = [
    "DEBUG_OPTIONS",
    "BoundLaunch",
    "CudaKernel",
    "CudaKernelVariants",
]

# Runtime queries are setup work, never repeated for a prepared launch.
_DEVICE_LIMITS: dict[int, dict[str, Any]] = {}


def _current_device() -> int:
    import cupy as cp

    return cp.cuda.runtime.getDevice()


def _device_limits(device: int) -> dict[str, Any]:
    if device not in _DEVICE_LIMITS:
        import cupy as cp

        _DEVICE_LIMITS[device] = cp.cuda.runtime.getDeviceProperties(device)
    return _DEVICE_LIMITS[device]


#: Whether RawKernel needs structs passed by value as zero-dimensional arrays
#: (True) or takes their packed ``np.void`` scalars directly (False); None
#: until a launch with a struct. CuPy 14 takes the scalars, whose packing is
#: much faster than a structured array's argument.
_STRUCTS_AS_ARRAYS: bool | None = None


def _struct_arrays(values: tuple[Any, ...]) -> tuple[Any, ...]:
    """Return ``values`` with every packed struct as a zero-dimensional array."""
    return tuple(
        np.asarray(value) if isinstance(value, np.void) else value for value in values
    )


def _raw_launch(
    raw: Any,
    grid: Any,
    block: Any,
    values: tuple[Any, ...],
    shared_mem: int = 0,
) -> tuple[Any, ...]:
    """Launch ``raw``; return the argument tuple it takes (structs or their arrays)."""
    global _STRUCTS_AS_ARRAYS
    if _STRUCTS_AS_ARRAYS is True:
        values = _struct_arrays(values)
        raw(grid, block, values, shared_mem=shared_mem)
        return values
    if _STRUCTS_AS_ARRAYS is False:
        raw(grid, block, values, shared_mem=shared_mem)
        return values
    had_structs = any(isinstance(value, np.void) for value in values)
    try:
        raw(grid, block, values, shared_mem=shared_mem)
    except TypeError as error:
        if not had_structs or "Unsupported type" not in str(error):
            raise
        _STRUCTS_AS_ARRAYS = True
        values = _struct_arrays(values)
        raw(grid, block, values, shared_mem=shared_mem)
        return values
    if had_structs:
        _STRUCTS_AS_ARRAYS = False
    return values


def _build_fast_prepare(signature: tuple[CudaParameter, ...]):
    """Return a fast argument checker/packer for a signature of arrays and scalars.

    It inlines the common checks and packs array views into per-thread scratch
    zero-dimensional arrays (CuPy takes those like packed structs). Any argument
    that does not take the fast path returns None, so the caller falls back to
    the full `prepare_args` checkers and their diagnostics. Struct parameters
    keep the general path.
    """
    if any(
        p.struct is not None or (p.view_ndim is not None and p.dtype is None)
        for p in signature
    ):
        return None
    namespace: dict[str, Any] = {
        "_CAI": "__cuda_array_interface__",
        "_current_device_id": _current_device_id,
        "_local": threading.local(),
    }
    dtypes = []
    lines = [
        "def fast_prepare(args):",
        f"    if len(args) != {len(signature)}:",
        "        return None",
    ]
    array_seen = False
    for i, p in enumerate(signature):
        if p.view_ndim is not None:
            if not array_seen:
                lines.append("    cur = _current_device_id()")
                array_seen = True
            dtypes.append(_view_dtype(p.view_ndim, p.contiguous))
            lines.append(f"    v{i} = args[{i}]")
            lines.append(
                f"    if not (hasattr(type(v{i}), _CAI) or hasattr(v{i}, _CAI)):"
            )
            lines.append("        return None")
            if p.dtype is not None:
                namespace[f"_DT{i}"] = p.dtype
                lines.append(f"    if v{i}.dtype != _DT{i}:")
                lines.append("        return None")
            lines.append(f"    if v{i}.ndim != {p.view_ndim}:")
            lines.append("        return None")
            namespace[f"_IS{i}"] = p.dtype.itemsize
            lines.append(
                f"    d{i} = getattr(getattr(v{i}, 'device', None), 'id', None)"
            )
            lines.append(
                f"    if d{i} is not None and cur is not None and d{i} != cur:"
            )
            lines.append("        return None")
            if p.contiguous:
                lines.append(f"    fl{i} = getattr(v{i}, 'flags', None)")
                lines.append(f"    if fl{i} is not None and not fl{i}.c_contiguous:")
                lines.append("        return None")
                lines.append(f"    p{i} = scratch[{len(dtypes) - 1}]")
                lines.append(f'    p{i}["data"] = v{i}.data.ptr')
                lines.append(f'    p{i}["shape"] = v{i}.shape')
            else:
                lines.append(f"    st{i} = v{i}.strides")
                for axis in range(p.view_ndim):
                    lines.append(f"    if st{i}[{axis}] % _IS{i}:")
                    lines.append("        return None")
                lines.append(f"    p{i} = scratch[{len(dtypes) - 1}]")
                lines.append(f'    p{i}["data"] = v{i}.data.ptr')
                lines.append(f'    p{i}["shape"] = v{i}.shape')
                values = ", ".join(
                    f"st{i}[{axis}] // _IS{i}" for axis in range(p.view_ndim)
                )
                if p.view_ndim == 1:
                    values += ","
                lines.append(f'    p{i}["strides"] = ({values})')
            lines.append(f"    o{i} = p{i}.copy()[()]")
        elif p.pointer:
            if not array_seen:
                lines.append("    cur = _current_device_id()")
                array_seen = True
            lines.append(f"    v{i} = args[{i}]")
            lines.append(
                f"    if not (hasattr(type(v{i}), _CAI) or hasattr(v{i}, _CAI)):"
            )
            lines.append("        return None")
            if p.dtype is not None:
                namespace[f"_DT{i}"] = p.dtype
                lines.append(f"    if v{i}.dtype != _DT{i}:")
                lines.append("        return None")
            lines.append(
                f"    d{i} = getattr(getattr(v{i}, 'device', None), 'id', None)"
            )
            lines.append(
                f"    if d{i} is not None and cur is not None and d{i} != cur:"
            )
            lines.append("        return None")
            lines.append(f"    fl{i} = getattr(v{i}, 'flags', None)")
            lines.append(f"    if fl{i} is not None and not fl{i}.c_contiguous:")
            lines.append("        return None")
            lines.append(f"    o{i} = v{i}")
        else:
            namespace[f"_c{i}"] = _checker(p, i)
            lines.append("    try:")
            lines.append(f"        o{i} = _c{i}(args[{i}])")
            lines.append("    except Exception:")
            lines.append("        return None")
    if dtypes:
        namespace["_dtypes"] = tuple(dtypes)
        lines[3:3] = [
            '    scratch = getattr(_local, "s", None)',
            "    if scratch is None:",
            "        scratch = tuple(np.zeros((), dtype=d) for d in _dtypes)",
            "        _local.s = scratch",
        ]
    if signature:
        returned = ", ".join(f"o{i}" for i in range(len(signature))) + ","
    else:
        returned = ""
    lines.append(f"    return ({returned})")
    namespace["np"] = np
    exec("\n".join(lines), namespace)  # noqa: S102
    return namespace["fast_prepare"]


@dataclass
class _CompiledKernel:
    raw: Any
    limits: dict[str, Any]
    attributes: dict[str, int]
    dynamic_shared: int
    last_validated: Any = None


DEBUG_OPTIONS = ("-lineinfo", "-DCUNUMPY_BOUNDS_CHECK")
"""NVRTC options added in debug mode: line information for
``compute-sanitizer``/``nsys`` and bounds checks in the array views
(no ``-G``: NVRTC does not support it).
"""


def _compile_in_threads(
    compilers: Mapping[Hashable, Callable[[], Any]],
    jobs: int | None,
) -> list[Hashable]:
    """Run the `compilers` `jobs` at a time; raise the first error after all ran."""
    if jobs is None:
        jobs = os.cpu_count() or 1
    if jobs < 1:
        raise ValueError(f"jobs must be positive or None, got {jobs}")
    if jobs == 1 or len(compilers) <= 1:
        for compile in compilers.values():
            compile()
        return list(compilers)

    from cunumpy.xp import cupy_available

    device = _current_device() if cupy_available() else None

    def on_device(compiler: Callable[[], Any]) -> Any:
        if device is None:
            return compiler()
        import cupy as cp

        with cp.cuda.Device(device):
            return compiler()

    with ThreadPoolExecutor(max_workers=min(jobs, len(compilers))) as pool:
        futures = {
            name: pool.submit(on_device, compile) for name, compile in compilers.items()
        }
    compiled, error = [], None
    for name, future in futures.items():
        exc = future.exception()
        if exc is None:
            compiled.append(name)
        elif error is None:
            error = exc
    if error is not None:
        raise error
    return compiled


class CudaKernel(_LaunchConfig):
    """A CUDA C kernel, compiled with NVRTC through CuPy.

    The ``__global__`` signature is parsed at construction (no GPU needed)
    and every call is checked against it: arrays must be C-contiguous CuPy
    arrays of the declared dtype (never copied), scalars are cast to the
    declared C type or raise, argument objects with ``__cuda_args__()`` are
    flattened. The kernel is compiled on the first call (or by
    :meth:`compile`) and cached per device, also on disk by CuPy. See
    :doc:`/kernels/cuda-kernel`.

    Parameters
    ----------
    source : str
        CUDA C source with the ``__global__`` function `name` (``extern "C"``
        unless it is a template).
    name : str
        Name of the kernel function.
    block_size : int or sequence of int, optional
        Threads per block, 1 to 3 dimensions, at most 1024 in total; 128 by
        default.
    options : sequence of str, optional
        Additional NVRTC options, e.g. ``("-std=c++17",)``.
    include_dirs : sequence of str or Path, optional
        Directories for ``#include`` (``-I<dir>``). cunumpy's own headers
        (:func:`~cunumpy.cuda.cuda_include_dir`) are always found.
    source_dir : str or Path, optional
        Directory the source was read from, searched first for
        ``#include "..."`` (set by :meth:`from_file`).
    structs : iterable of CudaStruct, optional
        Struct types the kernel takes by value.
    template_args : sequence, optional
        Template arguments if `name` is a function template, e.g.
        ``(np.float64, 3)`` for ``name<double, 3>``.
    check_signature : bool, optional
        Check and cast every call against the signature (default). False
        launches with the arguments as they are, like ``cupy.RawKernel``.
    debug : bool, optional
        Debug mode: compile with :data:`~cunumpy.cuda.DEBUG_OPTIONS` and
        synchronize after every launch, raising a ``RuntimeError`` naming
        this kernel. None (default) follows
        :func:`~cunumpy.cuda.set_cuda_debug` at every launch. See
        :doc:`/kernels/debugging`.
    n_threads_from : {"auto", "first_array", "last_axis"}, callable or None, optional
        Launch size when a call gives neither `n_threads` nor `grid`. "auto"
        (default): the leading axes of the first array argument (also inside
        argument objects), one per block dimension; "first_array": its first
        axis; "last_axis": its last axis (component-major ``(ncomp, N)``); a
        callable of the argument tuple, e.g. ``lambda args: args[0].size``;
        None: no inference. Settable later as :attr:`n_threads_from`.
    check_finite : bool, optional
        After every launch, synchronize and raise ``RuntimeError`` if a
        floating-point or complex array argument (struct fields included)
        holds NaN or inf. Costs a pass over the arrays: for debugging only.

    Raises
    ------
    ValueError
        If the signature cannot be parsed (e.g. macros in the parameter
        list) while `check_signature` is set, or `block_size` is invalid.

    Notes
    -----
    CuPy's disk cache is keyed on the source and options, not on included
    files. :meth:`compile_options` therefore adds a define with the hash of
    the :attr:`included_headers`, so editing a header (also one of cunumpy's)
    recompiles the kernel.

    Examples
    --------
    >>> axpy = xp.kernels.CudaKernel(r'''
    ... extern "C" __global__
    ... void axpy(double a, const double* x, double* y, int n) {
    ...     int i = blockDim.x * blockIdx.x + threadIdx.x;
    ...     if (i < n) y[i] += a * x[i];
    ... }''', "axpy")
    >>> axpy.launch_shape(1000)
    ((8,), (128,))
    >>> axpy(2.0, x, y, x.size, n_threads=x.size)  # doctest: +SKIP
    """

    def __init__(
        self,
        source: str,
        name: str,
        *,
        block_size: int | Sequence[int] = 128,
        options: Sequence[str] = (),
        include_dirs: Sequence[str | Path] = (),
        source_dir: str | Path | None = None,
        structs: Iterable[CudaStruct] = (),
        template_args: Sequence[Any] | None = None,
        check_signature: bool = True,
        debug: bool | None = None,
        n_threads_from: Callable[[tuple[Any, ...]], Any] | str | None = "auto",
        check_finite: bool = False,
    ) -> None:
        self._init_launch(block_size, n_threads_from, debug)
        self._check_finite = bool(check_finite)
        self._source = source
        self._name = name
        self._include_dirs = tuple(Path(d) for d in include_dirs)
        self._source_dir = None if source_dir is None else Path(source_dir)
        self._options = tuple(options) + tuple(f"-I{d}" for d in self._include_dirs)
        self._structs = tuple(structs)
        self._template_args = None if template_args is None else tuple(template_args)
        self._signature = (
            parse_cuda_signature(
                source,
                name,
                structs=self._structs,
                template_args=self._template_args,
            )
            if check_signature
            else None
        )
        # one checker per parameter, built once so that calls stay cheap
        self._checkers = (
            None
            if self._signature is None
            else [_checker(p, i) for i, p in enumerate(self._signature)]
        )
        self._fast_prepare = (
            None if self._signature is None else _build_fast_prepare(self._signature)
        )
        self._scan_devices = self._signature is None or any(
            p.struct is not None for p in self._signature
        )
        self._compiled: dict[int, _CompiledKernel] = {}

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        name: str | None = None,
        *,
        suffix: str | None = None,
        **kwargs: Any,
    ) -> CudaKernel:
        """Create a kernel from a CUDA source file.

        Without `name` the kernel is found from the file: the file name without
        its suffix (``_cuda_c.cu``, ``_cuda.cu`` or ``.cu``: ``axpy_cuda.cu``,
        ``axpy_cuda_c.cu`` and ``axpy.cu`` give ``axpy``) if the file defines a
        ``__global__`` function of that name, else the file's only
        ``__global__`` function, whatever the file is called.

        Parameters
        ----------
        path : str or Path
            Path of the CUDA source file.
        name : str, optional
            Name of the kernel function; by default found from the file.
        suffix : str, optional
            Strip exactly this file name suffix to get the default name, and
            raise if the file name does not end with it.
        **kwargs
            Passed on to :class:`CudaKernel`. The file's directory is added
            to `include_dirs` and is the `source_dir`.

        Returns
        -------
        CudaKernel
            The kernel.

        Raises
        ------
        ValueError
            If `name` is not given and the kernel cannot be found: the file
            does not end in `suffix`, or neither its name nor a single
            ``__global__`` function names it.

        Examples
        --------
        >>> push = xp.kernels.CudaKernel.from_file("push/push_cuda.cu")  # doctest: +SKIP
        """
        path = Path(path)
        source = path.read_text()
        if name is None:
            name = _kernel_name_from_file(path.name, source, suffix)
        include_dirs = (path.parent, *kwargs.pop("include_dirs", ()))
        kwargs.setdefault("source_dir", path.parent)
        return cls(source, name, include_dirs=include_dirs, **kwargs)

    @classmethod
    def all_from_file(cls, path: str | Path, **kwargs: Any) -> dict[str, CudaKernel]:
        """Create one kernel per ``__global__`` function of a file.

        The kernels share the source and options, so CuPy compiles the file
        once.

        Parameters
        ----------
        path : str or Path
            Path of the CUDA source file.
        **kwargs
            Passed on to :class:`CudaKernel` for every kernel. The file's
            directory is added to `include_dirs`.

        Returns
        -------
        dict of str to CudaKernel
            The kernels by name, in source order (see
            :func:`~cunumpy.cuda.cuda_kernel_names`).

        Raises
        ------
        ValueError
            If the file defines no ``__global__`` function.

        Examples
        --------
        >>> kernels = xp.kernels.CudaKernel.all_from_file("small_kernels.cu")  # doctest: +SKIP
        >>> kernels["scale"](x, 2.0, x.size)  # doctest: +SKIP
        """
        path = Path(path)
        source = path.read_text()
        names = cuda_kernel_names(source)
        if not names:
            raise ValueError(f"no __global__ function found in {path}")
        include_dirs = (path.parent, *kwargs.pop("include_dirs", ()))
        return {
            name: cls(source, name, include_dirs=include_dirs, **kwargs)
            for name in names
        }

    @property
    def name(self) -> str:
        """Name of the kernel function."""
        return self._name

    @property
    def expression(self) -> str:
        """The compiled function: `name`, or its instantiation such as ``"scale<double, 3>"``."""
        if self._template_args is None:
            return self._name
        args = ", ".join(_template_arg(a) for a in self._template_args)
        return f"{self._name}<{args}>"

    @property
    def source(self) -> str:
        """CUDA C source code."""
        return self._source

    @property
    def options(self) -> tuple[str, ...]:
        """NVRTC options as given, with ``-I`` for `include_dirs` (see :meth:`compile_options`)."""
        return self._options

    @property
    def include_dirs(self) -> tuple[Path, ...]:
        """The directories searched for ``#include`` files."""
        return self._include_dirs

    @property
    def source_dir(self) -> Path | None:
        """Directory the source was read from, if known."""
        return self._source_dir

    @property
    def included_headers(self) -> tuple[Path, ...]:
        """The header files the source includes, resolved at every access (see :func:`~cunumpy.cuda.resolve_includes`)."""
        return tuple(
            resolve_includes(
                self._source,
                self._include_dirs,
                base_dir=self._source_dir,
                angle_dirs=(cuda_include_dir(),),
            ),
        )

    def compile_options(self) -> tuple[str, ...]:
        """Return the compiler options a compilation now would use.

        These are :attr:`options`, ``-I`` for cunumpy's header directory,
        :data:`~cunumpy.cuda.DEBUG_OPTIONS` if :meth:`debug_active` (minus
        ``-lineinfo`` on a HIP/ROCm build, an NVRTC-only flag HIPRTC does not
        accept), and, if the source includes headers,
        ``-DCUNUMPY_INCLUDE_HASH=0x<hash>`` of their contents
        (:func:`~cunumpy.cuda.include_hash`). CuPy keys its kernel cache on
        the options, so a changed header means a recompile.

        Returns
        -------
        tuple of str
            The options.
        """
        options = self._options
        # cunumpy's own headers (<cunumpy/atomic.cuh>, ...) are always found
        cunumpy_include = f"-I{cuda_include_dir()}"
        if cunumpy_include not in options:
            options += (cunumpy_include,)
        if self.debug_active():
            from cunumpy._device import is_hip

            debug_options = DEBUG_OPTIONS
            if is_hip():
                debug_options = tuple(o for o in debug_options if o != "-lineinfo")
            options += tuple(o for o in debug_options if o not in options)
        headers = self.included_headers
        if headers:
            options += (f"-DCUNUMPY_INCLUDE_HASH=0x{include_hash(headers)}",)
        return options

    @property
    def structs(self) -> tuple[CudaStruct, ...]:
        """Struct types passed to the kernel by value."""
        return self._structs

    @property
    def check_finite(self) -> bool:
        """Whether every launch synchronizes and raises on NaN or inf in its float arrays (debugging; settable)."""
        return self._check_finite

    @check_finite.setter
    def check_finite(self, value: bool) -> None:
        self._check_finite = bool(value)

    @property
    def template_args(self) -> tuple[Any, ...] | None:
        """Template arguments, or None if the kernel is not a template."""
        return self._template_args

    @property
    def signature(self) -> tuple[CudaParameter, ...] | None:
        """The parsed kernel parameters, or None if calls are not checked."""
        return self._signature

    @property
    def is_compiled(self) -> bool:
        """Whether compilation succeeded on the current CUDA device."""
        return bool(self._compiled) and _current_device() in self._compiled

    def compile(self, *, log_stream: Any = None) -> Any:
        """Compile the kernel on the current device now, instead of at the first call.

        Compiled once per device and cached (also on disk by CuPy) with the
        :meth:`compile_options` of now: a kernel compiled before debug mode
        was enabled keeps its options (see :meth:`recompile`). A failed
        compilation can be retried.

        Parameters
        ----------
        log_stream : file-like, optional
            Writable file object that receives the compiler output.

        Returns
        -------
        cupy.RawKernel
            The compiled kernel.

        Raises
        ------
        RuntimeError
            If CuPy or a GPU is not available.
        NotImplementedError
            If the source includes ``cunumpy/reduce.cuh`` or
            ``cunumpy/scan.cuh`` and the active CuPy build targets HIP/ROCm:
            their warp-level shuffles assume a 32-lane warp and CUDA's
            ``_sync`` intrinsics, neither of which hold on AMD wavefronts
            (commonly 64 lanes on CDNA GPUs), so compiling them as-is would
            silently reduce or scan the wrong set of threads. Also raised, on
            a HIP/ROCm build, for a kernel using an ``Array5D``/``CArray5D``
            view or higher: launching one reliably corrupts the device there
            (observed as ``hipErrorIllegalState`` on a later launch), even for
            an in-bounds access; ``Array1D`` to ``Array4D`` are unaffected.
            Not yet root-caused (looks like a HIP code-generation or
            by-value-struct-argument issue in the generic, variadic-template
            ``ArrayView<T, N>`` that implements dimensions 5 and up, see
            ``cunumpy/array_view.cuh``). Also raised, on a HIP/ROCm build,
            for a kernel that includes ``cunumpy/array_view.cuh`` and
            compiles with ``-DCUNUMPY_BOUNDS_CHECK`` (directly or via debug
            mode): merely compiling the resulting ``printf()`` and trap
            reliably corrupts the device on any launch of that kernel, even
            one that never takes an out-of-bounds index; also not yet
            root-caused.
        """
        from cunumpy.xp import cupy_available

        if not cupy_available():
            raise RuntimeError(
                f"cannot compile CUDA kernel {self.expression!r}: "
                "CuPy is not installed or no GPU is available",
            )
        import cupy as cp

        from cunumpy._device import is_hip

        device = _current_device()
        if device not in self._compiled:
            if is_hip():
                unported = {"reduce.cuh", "scan.cuh"} & {
                    h.name for h in self.included_headers
                }
                if unported:
                    names = ", ".join(sorted(f"cunumpy/{n}" for n in unported))
                    raise NotImplementedError(
                        f"CUDA kernel {self.expression!r} includes {names}, which are "
                        "not yet ported to HIP/ROCm: their warp-level shuffles assume "
                        "a 32-lane warp and CUDA's `_sync` intrinsics, neither of "
                        "which hold on AMD wavefronts (commonly 64 lanes on CDNA "
                        "GPUs). Compiling them as-is would silently reduce/scan the "
                        "wrong set of threads rather than fail loudly.",
                    )
                if self._signature is not None:
                    max_view = _max_view_ndim(self._signature)
                    if max_view >= 5:
                        raise NotImplementedError(
                            f"CUDA kernel {self.expression!r} uses an "
                            f"Array{max_view}D/CArray{max_view}D view: on this "
                            "HIP/ROCm build, launching a kernel with a 5+ "
                            "dimensional array view reliably corrupts the device "
                            "(hipErrorIllegalState on a later launch), even for an "
                            "in-bounds access. Array1D to Array4D are unaffected; "
                            "this is not yet root-caused (likely a HIP code "
                            "generation or by-value struct argument issue in the "
                            "generic ArrayView<T, N> template, not something "
                            "cunumpy can safely paper over).",
                        )
            options = self.compile_options()
            if (
                is_hip()
                and "-DCUNUMPY_BOUNDS_CHECK" in options
                and "array_view.cuh" in {h.name for h in self.included_headers}
            ):
                raise NotImplementedError(
                    f"CUDA kernel {self.expression!r} includes cunumpy/array_view.cuh "
                    "and compiles with -DCUNUMPY_BOUNDS_CHECK (directly, or via debug "
                    "mode) on this HIP/ROCm build: merely compiling the resulting "
                    "printf() + trap in its bounds check reliably corrupts the "
                    "device on any launch of that kernel, even one that never takes "
                    "an out-of-bounds index. Not yet root-caused (a HIP "
                    "device-printf or trap-instruction issue is suspected); compile "
                    "without CUNUMPY_BOUNDS_CHECK (and without debug mode, which adds "
                    "it) for a kernel using array views on this build.",
                )
            with sp.region("cunumpy.CudaKernel.compile", tags=_PROFILE_TAGS):
                if self._template_args is None:
                    raw = cp.RawKernel(
                        self._source,
                        self._name,
                        options=options,
                    )
                    raw.compile(log_stream=log_stream)
                else:
                    module = cp.RawModule(
                        code=self._source,
                        options=options,
                        name_expressions=[self.expression],
                    )
                    module.compile(log_stream=log_stream)
                    raw = module.get_function(self.expression)
            limits = _device_limits(device)
            attributes = dict(raw.attributes)
            static = max(0, attributes.get("shared_size_bytes", 0))
            dynamic = attributes.get("max_dynamic_shared_size_bytes", -1)
            if dynamic < 0:
                dynamic = max(0, int(limits["sharedMemPerBlock"]) - static)
            dynamic = min(dynamic, max(0, int(limits["sharedMemPerBlock"]) - static))
            # Do not publish failed compilation or incomplete setup as compiled.
            self._compiled[device] = _CompiledKernel(raw, limits, attributes, dynamic)
        return self._compiled[device].raw

    def recompile(self, *, log_stream: Any = None) -> Any:
        """Recompile on the current device with the current headers and options.

        Other devices keep their kernels; in-flight launches must finish first.

        Parameters
        ----------
        log_stream : file-like, optional
            Writable file object that receives the compiler output.

        Returns
        -------
        cupy.RawKernel
            The compiled kernel.
        """
        from cunumpy.xp import cupy_available

        if cupy_available():
            self._compiled.pop(_current_device(), None)
        return self.compile(log_stream=log_stream)

    def prepare_args(self, *args: Any) -> tuple[Any, ...]:
        """Return the arguments as passed to ``cupy.RawKernel``: flattened and checked.

        Argument objects with ``__cuda_args__()`` are flattened. With a
        checked signature, the argument count, every array's dtype and
        contiguity, structs and scalars are checked, scalars are cast to the
        declared C types and arrays for view parameters (``Array2D<double>``)
        are packed into pointer, shape and strides.

        Parameters
        ----------
        *args
            The kernel arguments.

        Returns
        -------
        tuple
            The values to launch with.

        Raises
        ------
        TypeError
            If the argument count is wrong, an array is a host array, has the
            wrong dtype, contiguity or ndim, a struct value is of another
            struct, or a scalar has an incompatible type.
        OverflowError
            If an integer is out of range of the declared type.

        Examples
        --------
        >>> scale = xp.kernels.CudaKernel(
        ...     'extern "C" __global__ void scale(double a, int n) {}', "scale")
        >>> scale.prepare_args(2, 10)
        (np.float64(2.0), np.int32(10))
        """
        values: list[Any] = []
        for arg in args:
            cuda_args = getattr(arg, "__cuda_args__", None)
            if cuda_args is not None:
                values.extend(cuda_args())
            else:
                values.append(arg)
        if self._signature is None:
            return tuple(values)

        if len(values) != len(self._signature):
            raise TypeError(
                f"{self._name}() takes {len(self._signature)} arguments after "
                f"flattening argument objects, got {len(values)}",
            )
        return tuple([check(v) for check, v in zip(self._checkers, values)])

    def _validate_launch(
        self,
        state: _CompiledKernel,
        device: int,
        grid: tuple[int, ...],
        block: tuple[int, ...],
        shared_mem: int,
    ) -> None:
        key = (device, grid, block, shared_mem)
        if state.last_validated == key:
            return
        limits, attributes = state.limits, state.attributes
        name = limits.get("name", "unknown")
        if isinstance(name, bytes):
            name = name.decode(errors="replace")
        context = f"kernel {self.expression!r} on CUDA device {device} ({name})"
        for label, shape, maximum in (
            ("block", block, limits["maxThreadsDim"]),
            ("grid", grid, limits["maxGridSize"]),
        ):
            for axis, (requested, limit) in enumerate(zip(shape, maximum)):
                if requested > limit:
                    raise ValueError(
                        f"{context}: {label}[{axis}]={requested} exceeds the {limit} limit",
                    )
        threads_limit = int(limits["maxThreadsPerBlock"])
        kernel_limit = attributes.get("max_threads_per_block", -1)
        if kernel_limit > 0:
            threads_limit = min(threads_limit, kernel_limit)
        if math.prod(block) > threads_limit:
            raise ValueError(
                f"{context}: block {block} has {math.prod(block)} threads, "
                f"exceeding the {threads_limit} device/kernel limit",
            )
        static = max(0, attributes.get("shared_size_bytes", 0))
        maximum_shared = max(
            int(limits["sharedMemPerBlock"]),
            int(limits.get("sharedMemPerBlockOptin", 0)),
        )
        if shared_mem + static > maximum_shared:
            raise ValueError(
                f"{context}: static shared memory {static} + shared_mem={shared_mem} "
                f"exceeds the {maximum_shared} bytes a block may use on this device",
            )
        if shared_mem > state.dynamic_shared:
            state.raw.max_dynamic_shared_size_bytes = shared_mem
            state.dynamic_shared = shared_mem
        state.last_validated = key

    def _check_finite_arrays(self, args: tuple[Any, ...]) -> None:
        """Raise if a floating-point array among `args` holds NaN or inf."""
        import cupy as cp

        for label, array in _device_arrays_in(args):
            kind = getattr(array.dtype, "kind", "")
            if kind not in "fc":
                continue
            if not bool(cp.isfinite(array).all()):
                raise RuntimeError(
                    f"kernel {self.expression!r} left a NaN or inf in {label} "
                    f"(dtype {array.dtype}, shape {tuple(array.shape)})",
                )

    def _synchronize_after_launch(
        self,
        stream: Any,
        grid: tuple[int, ...],
        block: tuple[int, ...],
    ) -> None:
        """Wait for the launch and re-raise a CUDA error naming this kernel (not while graph-capturing)."""
        if stream is None:
            import cupy as cp

            stream = cp.cuda.get_current_stream()
        if _is_capturing(stream):
            return
        if _COUNTERS:
            _record_sync(f"debug synchronization after kernel {self.expression!r}")
        try:
            stream.synchronize()
        except Exception as error:
            import cupy as cp

            if not isinstance(
                error,
                (cp.cuda.runtime.CUDARuntimeError, cp.cuda.driver.CUDADriverError),
            ):
                raise
            raise RuntimeError(
                f"CUDA error after launching kernel {self.expression!r} with "
                f"grid {grid} and block {block}: {error}",
            ) from error

    def _prepare_launch(
        self,
        args: tuple[Any, ...],
        n_threads: int | Sequence[int] | None,
        grid: int | Sequence[int] | None,
        block: int | Sequence[int] | None,
        shared_mem: int,
    ) -> tuple[Any, int, tuple[int, ...], tuple[int, ...], tuple[Any, ...], int] | None:
        """Check and pack a launch; None for an empty grid (nothing to launch)."""
        grid_shape, block_shape = self.launch_shape(
            n_threads, grid=grid, block=block, args=args
        )
        shared_mem = operator.index(shared_mem)
        if shared_mem < 0:
            raise ValueError(f"shared_mem must be non-negative, got {shared_mem}")
        values = None
        if self._fast_prepare is not None and "prepare_args" not in self.__dict__:
            values = self._fast_prepare(args)
        if values is None:
            values = self.prepare_args(*args)
        if 0 in grid_shape:
            return None

        kernel = self.compile()
        device = _current_device()
        state = self._compiled[device]
        self._validate_launch(state, device, grid_shape, block_shape, shared_mem)
        if self._scan_devices:
            for label, array in _device_arrays_in(args):
                array_device = getattr(getattr(array, "device", None), "id", None)
                if array_device is not None and array_device != device:
                    raise ValueError(
                        f"kernel {self.expression!r} on CUDA device {device}: "
                        f"{label} belongs to CUDA device {array_device}",
                    )
        return kernel, device, grid_shape, block_shape, values, shared_mem

    def _check_stream(self, stream: Any, device: int) -> None:
        if stream is not None and getattr(stream, "device_id", device) not in (
            device,
            -1,
        ):
            raise ValueError(
                f"kernel {self.expression!r}: stream belongs to another device"
            )

    def bind(
        self,
        *args: Any,
        n_threads: int | Sequence[int] | None = None,
        grid: int | Sequence[int] | None = None,
        block: int | Sequence[int] | None = None,
        shared_mem: int = 0,
    ) -> BoundLaunch:
        """Fix the arguments and launch size of repeated launches.

        A call checks every argument against the signature, packs it and
        validates the launch size, every time. The returned
        :class:`~cunumpy.kernels.BoundLaunch` does this once, at its first
        launch, and then only launches: for kernels launched every step on the
        same arrays (the arrays are passed by pointer, so their contents may
        change between launches, not their identity or shape). Scalars are
        fixed too: bind again for other values.

        Parameters
        ----------
        *args
            Kernel arguments, as for a call.
        n_threads : int or sequence of int, optional
            Number of threads, as for a call.
        grid : int or sequence of int, optional
            Number of blocks, instead of `n_threads`.
        block : int or sequence of int, optional
            Block shape, instead of :attr:`block_size`.
        shared_mem : int, optional
            Dynamic shared memory per block in bytes.

        Returns
        -------
        BoundLaunch
            Launches with ``launch()`` or ``launch(stream=...)``.

        Examples
        --------
        >>> axpy = xp.kernels.CudaKernel(
        ...     'extern "C" __global__ void axpy(double a, const double* x, double* y,'
        ...     " int n) { int i = blockIdx.x * blockDim.x + threadIdx.x;"
        ...     " if (i < n) y[i] += a * x[i]; }",
        ...     "axpy",
        ... )
        >>> x, y = np.arange(3.0), np.zeros(3)
        >>> launch = axpy.bind(2.0, x, y, 3, n_threads=3)
        >>> launch  # doctest: +ELLIPSIS
        BoundLaunch(CudaKernel(name='axpy', ...), 4 arguments)
        """
        return BoundLaunch(self, args, n_threads, grid, block, shared_mem)

    def __call__(
        self,
        *args: Any,
        n_threads: int | Sequence[int] | None = None,
        grid: int | Sequence[int] | None = None,
        block: int | Sequence[int] | None = None,
        shared_mem: int = 0,
        stream: Any = None,
    ) -> None:
        """Launch the kernel (asynchronously, unless in debug mode).

        The grid is `n_threads` divided by the block, rounded up, or an
        explicit `grid`; with neither, the size is inferred
        (:attr:`n_threads_from`).

        Parameters
        ----------
        *args
            Kernel arguments: CuPy arrays, scalars and argument objects, see
            :meth:`prepare_args`.
        n_threads : int or sequence of int, optional
            Number of threads in 1 to 3 dimensions, e.g. ``(nx, ny)``. With a
            1D block size the block is ``(block_size, 1, ...)``.
        grid : int or sequence of int, optional
            Number of blocks in 1 to 3 dimensions, instead of `n_threads`.
        block : int or sequence of int, optional
            Block shape for this call, instead of :attr:`block_size`.
        shared_mem : int, optional
            Dynamic shared memory per block in bytes (``extern __shared__``).
        stream : cupy.cuda.Stream, optional
            Stream to launch on; the current stream by default.

        Raises
        ------
        RuntimeError
            In debug mode, a CUDA error found by synchronizing after the
            launch (CuPy's error chained); otherwise such errors surface at a
            later synchronization. Also a NaN or inf with :attr:`check_finite`.
        ValueError
            If the launch exceeds the device or kernel limits (dimensions,
            threads, shared memory), or arrays or stream are on another device.
        """
        launch = self._prepare_launch(args, n_threads, grid, block, shared_mem)
        if launch is None:
            return
        kernel, device, grid_shape, block_shape, values, shared_mem = launch
        debug = self.debug_active()
        if stream is None:
            _raw_launch(kernel, grid_shape, block_shape, values, shared_mem)
            if debug or self._check_finite:
                self._synchronize_after_launch(stream, grid_shape, block_shape)
                if self._check_finite:
                    self._check_finite_arrays(args)
            return
        self._check_stream(stream, device)
        with stream:
            _raw_launch(kernel, grid_shape, block_shape, values, shared_mem)
            if debug or self._check_finite:
                self._synchronize_after_launch(stream, grid_shape, block_shape)
            if self._check_finite:
                self._check_finite_arrays(args)

    def __repr__(self) -> str:
        return f"CudaKernel(name={self.expression!r}, block_size={self.block_size})"


#: The launch of :class:`CudaKernel`, to notice when emulation replaced it.
_CUDA_KERNEL_CALL = CudaKernel.__call__


class BoundLaunch:
    """A :class:`~cunumpy.kernels.CudaKernel` launch with fixed arguments.

    Created by :meth:`CudaKernel.bind <cunumpy.kernels.CudaKernel.bind>`. The
    first launch checks and packs the arguments like a call; later launches
    only check the current device and launch. In debug mode, with
    ``check_finite``, and under
    :func:`~cunumpy.kernel_testing.emulated_launches` every launch is a full call
    of the kernel.

    Parameters
    ----------
    kernel : CudaKernel
        The kernel.
    args : tuple
        Kernel arguments, kept alive by this object.
    n_threads : int or sequence of int or None
        Number of threads, see :meth:`CudaKernel.__call__`.
    grid : int or sequence of int or None
        Number of blocks, instead of `n_threads`.
    block : int or sequence of int or None
        Block shape, or None for the kernel's block size.
    shared_mem : int
        Dynamic shared memory per block in bytes.
    """

    def __init__(
        self,
        kernel: CudaKernel,
        args: tuple[Any, ...],
        n_threads: int | Sequence[int] | None,
        grid: int | Sequence[int] | None,
        block: int | Sequence[int] | None,
        shared_mem: int,
    ) -> None:
        self._kernel = kernel
        self._args = tuple(args)
        self._config = {
            "n_threads": n_threads,
            "grid": grid,
            "block": block,
            "shared_mem": shared_mem,
        }
        self._packed: Any = None

    @property
    def kernel(self) -> CudaKernel:
        """The kernel."""
        return self._kernel

    def launch(self, stream: Any = None) -> None:
        """Launch the kernel (asynchronously, unless in debug mode).

        Parameters
        ----------
        stream : cupy.cuda.Stream, optional
            Stream to launch on; the current stream by default.

        Raises
        ------
        ValueError
            If the current CUDA device or `stream` is not the device of the
            first launch, or (at the first launch) as for a call.
        """
        kernel = self._kernel
        if (
            type(kernel).__call__ is not _CUDA_KERNEL_CALL
            or kernel._check_finite
            or kernel.debug_active()
        ):
            kernel(*self._args, stream=stream, **self._config)
            return
        packed = self._packed
        if packed is None:
            packed = kernel._prepare_launch(self._args, **self._config) or ()
            self._packed = packed
        if not packed:
            return  # empty grid
        raw, device, grid, block, values, shared_mem = packed
        if _current_device() != device:
            raise ValueError(
                f"kernel {kernel.expression!r} was bound on CUDA device {device}, "
                f"but device {_current_device()} is current",
            )
        if stream is None:
            used = _raw_launch(raw, grid, block, values, shared_mem)
        else:
            kernel._check_stream(stream, device)
            with stream:
                used = _raw_launch(raw, grid, block, values, shared_mem)
        if used is not values:
            self._packed = (raw, device, grid, block, used, shared_mem)

    __call__ = launch

    def __repr__(self) -> str:
        return f"BoundLaunch({self._kernel!r}, {len(self._args)} arguments)"


class CudaKernelVariants:
    """Kernels generated per variant (e.g. per dtype and dimension), created once.

    For kernels whose source is generated per variant. The `factory` is called
    the first time a key is requested, and the kernel is cached per key.

    Parameters
    ----------
    factory : callable
        Returns the :class:`CudaKernel` for a variant, called with the key.

    Examples
    --------
    >>> def make_scale(dtype):
    ...     ctype = xp.cuda.ctype_of(dtype)
    ...     return xp.kernels.CudaKernel(
    ...         f'extern "C" __global__ void scale({ctype}* x, {ctype} a) {{}}', "scale")
    >>> scale = xp.kernels.CudaKernelVariants(make_scale)
    >>> scale.get(np.float32).signature[1].ctype
    'float'
    >>> scale.compile_all([(np.float64,)])  # doctest: +SKIP
    """

    def __init__(self, factory: Callable[..., CudaKernel]) -> None:
        self._factory = factory
        self._kernels: dict[tuple[Hashable, ...], CudaKernel] = {}

    def get(self, *key: Hashable) -> CudaKernel:
        """Return the kernel for a variant, created on first use.

        Parameters
        ----------
        *key
            The variant key, passed to the factory.

        Returns
        -------
        CudaKernel
            The kernel.

        Raises
        ------
        TypeError
            If the factory does not return a :class:`CudaKernel`.
        """
        kernel = self._kernels.get(key)
        if kernel is None:
            kernel = self._factory(*key)
            if not isinstance(kernel, CudaKernel):
                raise TypeError(
                    f"the factory must return a CudaKernel, got {type(kernel).__name__}",
                )
            self._kernels[key] = kernel
        return kernel

    def keys(self) -> list[tuple[Hashable, ...]]:
        """Return the keys of the variants created so far.

        Returns
        -------
        list of tuple
            The keys.
        """
        return list(self._kernels)

    def compile_all(
        self,
        keys: Iterable[Sequence[Hashable]] = (),
        *,
        jobs: int | None = 1,
    ) -> None:
        """Compile the given variants (created if needed) and all existing ones.

        All are compiled even if one fails; the first error is raised after.

        Parameters
        ----------
        keys : iterable of sequence, optional
            Keys of variants to create now, e.g. ``[(3, np.float64)]``.
        jobs : int or None, optional
            Number of variants compiled at a time, in threads (NVRTC releases
            the GIL); None for the number of CPUs. 1 by default.
        """
        for key in keys:
            self.get(*key)
        _compile_in_threads(
            {key: kernel.compile for key, kernel in self._kernels.items()},
            jobs,
        )

    def __iter__(self) -> Iterator[tuple[Hashable, ...]]:
        """Iterate over the keys of the variants created so far."""
        return iter(list(self._kernels))

    def __len__(self) -> int:
        return len(self._kernels)

    def __repr__(self) -> str:
        return f"CudaKernelVariants({len(self._kernels)} variants)"
