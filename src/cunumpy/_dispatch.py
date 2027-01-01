"""Host kernels and their CUDA counterparts, chosen by the backend or by the arguments.

A :class:`~cunumpy.kernels.Kernel` holds a host kernel (a
:class:`~cunumpy.kernels.PyccelKernel`) and, optionally, CUDA versions of it:
in CUDA C (a :class:`~cunumpy.kernels.CudaKernel`) or in Python
(a :class:`~cunumpy.kernels.CupyJitKernel` or
:class:`~cunumpy.kernels.NumbaCudaKernel`), so a code base can port its kernels
to the GPU one by one. :class:`~cunumpy.kernels.KernelCatalog` collects them
from a package with one folder per kernel (see :doc:`/kernels/dispatch`)::

    my_kernels/
    ├── __init__.py              # catalog = KernelCatalog.from_package(__name__)
    ├── push/
    │   ├── push_kernels.py      # def push(...): ...   (host kernel)
    │   └── push_cuda.cu         # __global__ void push(...)   (CUDA C kernel)
    ├── sort/
    │   ├── sort_kernels.py
    │   └── sort_cupy_jit.py     # @jit.rawkernel() def sort(...)   (Python CUDA kernel)
    └── deposit/
        └── deposit_kernels.py   # not ported yet
"""

from __future__ import annotations

import ast
import importlib
import importlib.util
import inspect
import os
import pkgutil
import sys
import warnings
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from types import ModuleType
from typing import Any

import array_api_compat
import numpy as np
import scope_profiler as sp

from cunumpy._cuda_kernel import CudaKernel, _compile_in_threads
from cunumpy._cuda_template import CudaKernelTemplate, cuda_kernel_from_file
from cunumpy._kernel import (
    DEVICE_KERNEL_ORDER,
    CompiledHostKernel,
    HostImplementations,
    PyccelKernel,
    get_device_kernel_implementation,
    outputs_from_annotations,
    resolve_host,
)
from cunumpy._profile_tags import _PROFILE_TAGS
from cunumpy._python_kernels import CupyJitKernel, NumbaCudaKernel, PythonDeviceKernel
from cunumpy._transfers import _ACTIVE as _COUNTERS
from cunumpy._transfers import _record
from cunumpy.xp import get_backend

__all__ = ["Kernel", "KernelCatalog"]

DeviceKernel = CudaKernel | CudaKernelTemplate | CupyJitKernel | NumbaCudaKernel

#: The other file name suffix of a CUDA C kernel in a kernel folder (besides ``_cuda.cu``).
CUDA_C_SUFFIX = "_cuda_c.cu"

_MISSING_CUDA = ("raise", "fallback")
_DISPATCH = ("backend", "arrays")

# substituted in tests that have no GPU
_is_device_array = array_api_compat.is_cupy_array


#: Argument types that are never on the device: checked first, since a kernel
#: call tests every argument and most are host arrays or scalars.
_HOST_TYPES = frozenset({np.ndarray, float, int, bool, np.float64, np.int64, np.bool_})


def _on_device(arg: Any) -> bool:
    """Whether `arg` is a CuPy array or a CUDA argument object (``__cuda_args__``)."""
    if type(arg) in _HOST_TYPES:
        return False
    return _is_device_array(arg) or callable(getattr(type(arg), "__cuda_args__", None))


FORTRAN_NAME_LIMIT = 63
"""Longest name a Fortran compiler accepts. Pyccel names the wrapper module of a
host kernel module ``bind_c_<module>``, so a module name longer than
``63 - len("bind_c_")`` characters cannot be compiled with the Fortran backend.
"""


def _pyccel_stub_parameters(function: Any) -> list[str] | None:
    """Read the parameters of a Pyccel-compiled function from its ``.pyi`` stub."""
    module = getattr(function, "__self__", None)  # extension functions: the module
    if not isinstance(module, ModuleType):
        name = getattr(function, "__module__", None)
        module = sys.modules.get(name) if isinstance(name, str) else None
    file = getattr(module, "__file__", None)
    func_name = getattr(function, "__name__", None)
    if not file or not func_name:
        return None
    path = Path(file)
    stub = path.parent / "__pyccel__" / (path.name.split(".")[0] + ".pyi")
    if not stub.is_file():
        return None
    try:
        tree = ast.parse(stub.read_text(), filename=str(stub))
    except SyntaxError:
        return None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == func_name:
            return [a.arg for a in node.args.posonlyargs + node.args.args]
    return None


def _compiled_loader(
    compile_c: Callable[..., Callable[..., Any]],
    source: Path,
    name: str,
    reference: Callable[[], Callable[..., Any]],
    **options: Any,
) -> Callable[[], Callable[..., Any]]:
    """Return the loader of a C, C++ or Fortran host kernel, compiled on first use."""

    def load() -> Callable[..., Any]:
        return compile_c(source, name, reference(), **options)

    return load


def _import_loader(module: str, name: str) -> Callable[[], Callable[..., Any]]:
    """Return a loader of function `name` of `module` (imported on first use)."""
    return lambda: getattr(importlib.import_module(module), name)


def _fallback_loader(
    host_fallback: (
        Mapping[str, Callable[..., Any]]
        | Callable[[str], Callable[..., Any] | None]
        | None
    ),
    name: str,
) -> dict[str, Callable[[], Callable[..., Any]]]:
    """Return the `host_fallback` of kernel `name` as its ``"numpy"`` loader."""
    fallback = (
        host_fallback(name)
        if callable(host_fallback)
        else (host_fallback or {}).get(name)
    )
    return {} if fallback is None else {"numpy": lambda: fallback}


def _positional_parameters(function: Any) -> list[str] | None:
    """Return the positional parameter names of `function`, or None if unknown."""
    try:
        signature = inspect.signature(function)
    except (TypeError, ValueError):
        return None
    positional = (
        inspect.Parameter.POSITIONAL_ONLY,
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
    )
    return [p.name for p in signature.parameters.values() if p.kind in positional]


def _device_kernel_argument(
    kernel: Any,
    cls: type[PythonDeviceKernel],
    keyword: str,
) -> PythonDeviceKernel | None:
    """Return `kernel` as an instance of `cls`, wrapping a function."""
    if kernel is None or isinstance(kernel, cls):
        return kernel
    if isinstance(
        kernel, (CudaKernel, CudaKernelTemplate, PythonDeviceKernel)
    ) or not callable(kernel):
        raise TypeError(
            f"{keyword} must be a {cls.__name__}, a function or None, "
            f"got {type(kernel).__name__}",
        )
    return cls(kernel)


def _load_error(kernel: Any) -> str:
    error = getattr(kernel, "error", None)
    return "" if error is None else f": {type(error).__name__}: {error}"


def _source_root(package: str) -> Path:
    """Return the directory containing the top-level package of `package`."""
    top = importlib.import_module(package.partition(".")[0])
    if top.__file__ is not None:
        return Path(top.__file__).parent.parent
    return Path(next(iter(top.__path__))).parent  # namespace package


class Kernel:
    """A host kernel and its CUDA versions; a call runs the one matching the backend.

    The device side can have up to three implementations: a CUDA C kernel
    (``"cuda_c"``), and CUDA kernels written in Python with ``cupyx.jit``
    (``"cupy_jit"``) or numba-cuda (``"numba_cuda"``). On the device a call
    runs the first available one in this order, or the one chosen with
    :func:`~cunumpy.kernels.set_device_kernel_implementation`. See
    :doc:`/kernels/dispatch` for the porting workflow and
    :doc:`/kernels/python-kernels` for the Python ones.

    Parameters
    ----------
    host_kernel : PyccelKernel or callable
        The host kernel. A plain callable is wrapped in a
        :class:`~cunumpy.kernels.PyccelKernel`.
    cuda_kernel : CudaKernel or CudaKernelTemplate, optional
        The CUDA C kernel; None if it has not been written yet. A
        :class:`~cunumpy.kernels.CudaKernelTemplate` is instantiated for the
        dtypes of each call's arrays.
    cupy_jit_kernel : CupyJitKernel or callable, optional
        The kernel in Python with ``cupyx.jit``; a function is wrapped in a
        :class:`~cunumpy.kernels.CupyJitKernel`.
    numba_cuda_kernel : NumbaCudaKernel or callable, optional
        The kernel in Python with numba-cuda; a function is wrapped in a
        :class:`~cunumpy.kernels.NumbaCudaKernel`.
    name : str, optional
        Name of the kernel; by default the name of the host kernel.
    missing_cuda : {"raise", "fallback"}, optional
        Behavior on the device without a (loadable) device implementation:
        ``"raise"`` (default) raises ``NotImplementedError``; ``"fallback"``
        calls the host kernel, which copies the arrays to the host and back at
        every call (a ``RuntimeWarning`` is emitted once).
    cuda_path : str or Path, optional
        Where the CUDA kernel is expected, named in the error if it is missing.
    host_options : mapping, optional
        Keyword arguments for the :class:`~cunumpy.kernels.PyccelKernel`
        wrapping a plain callable, e.g. ``{"outputs": (2,)}``; they matter
        for the fallback. Not allowed with a `host_kernel` that already is a
        ``PyccelKernel``.
    dispatch : {"backend", "arrays"}, optional
        ``"backend"`` (default): the CUDA kernel on the CuPy backend, the
        host kernel on the NumPy backend. ``"arrays"``: the CUDA kernel if
        any top-level argument is on the GPU (a CuPy array or an object with
        ``__cuda_args__``), else the host kernel called directly, whatever the
        backend; for codes that hand host arrays to kernels while CuPy is
        active (diagnostics, MPI staging).
    test_args : str, optional
        Dotted name of the test-arguments module of the kernel (see
        :func:`~cunumpy.kernel_testing.check_parity`).

    Raises
    ------
    ValueError
        If `dispatch` or `missing_cuda` is unknown, or `host_options` is
        given with a ``PyccelKernel``.
    TypeError
        If `cuda_kernel` is not a :class:`~cunumpy.kernels.CudaKernel` or
        :class:`~cunumpy.kernels.CudaKernelTemplate`, or a Python device
        kernel is of the wrong kind.

    Notes
    -----
    All implementations take the same arguments, except that the device ones
    get the launch size and argument objects in their CUDA form: the caller
    passes the host object (e.g. a Pyccel class) on the host and the CUDA one
    (e.g. a :class:`~cunumpy.arguments.CudaStructArguments`) on the device; see
    :doc:`/kernels/arguments`. The Python device kernels take no C structs:
    group their arguments in a :class:`~cunumpy.arguments.CudaArguments`.

    Examples
    --------
    >>> def scale(x, out):
    ...     out[:] = 2 * x
    >>> kernel = xp.kernels.Kernel(scale)
    >>> out = np.empty(3)
    >>> kernel(np.arange(3.0), out)
    >>> out
    array([0., 2., 4.])
    """

    def __init__(
        self,
        host_kernel: PyccelKernel | Callable[..., Any],
        cuda_kernel: CudaKernel | CudaKernelTemplate | None = None,
        *,
        cupy_jit_kernel: CupyJitKernel | Callable[..., Any] | None = None,
        numba_cuda_kernel: NumbaCudaKernel | Callable[..., Any] | None = None,
        name: str | None = None,
        missing_cuda: str = "raise",
        cuda_path: str | Path | None = None,
        host_options: Mapping[str, Any] | None = None,
        dispatch: str = "backend",
        test_args: str | None = None,
    ) -> None:
        if dispatch not in _DISPATCH:
            raise ValueError(f"dispatch must be one of {_DISPATCH}, got {dispatch!r}")
        self._dispatch = dispatch
        if missing_cuda not in _MISSING_CUDA:
            raise ValueError(
                f"missing_cuda must be one of {_MISSING_CUDA}, got {missing_cuda!r}",
            )
        if cuda_kernel is not None and not isinstance(
            cuda_kernel, (CudaKernel, CudaKernelTemplate)
        ):
            raise TypeError(
                "cuda_kernel must be a CudaKernel, a CudaKernelTemplate or None, "
                f"got {type(cuda_kernel).__name__}",
            )
        if not isinstance(host_kernel, PyccelKernel):
            host_kernel = PyccelKernel(host_kernel, **(host_options or {}))
        elif host_options:
            raise ValueError(
                "host_options are for wrapping a plain callable; configure the "
                "given PyccelKernel directly",
            )
        if host_kernel._parameters is None:
            # compiled kernels have no Python signature: name the parameters
            # from the host function, so that outputs may be given by name
            host_kernel._parameters = self.host_parameters
        self._host_kernel = host_kernel
        self._cuda_kernel = cuda_kernel
        candidates = {
            "cuda_c": cuda_kernel,
            "cupy_jit": _device_kernel_argument(
                cupy_jit_kernel, CupyJitKernel, "cupy_jit_kernel"
            ),
            "numba_cuda": _device_kernel_argument(
                numba_cuda_kernel, NumbaCudaKernel, "numba_cuda_kernel"
            ),
        }
        self._device_kernels: dict[str, DeviceKernel] = {
            key: candidates[key]
            for key in DEVICE_KERNEL_ORDER
            if candidates[key] is not None
        }
        self._name = name if name is not None else host_kernel.name
        self._region = f"cunumpy.kernel.{self._name}"
        self._missing_cuda = missing_cuda
        self._cuda_path = None if cuda_path is None else Path(cuda_path)
        self._test_args_module = test_args
        self._test_args: ModuleType | None = None
        self._warned = False

    @classmethod
    def from_folder(
        cls,
        package: str,
        *,
        host_suffix: str = "_kernels",
        cuda_suffix: str = "_cuda.cu",
        cupy_jit_suffix: str = "_cupy_jit",
        numba_cuda_suffix: str = "_numba_cuda",
        test_args_suffix: str | None = "_test_args",
        check_name_length: bool = True,
        missing_cuda: str = "raise",
        host_options: Mapping[str, Any] | None = None,
        outputs: Sequence[int | str] | str | None = None,
        include_dirs: Sequence[str | Path] | None = None,
        libraries: Sequence[str] = (),
        library_dirs: Sequence[str | Path] = (),
        dispatch: str = "backend",
        compile_host: Callable[[Any], Any] | None = None,
        compile_c: Callable[..., Callable[..., Any]] | None = None,
        extra_implementations: (
            Mapping[str, Callable[[], Callable[..., Any]]] | None
        ) = None,
        strided: bool = False,
        **cuda_options: Any,
    ) -> Kernel:
        """Build the kernel of one kernel folder.

        Each version of ``<name>`` in the folder is an implementation:
        ``<name>_cpp.cpp`` gives ``"cpp"``, ``<name>_c.c`` gives ``"c"`` and
        ``<name>_f.f90`` gives ``"fortran"`` (compiled with `compile_c` on first
        use, with the arguments of the Pyccel version, see
        :class:`~cunumpy.kernels.CCache`), ``<name><host_suffix>.py`` gives
        ``"pyccel"`` (compiled with `compile_host` on first use) and
        ``"python"`` (uncompiled),
        ``<name>_numba.py`` gives ``"numba"``, ``<name>_numpy.py`` gives
        ``"numpy"``; on the device ``<name><cuda_suffix>`` (or
        ``<name>_cuda_c.cu``) gives ``"cuda_c"``, ``<name><cupy_jit_suffix>.py``
        gives ``"cupy_jit"`` and ``<name><numba_cuda_suffix>.py`` gives
        ``"numba_cuda"`` (the function ``<name>`` of the module, plain or
        decorated by its JIT). The host ones form a
        :class:`~cunumpy.kernels.HostImplementations`. Nothing is compiled or
        imported here, only the CUDA C source parsed: each module is imported
        when its implementation is first used, so a module that cannot be
        imported (e.g. a Pyccel source in a Python without Pyccel, such as
        Pyodide, or a ``cupyx.jit`` kernel without CuPy) leaves the other
        implementations usable.

        Parameters
        ----------
        package : str
            Dotted name of the kernel folder (``__name__`` in its ``__init__.py``).
        host_suffix : str, optional
            Module name suffix of the host kernel.
        cuda_suffix : str, optional
            File name suffix of the CUDA C kernel. With the default,
            ``<name>_cuda_c.cu`` is found too.
        cupy_jit_suffix : str, optional
            Module name suffix of the ``cupyx.jit`` kernel.
        numba_cuda_suffix : str, optional
            Module name suffix of the numba-cuda kernel.
        test_args_suffix : str or None, optional
            Module name suffix of the test arguments; None disables them.
        check_name_length : bool, optional
            Warn if the module name is too long for Pyccel's Fortran backend.
        missing_cuda : {"raise", "fallback"}, optional
            Passed on to :class:`~cunumpy.kernels.Kernel`.
        host_options : mapping, optional
            Passed on to :class:`~cunumpy.kernels.Kernel`.
        outputs : sequence of int or str, or "annotations", optional
            The arguments the host kernel writes to, copied back to the device
            on the fallback path. ``"annotations"`` takes every parameter that
            is not ``Final`` or a scalar (see
            :func:`~cunumpy.kernels.outputs_from_annotations`). An
            ``"outputs"`` entry of `host_options` takes precedence.
        include_dirs : sequence of str or Path, optional
            Include directories of the CUDA, C, C++ and Fortran kernels besides
            the folder (a relative one is relative to it); by default the
            directory containing the top-level package.
        libraries : sequence of str, optional
            External libraries the C, C++ and Fortran kernels are linked with, by
            linker name (``["lapack", "blas"]``).
        library_dirs : sequence of str or Path, optional
            Directories of the `libraries` outside the system's (a relative one
            is relative to the folder).
        dispatch : {"backend", "arrays"}, optional
            Passed on to :class:`~cunumpy.kernels.Kernel`.
        compile_host : callable, optional
            Returns the compiled form of the host module (e.g. a wrapper of
            ``pyccel.epyccel`` with a cache); cunumpy compiles nothing itself.
            If it raises, the ``"pyccel"`` implementation is unavailable.
        compile_c : callable, optional
            ``compile_c(source, name, reference, include_dirs=..., libraries=...,
            library_dirs=...)`` returns the compiled C, C++ or Fortran kernel
            (:meth:`CCache.compile <cunumpy.kernels.CCache.compile>`); without it
            ``<name>_c.c``, ``<name>_cpp.cpp`` and ``<name>_f.f90`` are ignored.
            If it raises, that implementation is unavailable and a call runs the next one.
        extra_implementations : mapping, optional
            Loaders of further host implementations by name, e.g.
            ``{"numpy": lambda: push_numpy}``.
        strided : bool, optional
            The callers pass strided arrays on purpose, e.g. since the Pyccel version on them
            is faster than a copy and the C++ version: the layout check
            (:func:`~cunumpy.kernels.set_layout_check`) allows it.
        **cuda_options
            Passed on to :meth:`CudaKernel.from_file
            <cunumpy.kernels.CudaKernel.from_file>`, e.g. ``block_size``;
            ``block_size``, ``n_threads_from`` and ``debug`` also to the Python
            device kernels. A CUDA function template becomes a
            :class:`~cunumpy.kernels.CudaKernelTemplate`, its types deduced
            from the argument dtypes, unless ``template_args`` is a sequence
            (see :func:`~cunumpy.cuda.cuda_kernel_from_file`).

        Returns
        -------
        Kernel
            The kernel of the folder.

        Raises
        ------
        ModuleNotFoundError
            If `package` is not a package.
        FileNotFoundError
            If the folder has no host kernel module.
        ValueError
            If the folder has both ``<name>_cuda.cu`` and ``<name>_cuda_c.cu``.

        See Also
        --------
        KernelCatalog.from_package : All kernel folders of a package.

        Examples
        --------
        >>> # my_sim/kernels/push/__init__.py
        >>> kernel = xp.kernels.Kernel.from_folder(  # doctest: +SKIP
        ...     __name__, host_suffix="_pyccel", dispatch="arrays"
        ... )
        >>> kernel.implementations  # doctest: +SKIP
        ('pyccel', 'python', 'cuda')
        """
        spec = importlib.util.find_spec(package)
        if spec is None or not spec.submodule_search_locations:
            raise ModuleNotFoundError(f"{package!r} is not a package (kernel folder)")
        folder = Path(next(iter(spec.submodule_search_locations)))
        name = package.rpartition(".")[2]
        if not (folder / f"{name}{host_suffix}.py").is_file():
            raise FileNotFoundError(
                f"kernel folder {folder} has no host kernel {name}{host_suffix}.py",
            )
        wrapper = f"bind_c_{name}{host_suffix}"
        if check_name_length and len(wrapper) > FORTRAN_NAME_LIMIT:
            warnings.warn(
                f"kernel {name!r}: the module name {name}{host_suffix} gives the "
                f"pyccel Fortran wrapper module {wrapper!r} ({len(wrapper)} "
                f"characters), longer than Fortran's limit of "
                f"{FORTRAN_NAME_LIMIT}; shorten the kernel name to at most "
                f"{FORTRAN_NAME_LIMIT - len('bind_c_') - len(host_suffix)} "
                "characters or compile with the C backend",
                stacklevel=2,
            )
        test_args = None
        if (
            test_args_suffix is not None
            and (folder / f"{name}{test_args_suffix}.py").is_file()
        ):
            test_args = f"{package}.{name}{test_args_suffix}"
        if isinstance(outputs, str) and outputs != "annotations":
            raise ValueError(
                f"outputs must be a sequence of names/indices or 'annotations', "
                f"got {outputs!r}",
            )
        for option, value in (
            ("libraries", libraries),
            ("library_dirs", library_dirs),
            ("include_dirs", include_dirs),
        ):
            if isinstance(value, (str, Path)):
                raise TypeError(f"{option} of {package} takes a list, got {value!r}")
        host_module = f"{package}.{name}{host_suffix}"

        def python() -> Callable[..., Any]:
            return getattr(importlib.import_module(host_module), name)

        def pyccel() -> Callable[..., Any]:
            return getattr(compile_host(importlib.import_module(host_module)), name)

        if include_dirs is None:
            include_dirs = (_source_root(package),)
        include_dirs = tuple(folder / directory for directory in include_dirs)
        loaders: dict[str, Callable[[], Callable[..., Any]]] = {
            "python": python,
            "pyccel": pyccel if compile_host is not None else python,
        }
        if compile_c is not None:
            for implementation, file in (
                ("cpp", f"{name}_cpp.cpp"),
                ("c", f"{name}_c.c"),
                ("fortran", f"{name}_f.f90"),
            ):
                if (folder / file).is_file():
                    loaders[implementation] = _compiled_loader(
                        compile_c,
                        folder / file,
                        name,
                        python,
                        include_dirs=include_dirs,
                        libraries=tuple(libraries),
                        library_dirs=tuple(folder / d for d in library_dirs),
                    )
        for implementation in ("numba", "numpy"):
            if (folder / f"{name}_{implementation}.py").is_file():
                loaders[implementation] = _import_loader(
                    f"{package}.{name}_{implementation}",
                    name,
                )
        loaders.update(extra_implementations or {})
        host = HostImplementations(
            name, loaders, package.split(".", 1)[0], strided=strided
        )
        if outputs is not None and "outputs" not in (host_options or {}):
            declared = (
                outputs_from_annotations(host.reference)
                if outputs == "annotations"
                else outputs
            )
            if declared is not None:
                host_options = {**(host_options or {}), "outputs": declared}
        python_options = {
            key: cuda_options[key]
            for key in ("block_size", "n_threads_from", "debug")
            if key in cuda_options
        }
        cuda_options["include_dirs"] = include_dirs
        cuda_path = folder / f"{name}{cuda_suffix}"
        if cuda_suffix == "_cuda.cu":
            alternative = folder / f"{name}{CUDA_C_SUFFIX}"
            if alternative.is_file():
                if cuda_path.is_file():
                    raise ValueError(
                        f"kernel folder {folder} has both {cuda_path.name} and "
                        f"{alternative.name}; keep one",
                    )
                cuda_path = alternative
        cuda_kernel = (
            cuda_kernel_from_file(cuda_path, name, **cuda_options)
            if cuda_path.is_file()
            else None
        )
        python_kernels: dict[str, PythonDeviceKernel] = {}
        for keyword, cls_, suffix in (
            ("cupy_jit_kernel", CupyJitKernel, cupy_jit_suffix),
            ("numba_cuda_kernel", NumbaCudaKernel, numba_cuda_suffix),
        ):
            if (folder / f"{name}{suffix}.py").is_file():
                python_kernels[keyword] = cls_(
                    name=name,
                    loader=_import_loader(f"{package}.{name}{suffix}", name),
                    **python_options,
                )
        return cls(
            host,
            cuda_kernel,
            **python_kernels,
            name=name,
            missing_cuda=missing_cuda,
            cuda_path=cuda_path,
            host_options=host_options,
            dispatch=dispatch,
            test_args=test_args,
        )

    @property
    def name(self) -> str:
        """Name of the kernel."""
        return self._name

    @property
    def host_kernel(self) -> PyccelKernel:
        """The host kernel."""
        return self._host_kernel

    @property
    def cuda_kernel(self) -> CudaKernel | CudaKernelTemplate | None:
        """The CUDA kernel, or None if there is none."""
        return self._cuda_kernel

    @property
    def cupy_jit_kernel(self) -> CupyJitKernel | None:
        """The ``cupyx.jit`` kernel, or None if there is none."""
        return self._device_kernels.get("cupy_jit")  # type: ignore[return-value]

    @property
    def numba_cuda_kernel(self) -> NumbaCudaKernel | None:
        """The numba-cuda kernel, or None if there is none."""
        return self._device_kernels.get("numba_cuda")  # type: ignore[return-value]

    @property
    def device_kernels(self) -> dict[str, DeviceKernel]:
        """The device kernels by implementation name, in the order of automatic selection."""
        return dict(self._device_kernels)

    @property
    def has_cuda(self) -> bool:
        """Whether there is a device kernel (CUDA C or Python), loadable or not."""
        return bool(self._device_kernels)

    @property
    def missing_cuda(self) -> str:
        """Behavior on the device without device kernel: ``"raise"`` or ``"fallback"``."""
        return self._missing_cuda

    @property
    def cuda_path(self) -> Path | None:
        """Where the CUDA kernel is expected, if known."""
        return self._cuda_path

    @property
    def dispatch(self) -> str:
        """How calls choose a kernel: ``"backend"`` or ``"arrays"``."""
        return self._dispatch

    @property
    def test_args_module(self) -> str | None:
        """Dotted name of the test-arguments module of the kernel, or None."""
        return self._test_args_module

    @property
    def test_args(self) -> ModuleType | None:
        """The test-arguments module, imported on first access, or None."""
        if self._test_args is None and self._test_args_module is not None:
            self._test_args = importlib.import_module(self._test_args_module)
        return self._test_args

    def host_parameters(self) -> list[str] | None:
        """Return the parameter names of the host kernel.

        Read from the Python function (the uncompiled version of a
        :class:`~cunumpy.kernels.CompiledHostKernel`, the
        :attr:`~cunumpy.kernels.HostImplementations.reference` of a
        :class:`~cunumpy.kernels.HostImplementations`), or else from the
        ``__pyccel__/<module>.pyi`` stub Pyccel writes next to a compiled module.

        Returns
        -------
        list of str or None
            The names, or None if neither source is available.
        """
        function = self._host_kernel.kernel
        if isinstance(function, CompiledHostKernel):
            function = function.python
        elif isinstance(function, HostImplementations):
            function = function.reference
        parameters = _positional_parameters(function)
        return (
            parameters if parameters is not None else _pyccel_stub_parameters(function)
        )

    def check_signature(self) -> None:
        """Check that all implementations of the kernel take the same parameters.

        Compares the host parameter names with the parsed ``__global__``
        signature, the Python device kernels, the numba and NumPy
        implementations of a :class:`~cunumpy.kernels.HostImplementations`
        (nothing is compiled; one that fails to import is skipped) and the
        fallback of a :class:`~cunumpy.kernels.CompiledHostKernel`. A side
        without a signature is skipped.

        Raises
        ------
        ValueError
            If the names or their order differ; the message shows both lists.
        """
        host = self.host_parameters()
        if host is None:
            return
        cuda = None
        if isinstance(self._cuda_kernel, CudaKernelTemplate):
            cuda = list(self._cuda_kernel.parameter_names)
        elif self._cuda_kernel is not None and self._cuda_kernel.signature is not None:
            cuda = [param.name for param in self._cuda_kernel.signature]
        if cuda is not None and host != cuda:
            raise ValueError(
                f"kernel {self._name!r}: the host kernel takes "
                f"({', '.join(host)}), the CUDA kernel ({', '.join(cuda)})",
            )
        for key, kernel in self._device_kernels.items():
            if key == "cuda_c" or not kernel.available():
                continue
            parameters = kernel.parameters()
            if parameters is not None and parameters != host:
                raise ValueError(
                    f"kernel {self._name!r}: the host kernel takes "
                    f"({', '.join(host)}), the {key} kernel ({', '.join(parameters)})",
                )
        function = self._host_kernel.kernel
        others: dict[str, Any] = {}
        if isinstance(function, CompiledHostKernel) and function.fallback is not None:
            others["fallback"] = function.fallback
        elif isinstance(function, HostImplementations):
            for name in ("numba", "numpy"):
                if function.available(name):
                    # a numba dispatcher keeps the Python function in py_func
                    implementation = function.get(name)
                    others[name] = getattr(implementation, "py_func", implementation)
        for name, implementation in others.items():
            parameters = _positional_parameters(implementation)
            if parameters is not None and parameters != host:
                which = "its fallback" if name == "fallback" else f"the {name} version"
                raise ValueError(
                    f"kernel {self._name!r}: the host kernel takes "
                    f"({', '.join(host)}), {which} ({', '.join(parameters)})",
                )

    @property
    def implementations(self) -> tuple[str, ...]:  # numpydoc ignore=RT01
        """The names of the implementations, e.g. ``("pyccel", "python", "cuda_c")``.

        The host ones first, then the device ones (``"cuda_c"``,
        ``"cupy_jit"``, ``"numba_cuda"``), whether they load or not. A host
        kernel that is not a :class:`~cunumpy.kernels.HostImplementations`
        counts as ``"host"``.
        """
        function = self._host_kernel.kernel
        host = (
            function.names if isinstance(function, HostImplementations) else ("host",)
        )
        return (*host, *self._device_kernels)

    def _device_kernel(self) -> PyccelKernel | DeviceKernel:
        """Resolve the device selection, honoring fallback only in automatic mode."""
        setting = get_device_kernel_implementation()
        if setting not in (None, "cuda"):
            kernel = self._device_kernels.get(setting)
            if kernel is None:
                raise LookupError(
                    f"kernel {self._name!r} has no {setting!r} implementation "
                    "(explicitly selected device implementation)",
                )
            if isinstance(kernel, PythonDeviceKernel) and not kernel.available():
                raise LookupError(
                    f"the {setting!r} implementation of kernel {self._name!r} "
                    f"cannot be loaded{_load_error(kernel)}",
                ) from kernel.error
            return kernel
        for key, kernel in self._device_kernels.items():
            if key == "cuda_c" or kernel.available():
                return kernel
        failed = "".join(
            f"; {key} cannot be loaded{_load_error(kernel)}"
            for key, kernel in self._device_kernels.items()
        )
        if setting == "cuda":
            raise LookupError(
                f"kernel {self._name!r} has no 'cuda' implementation "
                f"(explicitly selected device implementation){failed}",
            )
        if self._missing_cuda == "raise":
            expected = (
                "" if self._cuda_path is None else f" (expected {self._cuda_path})"
            )
            raise NotImplementedError(
                f"No CUDA version of kernel {self._name!r}{expected}{failed}.",
            )
        if not self._warned:
            warnings.warn(
                f"No CUDA version of kernel {self._name!r}{failed}: calling the host "
                "kernel, which copies its arrays to the host and back at every call.",
                RuntimeWarning,
                stacklevel=3,
            )
            self._warned = True
        return self._host_kernel

    def selected(self, device: bool = False) -> str:
        """Return the implementation a call runs now, e.g. to rule out a slow path.

        Parameters
        ----------
        device : bool, optional
            Ask for device arguments instead of host arguments.

        Returns
        -------
        str
            For host arguments the implementation chosen by
            :func:`~cunumpy.kernels.set_host_kernel_implementation` or the
            default (loaded now), or ``"host"`` for a plain host kernel. For
            device arguments ``"cuda_c"``, ``"cupy_jit"`` or ``"numba_cuda"``,
            or ``"host"`` for the fallback.

        Raises
        ------
        LookupError
            With `device`, if a device implementation is explicitly selected
            but missing.
        NotImplementedError
            With `device`, if there is no CUDA kernel and
            ``missing_cuda="raise"``.

        Examples
        --------
        >>> xp.kernels.Kernel(lambda x: None, name="noop").selected()
        'host'
        """
        if device:
            kernel = self._device_kernel()
            if kernel is self._host_kernel:
                return "host"
            return next(k for k, v in self._device_kernels.items() if v is kernel)
        function = self._host_kernel.kernel
        return (
            function.selected() if isinstance(function, HostImplementations) else "host"
        )

    def get_kernel(self) -> PyccelKernel | DeviceKernel:
        """Return the kernel for the active backend.

        Call this once at setup to fail early if a CUDA kernel is missing.

        Returns
        -------
        PyccelKernel, CudaKernel, CupyJitKernel or NumbaCudaKernel
            The host kernel on the NumPy backend; on the CuPy backend the
            selected device kernel, or the host kernel with
            ``missing_cuda="fallback"``.

        Raises
        ------
        LookupError
            On the CuPy backend, if a device implementation is explicitly
            selected but missing.
        NotImplementedError
            On the CuPy backend, if there is no CUDA kernel and
            ``missing_cuda="raise"``.
        """
        if get_backend() != "cupy":
            return self._host_kernel
        return self._device_kernel()

    def resolve(self, *args: Any) -> Callable[..., Any]:
        """Return what a call with these arguments runs, for calls in a tight loop.

        A call costs one to two microseconds more than the kernel itself (the
        choice of kernel, the profiling region, the conversion check), which adds
        up for many small calls, e.g. one per patch and step. Resolve once, with
        arguments like those of the calls, and call the result in the loop. For
        host arguments the result is the plain host function (e.g. the
        Pyccel-compiled one); for device arguments the selected device kernel
        (e.g. the :class:`~cunumpy.kernels.CudaKernel`), which takes the launch
        keywords (see also :meth:`CudaKernel.bind <cunumpy.kernels.CudaKernel.bind>`).
        The result skips the ``cunumpy.kernel.<name>`` profiling region and the
        transfer counters. Resolve again after changing the backend, the host or
        device implementation, or the kind of arguments.

        Parameters
        ----------
        *args
            Example arguments of the calls.

        Returns
        -------
        callable
            Takes the same arguments as a call of this kernel.

        Raises
        ------
        LookupError
            If CUDA is explicitly selected but missing.
        NotImplementedError
            For device arguments without CUDA kernel and ``missing_cuda="raise"``.

        Examples
        --------
        >>> def scale(x, out):
        ...     out[:] = 2 * x
        >>> kernel = xp.kernels.Kernel(scale)
        >>> x, out = np.arange(3.0), np.zeros(3)
        >>> run = kernel.resolve(x, out)
        >>> for _ in range(3):
        ...     run(x, out)
        >>> run is scale
        True
        """
        if self._dispatch == "arrays":
            on_device = any(_on_device(arg) for arg in args)
            kernel = self._device_kernel() if on_device else self._host_kernel
            if not on_device and kernel._use_cupy is not True:
                return resolve_host(kernel.kernel)
        else:
            kernel = self.get_kernel()
        if isinstance(kernel, PyccelKernel):
            return kernel.resolve(*args)
        return kernel

    def compile_host(self) -> dict[str, BaseException | None]:
        """Compile the host kernels now: every compiled version, not only the selected one.

        The C++, C, Fortran and Pyccel versions the kernel has are built (or loaded from
        their caches); NumPy, numba and Python versions need no build. A
        failure is returned, not raised, and the kernel still falls back at a
        call as before.

        Returns
        -------
        dict of str to Exception or None
            By implementation name (``"cpp"``, ``"c"``, ``"fortran"``,
            ``"pyccel"``), None if it was built, else the error; empty if the kernel has nothing to
            compile.
        """
        host = self._host_kernel.kernel
        if isinstance(host, HostImplementations):
            return host.compile()
        if isinstance(host, CompiledHostKernel):
            host.build()
            return {"pyccel": host.error}
        return {}

    def compile(self) -> bool:
        """Compile the device kernels now, if there are any.

        The CUDA C kernel is compiled; the Python ones are loaded and wrapped
        in their JIT, which compiles them at their first launch with each set
        of argument types.

        Returns
        -------
        bool
            Whether there is a device kernel (and all were compiled).
        """
        for kernel in self._device_kernels.values():
            kernel.compile()
        return bool(self._device_kernels)

    def __call__(
        self,
        *args: Any,
        n_threads: int | Sequence[int] | None = None,
        grid: int | Sequence[int] | None = None,
        block: int | Sequence[int] | None = None,
        shared_mem: int = 0,
        stream: Any = None,
    ) -> Any:
        """Call the host or CUDA kernel, as chosen by `dispatch`.

        Parameters
        ----------
        *args
            Kernel arguments, passed as they are.
        n_threads, grid, block, shared_mem, stream
            Launch configuration of the CUDA kernel, see
            :meth:`CudaKernel.__call__ <cunumpy.kernels.CudaKernel.__call__>`;
            by default inferred from the arguments. Ignored by the host kernel.

        Returns
        -------
        object
            What the selected kernel returns.

        Raises
        ------
        ValueError
            If the CUDA kernel runs without `n_threads`, `grid` or
            ``n_threads_from``.
        """
        with sp.region(self._region, tags=_PROFILE_TAGS):
            if self._dispatch == "arrays":
                on_device = any(_on_device(arg) for arg in args)
                kernel = self._device_kernel() if on_device else self._host_kernel
            else:
                on_device = get_backend() == "cupy"
                kernel = self.get_kernel()
            if kernel is self._host_kernel:
                if _COUNTERS and on_device:
                    _record(
                        "fallback",
                        f"Kernel {self._name!r} has no CUDA kernel: host kernel "
                        "called on the CuPy backend",
                    )
                if (
                    self._dispatch == "arrays"
                    and not on_device
                    and kernel._use_cupy is not True
                ):
                    # only host arguments, by the choice above: nothing to convert,
                    # even while CuPy is the active backend
                    return kernel.kernel(*args)
                return kernel(*args)
            if n_threads is None and grid is None and kernel.n_threads_from is None:
                raise ValueError(
                    f"{self._name}: n_threads is required to launch the CUDA kernel "
                    "(or pass grid, or set cuda_kernel.n_threads_from)",
                )
            return kernel(
                *args,
                n_threads=n_threads,
                grid=grid,
                block=block,
                shared_mem=shared_mem,
                stream=stream,
            )

    def __repr__(self) -> str:
        device = ", ".join(self._device_kernels) or "none"
        return (
            f"Kernel(name={self._name!r}, device=({device}), "
            f"missing_cuda={self._missing_cuda!r})"
        )


class KernelCatalog(Mapping):
    """A read-only mapping from names to :class:`~cunumpy.kernels.Kernel` objects.

    Usually built with :meth:`from_package`; :meth:`register` adds kernels one
    by one. ``str(catalog)`` is :meth:`summary`. See :doc:`/kernels/dispatch`.

    Parameters
    ----------
    kernels : mapping of str to Kernel, optional
        Initial kernels.

    Examples
    --------
    >>> kernel = xp.kernels.Kernel(lambda x: None, name="push")
    >>> catalog = xp.kernels.KernelCatalog({"push": kernel})
    >>> print(catalog)
    CUDA kernels: 0 of 1 (missing: push)
    """

    def __init__(self, kernels: Mapping[str, Kernel] | None = None) -> None:
        self._kernels: dict[str, Kernel] = {}
        for name, kernel in (kernels or {}).items():
            self.register(kernel, name=name)

    @classmethod
    def from_package(
        cls,
        package: str,
        *,
        host_suffix: str = "_kernels",
        cuda_suffix: str = "_cuda.cu",
        cupy_jit_suffix: str = "_cupy_jit",
        numba_cuda_suffix: str = "_numba_cuda",
        test_args_suffix: str | None = "_test_args",
        check_name_length: bool = True,
        missing_cuda: str = "raise",
        host_options: (
            Mapping[str, Any] | Callable[[str], Mapping[str, Any]] | None
        ) = None,
        outputs: (
            Sequence[int | str]
            | str
            | Callable[[str], Sequence[int | str] | str | None]
            | None
        ) = None,
        include_dirs: Sequence[str | Path] | None = None,
        dispatch: str = "backend",
        compile_host: Callable[[Any], Any] | None = None,
        host_fallback: (
            Mapping[str, Callable[..., Any]]
            | Callable[[str], Callable[..., Any] | None]
            | None
        ) = None,
        **cuda_options: Any,
    ) -> KernelCatalog:
        """Collect the kernels of a package with one folder per kernel.

        Every subfolder ``<name>`` containing ``<name><host_suffix>.py`` gives
        a kernel (see :meth:`Kernel.from_folder
        <cunumpy.kernels.Kernel.from_folder>`): the function ``<name>`` of that
        module is the host kernel, the ``__global__`` function ``<name>`` of
        ``<name><cuda_suffix>``, if present, the CUDA C kernel, and the
        function ``<name>`` of ``<name><cupy_jit_suffix>.py`` and
        ``<name><numba_cuda_suffix>.py`` the Python device kernels. Other
        ``__global__`` functions are ignored; load them with
        :meth:`CudaKernel.all_from_file <cunumpy.kernels.CudaKernel.all_from_file>`.

        Parameters
        ----------
        package : str
            Full name of the package, e.g. ``__name__`` in its ``__init__.py``.
        host_suffix : str, optional
            Module name suffix of the host kernels.
        cuda_suffix : str, optional
            File name suffix of the CUDA C kernels (with the default,
            ``<name>_cuda_c.cu`` is found too).
        cupy_jit_suffix : str, optional
            Module name suffix of the ``cupyx.jit`` kernels.
        numba_cuda_suffix : str, optional
            Module name suffix of the numba-cuda kernels.
        test_args_suffix : str or None, optional
            Module name suffix of the test arguments: a module
            ``<name><test_args_suffix>.py`` in a kernel folder is recorded as
            :attr:`Kernel.test_args_module
            <cunumpy.kernels.Kernel.test_args_module>`. None disables this.
        check_name_length : bool, optional
            Warn about a kernel whose Pyccel Fortran wrapper module
            ``bind_c_<name><host_suffix>`` exceeds 63 characters (kernel names
            of at most 48 characters with the default suffix).
        missing_cuda : {"raise", "fallback"}, optional
            Passed on to every :class:`~cunumpy.kernels.Kernel`.
        host_options : mapping or callable, optional
            :class:`~cunumpy.kernels.PyccelKernel` options of the host kernels,
            the same for all or a function of the kernel name.
        outputs : sequence, "annotations" or callable, optional
            The arguments every host kernel writes to, or a function of the
            kernel name returning them (see :meth:`Kernel.from_folder
            <cunumpy.kernels.Kernel.from_folder>`).
        include_dirs : sequence of str or Path, optional
            Include directories of the CUDA kernels besides each kernel's
            folder; by default the directory containing the top-level package,
            so ``#include "my_pkg/common.cuh"`` works.
        dispatch : {"backend", "arrays"}, optional
            Passed on to every :class:`~cunumpy.kernels.Kernel`.
        compile_host : callable, optional
            Compiles a host kernel module (e.g. a wrapper of ``pyccel.epyccel``);
            cunumpy compiles nothing itself. Each host kernel then is compiled
            on first use and falls back to `host_fallback`, or to the Python
            function with a warning, if compilation fails.
        host_fallback : mapping or callable, optional
            The fallback for a failed compilation by kernel name (e.g. a
            vectorized NumPy version): a mapping or a function of the name.
        **cuda_options
            Passed on to :meth:`CudaKernel.from_file
            <cunumpy.kernels.CudaKernel.from_file>`, e.g. ``block_size``.

        Returns
        -------
        KernelCatalog
            The kernels, by folder name.

        Examples
        --------
        >>> # my_kernels/__init__.py
        >>> catalog = xp.kernels.KernelCatalog.from_package(__name__)  # doctest: +SKIP
        >>> catalog["push"](x, out, n_threads=len(x))  # doctest: +SKIP
        """
        root = Path(importlib.import_module(package).__file__).parent
        if include_dirs is None:
            include_dirs = (_source_root(package),)
        kernels = {}
        for folder in sorted(p for p in root.iterdir() if p.is_dir()):
            name = folder.name
            if not (folder / f"{name}{host_suffix}.py").is_file():
                continue
            kernels[name] = Kernel.from_folder(
                f"{package}.{name}",
                host_suffix=host_suffix,
                cuda_suffix=cuda_suffix,
                cupy_jit_suffix=cupy_jit_suffix,
                numba_cuda_suffix=numba_cuda_suffix,
                test_args_suffix=test_args_suffix,
                check_name_length=check_name_length,
                missing_cuda=missing_cuda,
                host_options=(
                    host_options(name) if callable(host_options) else host_options
                ),
                outputs=outputs(name) if callable(outputs) else outputs,
                include_dirs=include_dirs,
                dispatch=dispatch,
                compile_host=compile_host,
                extra_implementations=_fallback_loader(host_fallback, name),
                **cuda_options,
            )
        return cls(kernels)

    @classmethod
    def from_kernel_folders(cls, package: str) -> KernelCatalog:
        """Collect the kernels a package's kernel folders already built.

        Imports every subpackage of `package` (``picnic.kernels`` for
        ``picnic/kernels/<name>/__init__.py``) and takes the
        :class:`~cunumpy.kernels.Kernel` objects defined there, as
        :meth:`KernelPackage.from_folder <cunumpy.kernels.KernelPackage.from_folder>`
        made them (``kernel = KERNEL_PACKAGE.from_folder(__name__)``), so they
        keep their folder's options. Subpackages named ``tests`` are skipped.

        Parameters
        ----------
        package : str
            Dotted name of the package that holds the kernel folders.

        Returns
        -------
        KernelCatalog
            The kernels, by folder name (``<folder>.<attribute>`` for a folder
            with several).
        """
        module = importlib.import_module(package)
        kernels: dict[str, Kernel] = {}
        for info in sorted(pkgutil.iter_modules(module.__path__), key=lambda i: i.name):
            if not info.ispkg or info.name == "tests":
                continue
            folder = importlib.import_module(f"{package}.{info.name}")
            found = [
                (attribute, value)
                for attribute, value in vars(folder).items()
                if isinstance(value, Kernel)
            ]
            for attribute, value in found:
                name = info.name if len(found) == 1 else f"{info.name}.{attribute}"
                kernels[name] = value
        return cls(kernels)

    def register(self, kernel: Kernel, name: str | None = None) -> Kernel:
        """Add a kernel to the catalog.

        Parameters
        ----------
        kernel : Kernel
            The kernel.
        name : str, optional
            Its name in the catalog; by default the kernel's own name.

        Returns
        -------
        Kernel
            `kernel` itself.

        Raises
        ------
        KeyError
            If a kernel of that name is already registered.
        """
        if not isinstance(kernel, Kernel):
            raise TypeError(f"expected a Kernel, got {type(kernel).__name__}")
        name = kernel.name if name is None else name
        if name in self._kernels:
            raise KeyError(f"a kernel named {name!r} is already registered")
        self._kernels[name] = kernel
        return kernel

    def summary(self, max_missing: int = 10) -> str:
        """Return one line on the porting status, e.g. for a ``--status`` command.

        Parameters
        ----------
        max_missing : int, optional
            How many kernels without CUDA kernel to name (default 10); the rest is
            shortened to ``...``.

        Returns
        -------
        str
            ``"CUDA kernels: 3 of 60 (missing: a, b, c)"``; without the
            parenthesis if every kernel has a CUDA kernel.
        """
        text = f"CUDA kernels: {len(self.with_cuda)} of {len(self)}"
        missing = self.without_cuda
        if missing:
            names = missing[:max_missing]
            if len(missing) > max_missing:
                names.append("...")
            text += f" (missing: {', '.join(names)})"
        return text

    @property
    def with_cuda(self) -> list[str]:
        """The names of the kernels with a device kernel (CUDA C or Python)."""
        return [name for name, kernel in self._kernels.items() if kernel.has_cuda]

    @property
    def without_cuda(self) -> list[str]:
        """The names of the kernels without a device kernel, i.e. still to port."""
        return [name for name, kernel in self._kernels.items() if not kernel.has_cuda]

    def parity_cases(self) -> list[tuple[str, Kernel]]:
        """Return the ``(name, kernel)`` pairs of the kernels with a CUDA kernel.

        For a parametrised parity test of the whole catalog with
        :func:`~cunumpy.kernel_testing.assert_kernels_agree`::

            @pytest.mark.parametrize("name, kernel", catalog.parity_cases())
            def test_parity(name, kernel):
                assert_kernels_agree(kernel, make_args[name], n_threads=1000)

        Returns
        -------
        list of tuple of (str, Kernel)
            The pairs, in catalog order.
        """
        return [
            (name, kernel) for name, kernel in self._kernels.items() if kernel.has_cuda
        ]

    def check_signatures(self) -> None:
        """Check the parameters of every kernel, e.g. in a unit test.

        Runs :meth:`Kernel.check_signature
        <cunumpy.kernels.Kernel.check_signature>` on every kernel.

        Raises
        ------
        ValueError
            Listing every kernel whose implementations take different parameters.
        """
        problems = []
        for kernel in self._kernels.values():
            try:
                kernel.check_signature()
            except ValueError as error:
                problems.append(str(error))
        if problems:
            raise ValueError(
                "host and CUDA kernels take different parameters:\n  "
                + "\n  ".join(problems),
            )

    @sp.profile("cunumpy.KernelCatalog.compile_all", tags=_PROFILE_TAGS)
    def compile_all(self, jobs: int | None = 1) -> list[str]:
        """Compile all device kernels now, e.g. at setup instead of in the first step.

        CuPy caches compilations on disk, so later runs mostly load them. All
        kernels are compiled even if one fails; the first error is raised
        afterwards.

        Parameters
        ----------
        jobs : int or None, optional
            Number of kernels compiled at a time, in threads (NVRTC releases
            the GIL; all threads use the current device); None uses the number
            of CPUs.

        Returns
        -------
        list of str
            Names of the compiled kernels.

        Raises
        ------
        RuntimeError
            If CuPy or a GPU is not available (and there are CUDA kernels).
        """
        return _compile_in_threads(
            {
                name: kernel.compile
                for name, kernel in self._kernels.items()
                if kernel.has_cuda
            },
            jobs,
        )

    def compile_host(
        self,
        jobs: int | None = 1,
        *,
        on_result: Callable[[str, dict[str, BaseException | None]], None] | None = None,
    ) -> dict[str, dict[str, BaseException | None]]:
        """Compile the host kernels of the catalog now (see :meth:`Kernel.compile_host`).

        Every kernel is compiled even if others fail. The builds run in
        subprocesses (``pyccel compile``, the C compiler), so `jobs` threads
        compile `jobs` kernels at a time.

        Parameters
        ----------
        jobs : int or None, optional
            Number of kernels compiled at a time; None uses the number of CPUs.
        on_result : callable, optional
            Called with the kernel name and its result as each kernel finishes
            (in the calling thread), e.g. to report progress.

        Returns
        -------
        dict
            For each kernel name, the result of :meth:`Kernel.compile_host`.

        Raises
        ------
        ValueError
            If `jobs` is not positive.
        """
        if jobs is None:
            jobs = os.cpu_count() or 1
        if jobs < 1:
            raise ValueError(f"jobs must be positive or None, got {jobs}")
        results: dict[str, dict[str, BaseException | None]] = {}
        if jobs == 1 or len(self._kernels) <= 1:
            for name, kernel in self._kernels.items():
                results[name] = kernel.compile_host()
                if on_result is not None:
                    on_result(name, results[name])
            return results
        with ThreadPoolExecutor(max_workers=min(jobs, len(self._kernels))) as pool:
            futures = {
                pool.submit(kernel.compile_host): name
                for name, kernel in self._kernels.items()
            }
            for future in as_completed(futures):
                name = futures[future]
                results[name] = future.result()
                if on_result is not None:
                    on_result(name, results[name])
        return {name: results[name] for name in self._kernels}

    def __getitem__(self, name: str) -> Kernel:
        return self._kernels[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self._kernels)

    def __len__(self) -> int:
        return len(self._kernels)

    def __repr__(self) -> str:
        return (
            f"KernelCatalog({len(self)} kernels, {len(self.without_cuda)} without CUDA)"
        )

    def __str__(self) -> str:
        return self.summary()
