"""CUDA function templates, instantiated for the dtypes of their arguments."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from cunumpy._cuda_kernel import BoundLaunch, CudaKernel
from cunumpy._cuda_launch import _LaunchConfig
from cunumpy._cuda_signature import (
    _TOKEN,
    _VIEW,
    _find_global,
    _normalize_view,
    _split_top_level,
    _template_parameters,
)
from cunumpy._cuda_source import _kernel_name_from_file, _strip_comments

__all__ = [
    "CudaKernelTemplate",
    "cuda_kernel_from_file",
]


def _parameter_name(text: str) -> str:
    """Return the name of a kernel parameter such as ``const T* __restrict__ x``."""
    tokens = _TOKEN.findall(_VIEW.sub(_normalize_view, text))
    words = [t for t in tokens if t != "*" and not t.startswith("[")]
    if not words:
        raise ValueError(f"cannot parse the kernel parameter {text.strip()!r}")
    return words[-1]


def _deduced_from(param: str, type_name: str) -> bool:
    """Return whether the kernel parameter `param` is an array of `type_name`.

    That is a pointer (``T*``, ``const T* __restrict__``) or an array view
    (``Array2D<T>``, ``CArray1D<const T>``).
    """
    for view in _VIEW.finditer(param):
        element = view.group(3).replace("const", "").strip()
        if element == type_name:
            return True
    word = r"(?<![\w:<])" + re.escape(type_name) + r"(?![\w>])"
    return re.search(word + r"\s*(?:const\s*)?\*", param) is not None


class CudaKernelTemplate(_LaunchConfig):
    """A CUDA C function template, instantiated for the dtypes of its arguments.

    Each type parameter of the ``template <...>`` that an array parameter is
    declared with (``T*``, ``const T*``, ``Array2D<T>``) is deduced at every
    call from that argument's dtype: a call with float32 arrays launches
    ``name<float>``, one with float64 arrays ``name<double>``. Each
    instantiation is a :class:`CudaKernel`, created and compiled at its first
    use and then reused, so calls are checked as for a :class:`CudaKernel`.
    Parameters that are not deduced take their value from `template_args` or
    their C++ default (``typename Compute = double``).

    Parameters
    ----------
    source : str
        CUDA C++ source code.
    name : str
        Name of the ``__global__`` function template.
    template_args : mapping of str to Any, optional
        Fixed template arguments by parameter name: C types or dtypes for
        type parameters, ints or bools for non-type parameters. A fixed type
        parameter is not deduced.
    block_size : int or sequence of int, optional
        Threads per block, as for :class:`CudaKernel`.
    n_threads_from : callable or str or None, optional
        The launch size inference, as for :class:`CudaKernel`.
    debug : bool or None, optional
        Debug mode, as for :class:`CudaKernel`.
    check_finite : bool, optional
        Check the arrays for NaN and inf after every launch, as for
        :class:`CudaKernel`.
    **kernel_options
        Passed on to every :class:`CudaKernel` instantiation: ``options``,
        ``include_dirs``, ``source_dir``, ``structs``, ``check_signature``.

    Raises
    ------
    ValueError
        If `name` is not a function template, `template_args` names a
        parameter it does not have, or a parameter is neither deduced, given
        nor defaulted.

    Examples
    --------
    >>> scale = xp.kernels.CudaKernelTemplate('''
    ... template <typename Real>
    ... __global__ void scale(Real* x, Real a, int n) {
    ...     int i = blockIdx.x * blockDim.x + threadIdx.x;
    ...     if (i < n) x[i] *= a;
    ... }''', "scale")
    >>> scale.deduced
    {'Real': 'x'}
    >>> scale.instantiate(Real=np.float32).expression
    'scale<float>'
    >>> scale(cp.ones(4, dtype=np.float32), 2.0, 4)  # doctest: +SKIP
    """

    def __init__(
        self,
        source: str,
        name: str,
        *,
        template_args: Mapping[str, Any] | None = None,
        block_size: int | Sequence[int] = 128,
        n_threads_from: Callable[[tuple[Any, ...]], Any] | str | None = "auto",
        debug: bool | None = None,
        check_finite: bool = False,
        **kernel_options: Any,
    ) -> None:
        self._instances: dict[tuple[np.dtype, ...], CudaKernel] = {}
        self._init_launch(block_size, n_threads_from, debug)
        self._check_finite = bool(check_finite)
        self._source = source
        self._name = name
        self._kernel_options = kernel_options
        template, params = _find_global(_strip_comments(source), name)
        if template is None:
            raise ValueError(
                f"{name!r} is not a function template: use CudaKernel instead",
            )
        self._template = _template_parameters(template)
        names = [p.name for p in self._template]
        fixed = dict(template_args or {})
        unknown = sorted(set(fixed) - set(names))
        if unknown:
            raise ValueError(
                f"{name!r} has no template parameter {', '.join(unknown)}; "
                f"its parameters are {', '.join(names)}",
            )
        self._fixed = fixed
        parameters = [p for p in _split_top_level(params) if p.strip()]
        self._parameter_names = tuple(_parameter_name(p) for p in parameters)
        self._deduced: dict[str, int] = {}
        for param in self._template:
            if not param.is_type or param.name in fixed:
                continue
            index = next(
                (i for i, p in enumerate(parameters) if _deduced_from(p, param.name)),
                None,
            )
            if index is not None:
                self._deduced[param.name] = index
        missing = [
            p.name
            for p in self._template
            if p.name not in fixed and p.name not in self._deduced and p.default is None
        ]
        if missing:
            raise ValueError(
                f"cannot deduce the template parameter {', '.join(missing)} of "
                f"{name!r} from an array argument; pass it in template_args",
            )

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        name: str | None = None,
        *,
        suffix: str | None = None,
        **kwargs: Any,
    ) -> CudaKernelTemplate:
        """Create a kernel template from a CUDA source file.

        The kernel is found as in :meth:`CudaKernel.from_file`.

        Parameters
        ----------
        path : str or Path
            Path of the CUDA source file.
        name : str, optional
            Name of the kernel function template; by default found from the file.
        suffix : str, optional
            Strip exactly this file name suffix to get the default name.
        **kwargs
            Passed on to :class:`CudaKernelTemplate`. The file's directory is
            added to `include_dirs` and is the `source_dir`.

        Returns
        -------
        CudaKernelTemplate
            The kernel template.

        Examples
        --------
        >>> push = xp.kernels.CudaKernelTemplate.from_file("push/push_cuda.cu")  # doctest: +SKIP
        """
        path = Path(path)
        source = path.read_text()
        if name is None:
            name = _kernel_name_from_file(path.name, source, suffix)
        include_dirs = (path.parent, *kwargs.pop("include_dirs", ()))
        kwargs.setdefault("source_dir", path.parent)
        return cls(source, name, include_dirs=include_dirs, **kwargs)

    @property
    def name(self) -> str:
        """Name of the kernel function template."""
        return self._name

    @property
    def source(self) -> str:
        """The CUDA source code."""
        return self._source

    @property
    def template_parameters(self) -> tuple[str, ...]:
        """The names of the template parameters, in order."""
        return tuple(p.name for p in self._template)

    @property
    def deduced(self) -> dict[str, str]:
        """The deduced type parameters and the kernel parameter each is read from."""
        return {t: self._parameter_names[i] for t, i in self._deduced.items()}

    @property
    def parameter_names(self) -> tuple[str, ...]:
        """The names of the kernel parameters, in order."""
        return self._parameter_names

    @property
    def instances(self) -> dict[tuple[np.dtype, ...], CudaKernel]:
        """The instantiations created so far, by the dtypes of the deduced parameters."""
        return dict(self._instances)

    @property
    def is_compiled(self) -> bool:
        """Whether there are instantiations and all of them are compiled."""
        return bool(self._instances) and all(
            k.is_compiled for k in self._instances.values()
        )

    @property
    def check_finite(self) -> bool:
        """Whether every launch checks the arrays for NaN and inf; settable."""
        return self._check_finite

    @check_finite.setter
    def check_finite(self, value: bool) -> None:
        self._check_finite = bool(value)
        for kernel in self._instances.values():
            kernel.check_finite = value

    @_LaunchConfig.n_threads_from.setter
    def n_threads_from(
        self,
        value: Callable[[tuple[Any, ...]], Any] | str | None,
    ) -> None:
        _LaunchConfig.n_threads_from.fset(self, value)
        self._n_threads_spec = value
        for kernel in self._instances.values():
            kernel.n_threads_from = value

    def _instance(self, key: tuple[np.dtype, ...]) -> CudaKernel:
        kernel = self._instances.get(key)
        if kernel is None:
            deduced = dict(zip(self._deduced, key))
            args = [
                self._fixed[p.name]
                if p.name in self._fixed
                else deduced.get(p.name, p.default)
                for p in self._template
            ]
            kernel = CudaKernel(
                self._source,
                self._name,
                template_args=args,
                block_size=self.block_size,
                n_threads_from=self._n_threads_spec,
                debug=self._debug,
                check_finite=self._check_finite,
                **self._kernel_options,
            )
            self._instances[key] = kernel
        return kernel

    def instantiate(self, **types: Any) -> CudaKernel:
        """Return the instantiation for the given deduced type parameters.

        Parameters
        ----------
        **types
            A dtype or C type for each deduced type parameter
            (:attr:`deduced`), by name.

        Returns
        -------
        CudaKernel
            The instantiation, created on first use.

        Raises
        ------
        TypeError
            If a deduced parameter is missing or an unknown one is given.
        """
        if set(types) != set(self._deduced):
            raise TypeError(
                f"{self._name}: pass exactly the deduced type parameters "
                f"({', '.join(self._deduced)}), got ({', '.join(types)})",
            )
        key = tuple(np.dtype(types[t]) for t in self._deduced)
        return self._instance(key)

    def kernel_for(self, *args: Any) -> CudaKernel:
        """Return the instantiation a call with `args` launches.

        Parameters
        ----------
        *args
            The kernel arguments, as for a call.

        Returns
        -------
        CudaKernel
            The instantiation for the dtypes of the arrays the type
            parameters are deduced from, created on first use.

        Raises
        ------
        TypeError
            If there are too few arguments, or an argument a type parameter
            is deduced from has no dtype.
        """
        if len(args) == len(self._parameter_names) and self._deduced:
            try:
                key = tuple(
                    np.dtype(args[index].dtype) for index in self._deduced.values()
                )
            except AttributeError:
                pass
            else:
                return self._instance(key)
        values: list[Any] = []
        for arg in args:
            cuda_args = getattr(arg, "__cuda_args__", None)
            if cuda_args is not None:
                values.extend(cuda_args())
            else:
                values.append(arg)
        if len(values) != len(self._parameter_names):
            raise TypeError(
                f"{self._name}() takes {len(self._parameter_names)} arguments after "
                f"flattening argument objects, got {len(values)}",
            )
        key = []
        for type_name, index in self._deduced.items():
            dtype = getattr(values[index], "dtype", None)
            if dtype is None:
                raise TypeError(
                    f"{self._name}: argument {index} "
                    f"({self._parameter_names[index]}) must be an array, to deduce "
                    f"{type_name} from its dtype; got {type(values[index]).__name__}",
                )
            key.append(np.dtype(dtype))
        return self._instance(tuple(key))

    def compile(self, *, log_stream: Any = None) -> None:
        """Compile the instantiations created so far, else the float64 one.

        Parameters
        ----------
        log_stream : file-like, optional
            Passed on to :meth:`CudaKernel.compile`.
        """
        kernels = list(self._instances.values()) or [
            self.instantiate(**dict.fromkeys(self._deduced, np.float64)),
        ]
        for kernel in kernels:
            kernel.compile(log_stream=log_stream)

    def bind(
        self,
        *args: Any,
        n_threads: int | Sequence[int] | None = None,
        grid: int | Sequence[int] | None = None,
        block: int | Sequence[int] | None = None,
        shared_mem: int = 0,
    ) -> BoundLaunch:
        """Fix the arguments and launch size of repeated launches.

        As :meth:`CudaKernel.bind` on the instantiation for `args`.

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
        """
        return self.kernel_for(*args).bind(
            *args,
            n_threads=n_threads,
            grid=grid,
            block=block,
            shared_mem=shared_mem,
        )

    def __call__(
        self,
        *args: Any,
        n_threads: int | Sequence[int] | None = None,
        grid: int | Sequence[int] | None = None,
        block: int | Sequence[int] | None = None,
        shared_mem: int = 0,
        stream: Any = None,
    ) -> None:
        """Launch the instantiation for the dtypes of `args`.

        As :meth:`CudaKernel.__call__`; the instantiation is created and
        compiled at its first launch.

        Parameters
        ----------
        *args
            Kernel arguments.
        n_threads : int or sequence of int, optional
            Number of threads in 1 to 3 dimensions.
        grid : int or sequence of int, optional
            Number of blocks, instead of `n_threads`.
        block : int or sequence of int, optional
            Block shape for this call, instead of :attr:`block_size`.
        shared_mem : int, optional
            Dynamic shared memory per block in bytes.
        stream : cupy.cuda.Stream, optional
            Stream to launch on; the current stream by default.
        """
        self.kernel_for(*args)(
            *args,
            n_threads=n_threads,
            grid=grid,
            block=block,
            shared_mem=shared_mem,
            stream=stream,
        )

    def __repr__(self) -> str:
        return (
            f"CudaKernelTemplate(name={self._name!r}, "
            f"deduced={self.deduced}, instances={len(self._instances)})"
        )


def cuda_kernel_from_file(
    path: str | Path,
    name: str | None = None,
    **kwargs: Any,
) -> CudaKernel | CudaKernelTemplate:
    """Create a kernel from a CUDA source file: a template if the function is one.

    Parameters
    ----------
    path : str or Path
        Path of the CUDA source file.
    name : str, optional
        Name of the kernel function; by default found from the file.
    **kwargs
        Passed on to :meth:`CudaKernel.from_file` or
        :meth:`CudaKernelTemplate.from_file`.

    Returns
    -------
    CudaKernel or CudaKernelTemplate
        A :class:`CudaKernelTemplate` if the function is a template and
        `template_args` is not a sequence (a fixed instantiation), else a
        :class:`CudaKernel`.

    Examples
    --------
    >>> push = xp.cuda.cuda_kernel_from_file("push/push_cuda.cu")  # doctest: +SKIP
    """
    path = Path(path)
    source = path.read_text()
    if name is None:
        name = _kernel_name_from_file(path.name, source, kwargs.get("suffix"))
    template_args = kwargs.get("template_args")
    template, _ = _find_global(_strip_comments(source), name)
    if template is not None and (
        template_args is None or isinstance(template_args, Mapping)
    ):
        return CudaKernelTemplate.from_file(path, name, **kwargs)
    return CudaKernel.from_file(path, name, **kwargs)
