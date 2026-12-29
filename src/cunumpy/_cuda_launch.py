"""The launch configuration of device kernels: block shape, launch size, debug mode."""

from __future__ import annotations

import math
import typing
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import numpy as np

from cunumpy._cuda_structs import CudaStructArguments, CudaStructValue

# CUDA limit on the number of threads per block
_MAX_THREADS_PER_BLOCK = 1024


def _is_device_array(value: Any) -> bool:
    return hasattr(type(value), "__cuda_array_interface__") or hasattr(
        value,
        "__cuda_array_interface__",
    )


def _array_shapes_in(args: Sequence[Any]) -> Iterator[tuple[int, ...]]:
    """Yield array shapes in argument order, including those in argument objects."""
    for arg in args:
        shape = getattr(arg, "shape", None)
        if shape is not None and hasattr(arg, "dtype"):
            if len(shape) > 0:
                yield tuple(shape)
        elif isinstance(arg, CudaStructArguments) and hasattr(type(arg), "struct"):
            yield from _array_shapes_in(
                [getattr(arg, field.name, None) for field in arg.struct.fields]
            )
        elif isinstance(arg, CudaStructValue):
            yield from _array_shapes_in(
                [arg[field.name] for field in arg.struct.fields]
            )
        elif hasattr(arg, "__cuda_args__"):
            yield from _array_shapes_in(arg.__cuda_args__())


def _first_array_shape(args: Sequence[Any], dimensions: int) -> int | tuple[int, ...]:
    shape = next(_array_shapes_in(args), None)
    if shape is None:
        raise TypeError(
            "inferring n_threads needs an array argument; pass n_threads or grid, "
            "or set n_threads_from to a callable",
        )
    if len(shape) < dimensions:
        raise ValueError(
            f"cannot infer {dimensions}D n_threads from the first array's shape "
            f"{shape}; pass n_threads or grid, or set n_threads_from to a callable",
        )
    return int(shape[0]) if dimensions == 1 else shape[:dimensions]


def _first_array_length(args: tuple[Any, ...]) -> int:
    """Return the first axis of the first array (``n_threads_from="first_array"``)."""
    return typing.cast(int, _first_array_shape(args, 1))


def _last_axis_length(args: tuple[Any, ...]) -> int:
    """Return the last axis of the first array (``n_threads_from="last_axis"``)."""
    shape = next(_array_shapes_in(args), None)
    if shape is None:
        raise TypeError(
            "inferring n_threads needs an array argument; pass n_threads or grid, "
            "or set n_threads_from to a callable",
        )
    return int(shape[-1])


def _as_shape(value: int | Sequence[int], what: str) -> tuple[int, ...]:
    shape = (value,) if isinstance(value, (int, np.integer)) else tuple(value)
    if not 1 <= len(shape) <= 3:
        raise ValueError(f"{what} must have 1 to 3 dimensions, got {shape}")
    return tuple(int(n) for n in shape)


def _device_arrays_in(args: Sequence[Any]) -> Iterator[tuple[str, Any]]:
    """Yield ``(label, array)`` for every device array among the arguments."""
    for index, arg in enumerate(args):
        label = f"argument {index}"
        if _is_device_array(arg):
            yield label, arg
        elif isinstance(arg, CudaStructArguments) and hasattr(type(arg), "struct"):
            for field in arg.struct.fields:
                value = getattr(arg, field.name, None)
                if _is_device_array(value):
                    yield f"{label}.{field.name}", value
        elif isinstance(arg, CudaStructValue):
            for field in arg.struct.fields:
                value = arg[field.name]
                if _is_device_array(value):
                    yield f"{label}.{field.name}", value
        elif hasattr(arg, "__cuda_args__"):
            for j, value in enumerate(arg.__cuda_args__()):
                if _is_device_array(value):
                    yield f"{label}[{j}]", value


def _is_capturing(stream: Any) -> bool:
    """Whether `stream` is being captured into a CUDA graph."""
    is_capturing = getattr(stream, "is_capturing", None)
    if is_capturing is None:
        return False
    try:
        return bool(is_capturing())
    except Exception:  # noqa: BLE001 - e.g. the legacy null stream cannot capture
        return False


class _LaunchConfig:
    """The launch configuration of a device kernel: block shape, launch size, debug mode.

    Shared by :class:`~cunumpy.kernels.CudaKernel` and the Python device kernels
    (:class:`~cunumpy.kernels.CupyJitKernel`, :class:`~cunumpy.kernels.NumbaCudaKernel`),
    so that all of them take the same launch keywords.
    """

    _block: tuple[int, ...]
    _debug: bool | None

    @staticmethod
    def _check_block(block: tuple[int, ...]) -> tuple[int, ...]:
        if any(n <= 0 for n in block):
            raise ValueError(f"block sizes must be positive, got {block}")
        if math.prod(block) > _MAX_THREADS_PER_BLOCK:
            raise ValueError(
                f"a block has at most {_MAX_THREADS_PER_BLOCK} threads, got "
                f"{block} = {math.prod(block)}",
            )
        return block

    def _init_launch(
        self,
        block_size: int | Sequence[int],
        n_threads_from: Callable[[tuple[Any, ...]], Any] | str | None,
        debug: bool | None,
    ) -> None:
        self._block = self._check_block(_as_shape(block_size, "block_size"))
        self.n_threads_from = n_threads_from
        self._debug = None if debug is None else bool(debug)

    @property
    def block_size(self) -> int | tuple[int, ...]:
        """The threads per block: an integer for 1D blocks, else a tuple."""
        return self._block[0] if len(self._block) == 1 else self._block

    @property
    def debug(self) -> bool | None:
        """The kernel's debug setting: True, False, or None for the global one."""
        return self._debug

    def debug_active(self) -> bool:
        """Return whether debug mode applies to this kernel now.

        Returns
        -------
        bool
            The kernel's own `debug` setting, else the current global one
            (:func:`~cunumpy.cuda.get_cuda_debug`).
        """
        if self._debug is not None:
            return self._debug
        from cunumpy._device import get_cuda_debug

        return get_cuda_debug()

    @property
    def n_threads_from(self) -> Callable[[tuple[Any, ...]], Any] | None:
        """The launch size inference: a callable of the argument tuple, or None; settable as in the constructor."""
        return self._n_threads_from

    def _default_n_threads(self, args: tuple[Any, ...]) -> int | tuple[int, ...]:
        return _first_array_shape(args, len(self._block))

    @n_threads_from.setter
    def n_threads_from(
        self,
        value: Callable[[tuple[Any, ...]], Any] | str | None,
    ) -> None:
        automatic = isinstance(value, str) and value == "auto"
        if automatic:
            value = self._default_n_threads
        elif isinstance(value, str) and value == "first_array":
            value = _first_array_length
        elif isinstance(value, str) and value == "last_axis":
            value = _last_axis_length
        if value is not None and not callable(value):
            raise TypeError(
                "n_threads_from must be callable, 'auto', 'first_array', "
                "'last_axis' or None"
            )
        self._automatic_threads = automatic
        self._n_threads_from = value

    def launch_shape(
        self,
        n_threads: int | Sequence[int] | None = None,
        *,
        grid: int | Sequence[int] | None = None,
        block: int | Sequence[int] | None = None,
        args: Sequence[Any] | None = None,
    ) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """Return the ``(grid, block)`` a call with these launch arguments uses.

        Parameters
        ----------
        n_threads : int or sequence of int, optional
            Number of threads, as for :meth:`~cunumpy.kernels.CudaKernel.__call__`.
        grid : int or sequence of int, optional
            Number of blocks, instead of `n_threads`.
        block : int or sequence of int, optional
            Block shape, instead of :attr:`block_size`.
        args : sequence, optional
            Call arguments, to infer the launch size (:attr:`n_threads_from`)
            when neither `n_threads` nor `grid` is given.

        Returns
        -------
        tuple of (tuple of int, tuple of int)
            The grid and block shapes. A grid with a zero dimension launches
            nothing.

        Raises
        ------
        TypeError
            If not exactly one of `n_threads` and `grid` is given or inferred.

        Examples
        --------
        >>> kernel = xp.kernels.CudaKernel(
        ...     'extern "C" __global__ void f(double* a) {}', "f", block_size=(16, 16))
        >>> kernel.launch_shape((100, 50))
        ((7, 4), (16, 16))
        """
        block_shape = (
            self._block
            if block is None
            else self._check_block(_as_shape(block, "block"))
        )
        if n_threads is None and grid is None and args is not None:
            if self._automatic_threads:
                n_threads = _first_array_shape(args, len(block_shape))
            elif self._n_threads_from is not None:
                n_threads = self._n_threads_from(tuple(args))
        if (n_threads is None) == (grid is None):
            raise TypeError("pass exactly one of n_threads and grid")

        if grid is not None:
            grid_shape = _as_shape(grid, "grid")
            if any(n < 0 for n in grid_shape):
                raise ValueError(f"grid must be non-negative, got {grid_shape}")
            return grid_shape, block_shape

        threads = _as_shape(n_threads, "n_threads")
        if any(n < 0 for n in threads):
            raise ValueError(f"n_threads must be non-negative, got {threads}")
        if len(block_shape) != len(threads):
            if len(block_shape) != 1:
                raise ValueError(
                    f"block {block_shape} and n_threads {threads} have different "
                    "numbers of dimensions",
                )
            block_shape = block_shape + (1,) * (len(threads) - 1)
        grid_shape = tuple((n + b - 1) // b for n, b in zip(threads, block_shape))
        return grid_shape, block_shape
