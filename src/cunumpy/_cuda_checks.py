"""Check and cast the arguments of a CUDA kernel against its parsed parameters."""

from __future__ import annotations

import sys
from collections.abc import Callable
from typing import Any

import numpy as np

from cunumpy._cuda_signature import CudaParameter


def _view_dtype(ndim: int, contiguous: bool = False) -> np.dtype:
    """Return the structured dtype of ``Array<ndim>D<T>`` (no strides if `contiguous`)."""
    fields = [("data", np.uint64), ("shape", np.int64, (ndim,))]
    if not contiguous:
        fields.append(("strides", np.int64, (ndim,)))
    return np.dtype(fields, align=True)


def _describe(param: CudaParameter, index: int) -> str:
    ctype = param.ctype + ("*" if param.pointer else "")
    return f"argument {index} ({ctype} {param.name})"


def _current_device_id() -> int | None:
    """Return the current CUDA device id, or None if CuPy was never imported."""
    cp = sys.modules.get("cupy")
    if cp is None:
        return None
    try:
        return int(cp.cuda.runtime.getDevice())
    except Exception:  # noqa: BLE001 - no device check without a working runtime
        return None


def _check_device_array(param: CudaParameter, index: int, value: Any) -> None:
    """Raise unless `value` is a device array of the declared dtype on the current device."""
    # checked on the class: on the instance, CuPy builds the whole interface dict
    if not hasattr(type(value), "__cuda_array_interface__") and not hasattr(
        value,
        "__cuda_array_interface__",
    ):
        raise TypeError(
            f"{_describe(param, index)} must be a CuPy array, got "
            f"{type(value).__name__}; arrays are never copied to the device",
        )
    if param.dtype is not None and value.dtype != param.dtype:
        raise TypeError(
            f"{_describe(param, index)} must have dtype {param.dtype}, got "
            f"{value.dtype}",
        )
    # an array on another GPU: the kernel would read a foreign address, which
    # neither cupy.RawKernel nor the struct packing notices
    device_id = getattr(getattr(value, "device", None), "id", None)
    if device_id is not None:
        current = _current_device_id()
        if current is not None and device_id != current:
            raise ValueError(
                f"{_describe(param, index)} is on CUDA device {device_id}, but the "
                f"current device is {current}; kernels only take arrays of the "
                "current device (see cunumpy.cuda.bind_local_device)",
            )


def _pointer_checker(param: CudaParameter, index: int) -> Callable[[Any], Any]:
    """Checker for a pointer parameter: a C-contiguous device array of the dtype."""

    def check(value: Any) -> Any:
        _check_device_array(param, index, value)
        # the kernel reads the pointer as a flat buffer: a non-contiguous view
        # (e.g. a[:, 0:3]) would give silently wrong results
        flags = getattr(value, "flags", None)
        if flags is not None and not flags.c_contiguous:
            raise TypeError(
                f"{_describe(param, index)} must be C-contiguous: a non-contiguous "
                f"view (e.g. a[:, 0:3]) would be read as a flat buffer; use "
                f"cupy.ascontiguousarray or cunumpy.as_device_array",
            )
        return value

    return check


def _view_checker(param: CudaParameter, index: int) -> Callable[[Any], Any]:
    """Checker for an array view: packs pointer, shape and strides (in elements)."""
    ndim = param.view_ndim
    contiguous = param.contiguous
    dtype = _view_dtype(ndim, contiguous)

    def check(value: Any) -> Any:
        _check_device_array(param, index, value)
        if value.ndim != ndim:
            raise TypeError(
                f"{_describe(param, index)} must be a {ndim}D array, got {value.ndim}D",
            )
        if contiguous:
            flags = getattr(value, "flags", None)
            if flags is not None and not flags.c_contiguous:
                raise TypeError(
                    f"{_describe(param, index)} must be C-contiguous: got a view "
                    f"with strides {tuple(value.strides)}; declare the parameter "
                    f"as Array{ndim}D to take strided views, or pass "
                    f"cupy.ascontiguousarray(...) and copy the result back",
                )
            packed = np.zeros((), dtype=dtype)
            packed["data"] = value.data.ptr
            packed["shape"] = value.shape
            return packed[()]
        itemsize = value.dtype.itemsize
        strides = [s // itemsize for s in value.strides]
        if any(s * itemsize != stride for s, stride in zip(strides, value.strides)):
            raise TypeError(
                f"{_describe(param, index)}: strides {tuple(value.strides)} are not "
                f"multiples of the element size {itemsize}",
            )
        packed = np.zeros((), dtype=dtype)
        packed["data"] = value.data.ptr
        packed["shape"] = value.shape
        packed["strides"] = strides
        return packed[()]

    return check


def _scalar_checker(param: CudaParameter, index: int) -> Callable[[Any], Any]:
    """Checker for a scalar parameter: casts to the declared type, or raises."""
    dtype = param.dtype
    kind = dtype.kind
    scalar_type = dtype.type
    if kind in "iu":
        info = np.iinfo(dtype)
        low, high = int(info.min), int(info.max)

    def cast_int(value: int) -> Any:
        if kind in "iu":
            if not low <= value <= high:
                raise OverflowError(
                    f"{_describe(param, index)}: {value} is out of range "
                    f"[{low}, {high}]",
                )
            return scalar_type(value)
        if kind in "fc":
            return scalar_type(value)
        raise TypeError(
            f"{_describe(param, index)} cannot take a value of type "
            f"{type(value).__name__}",
        )

    def check(value: Any) -> Any:
        value_type = type(value)
        # fast paths for the common cases
        if value_type is scalar_type:
            return value
        if value_type is int:
            return cast_int(value)
        if value_type is float and kind in "fc":
            return scalar_type(value)

        if isinstance(value, np.generic):
            if value.dtype == dtype:
                return value
            if isinstance(value, np.integer) and kind in "iuf":
                # by value, like a Python int: np.int64(5) fits an int parameter
                return cast_int(int(value))
            if np.can_cast(value.dtype, dtype, casting="safe"):
                return scalar_type(value)
            raise TypeError(
                f"{_describe(param, index)} cannot take a {value.dtype} scalar "
                f"without losing information",
            )
        # bool is a subclass of int, but must not be cast like one
        is_bool = isinstance(value, bool)
        if is_bool and kind in "biu":
            return scalar_type(value)
        if isinstance(value, int) and not is_bool:
            return cast_int(int(value))
        if isinstance(value, float) and kind in "fc":
            return scalar_type(value)
        if isinstance(value, complex) and kind == "c":
            return scalar_type(value)
        raise TypeError(
            f"{_describe(param, index)} cannot take a value of type "
            f"{value_type.__name__}",
        )

    return check


def _struct_checker(param: CudaParameter, index: int) -> Callable[[Any], Any]:
    """Checker for a struct parameter: a packed value of that struct type."""
    dtype = param.dtype

    def check(value: Any) -> Any:
        if isinstance(value, np.void) and value.dtype == dtype:
            return value
        raise TypeError(
            f"{_describe(param, index)} must be a value of struct {param.ctype} "
            f"(created with that CudaStruct), got {type(value).__name__}",
        )

    return check


def _checker(param: CudaParameter, index: int) -> Callable[[Any], Any]:
    if param.struct is not None:
        return _struct_checker(param, index)
    if param.view_ndim is not None:
        return _view_checker(param, index)
    if param.pointer:
        return _pointer_checker(param, index)
    return _scalar_checker(param, index)


def _field_dtype(field: CudaParameter) -> np.dtype:
    """Return the dtype of a struct field (pointers are stored as addresses)."""
    if field.pointer:
        return np.dtype(np.uint64)
    if field.view_ndim is not None:
        return _view_dtype(field.view_ndim, field.contiguous)
    return field.dtype
