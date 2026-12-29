"""Parse the signature of a ``__global__`` function into checked parameters."""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from cunumpy._cuda_source import _strip_comments

if TYPE_CHECKING:
    from cunumpy._cuda_structs import CudaStruct

__all__ = [
    "CudaParameter",
    "ctype_of",
    "parse_cuda_signature",
]


class CudaParameter(NamedTuple):
    """One parameter of a CUDA kernel signature, or one field of a struct.

    Returned by :func:`~cunumpy.cuda.parse_cuda_signature`.

    Attributes
    ----------
    name : str
        Parameter name.
    ctype : str
        C type without qualifiers or ``*``, e.g. ``"double"`` or
        ``"Array2D<double>"``.
    dtype : numpy.dtype or None
        Dtype of the value, of the pointed-to or viewed elements, or the
        structured dtype of a struct; None for ``void*``.
    pointer : bool
        Whether the parameter is a pointer (a device array).
    struct : CudaStruct or None
        The struct type, for a struct passed by value.
    view_ndim : int or None
        Number of dimensions of an array view (``Array1D<T>`` to
        ``Array16D<T>``, ``CArray1D<T>`` to ``CArray16D<T>``).
    contiguous : bool
        Whether the array view is C-contiguous (``CArray2D<T>``): packed
        without strides, takes C-contiguous arrays only.

    Examples
    --------
    >>> source = 'extern "C" __global__ void f(const double* x, int n) {}'
    >>> x, n = xp.cuda.parse_cuda_signature(source, "f")
    >>> x.ctype, x.dtype, x.pointer
    ('double', dtype('float64'), True)
    """

    name: str
    ctype: str
    dtype: np.dtype | None
    pointer: bool
    struct: CudaStruct | None = None
    view_ndim: int | None = None
    contiguous: bool = False


# C types (after removing qualifiers) and their NumPy dtypes. ``long`` is 64 bit,
# as on Linux (LP64), the platform CUDA runs on in practice.
_CTYPES = {
    "bool": np.bool_,
    "char": np.int8,
    "signed char": np.int8,
    "unsigned char": np.uint8,
    "short": np.int16,
    "short int": np.int16,
    "unsigned short": np.uint16,
    "unsigned short int": np.uint16,
    "int": np.int32,
    "signed": np.int32,
    "signed int": np.int32,
    "unsigned": np.uint32,
    "unsigned int": np.uint32,
    "long": np.int64,
    "long int": np.int64,
    "long long": np.int64,
    "long long int": np.int64,
    "unsigned long": np.uint64,
    "unsigned long int": np.uint64,
    "unsigned long long": np.uint64,
    "unsigned long long int": np.uint64,
    "int8_t": np.int8,
    "int16_t": np.int16,
    "int32_t": np.int32,
    "int64_t": np.int64,
    "uint8_t": np.uint8,
    "uint16_t": np.uint16,
    "uint32_t": np.uint32,
    "uint64_t": np.uint64,
    "size_t": np.uint64,
    "ptrdiff_t": np.int64,
    "ssize_t": np.int64,
    "float": np.float32,
    "double": np.float64,
    "complex<float>": np.complex64,
    "complex<double>": np.complex128,
}

# The C type used for each NumPy dtype, see ctype_of()
_CTYPE_OF = {
    np.dtype(np.bool_): "bool",
    np.dtype(np.int8): "signed char",
    np.dtype(np.uint8): "unsigned char",
    np.dtype(np.int16): "short",
    np.dtype(np.uint16): "unsigned short",
    np.dtype(np.int32): "int",
    np.dtype(np.uint32): "unsigned int",
    np.dtype(np.int64): "long long",
    np.dtype(np.uint64): "unsigned long long",
    np.dtype(np.float32): "float",
    np.dtype(np.float64): "double",
    np.dtype(np.complex64): "complex<float>",
    np.dtype(np.complex128): "complex<double>",
}

_QUALIFIERS = {"const", "volatile", "__restrict__", "__restrict", "restrict"}

_COMPLEX = re.compile(r"(?:(?:thrust|cuda::std)::)?complex\s*<\s*(float|double)\s*>")
# Array1D<T> to Array16D<T> and CArray1D<T> to CArray16D<T> (cunumpy/array_view.cuh),
# T a scalar type of _CTYPES
_VIEW = re.compile(r"\b(C?)Array([1-9]|1[0-6])D\s*<((?:[^<>]|complex<[^<>]*>)+?)>")
_TOKEN = re.compile(
    r"C?Array(?:[1-9]|1[0-6])D<[^<>]*(?:<[^<>]*>[^<>]*)?>|complex<(?:float|double)>"
    r"|[A-Za-z_]\w*|\*|\[\s*\]",
)


def _normalize_view(match: re.Match) -> str:
    """Normalize a view type: ``Array2D< const double >`` -> ``Array2D<double>``."""
    words = [w for w in match.group(3).split() if w not in _QUALIFIERS]
    return f"{match.group(1)}Array{match.group(2)}D<{' '.join(words)}>"


def ctype_of(dtype: Any) -> str:
    """Return the C type of a NumPy dtype.

    Useful to generate CUDA source or template arguments for a dtype. Complex
    dtypes map to ``complex<float>``/``complex<double>`` (include
    ``<cupy/complex.cuh>`` in the source).

    Parameters
    ----------
    dtype : dtype-like
        A boolean, integer, floating-point or complex dtype.

    Returns
    -------
    str
        The C type, e.g. ``"double"`` or ``"long long"``.

    Raises
    ------
    ValueError
        If the dtype has no C type.

    Examples
    --------
    >>> xp.cuda.ctype_of(np.float64), xp.cuda.ctype_of(np.int64)
    ('double', 'long long')
    """
    try:
        return _CTYPE_OF[np.dtype(dtype)]
    except (KeyError, TypeError):
        raise ValueError(f"no C type for dtype {dtype!r}") from None


def _parse_parameter(
    text: str,
    structs: dict[str, CudaStruct] | None = None,
) -> CudaParameter:
    text = _COMPLEX.sub(lambda m: f"complex<{m.group(1)}>", text)
    text = _VIEW.sub(_normalize_view, text)
    tokens = _TOKEN.findall(text)
    pointers = sum(1 for t in tokens if t == "*" or t.startswith("["))
    words = [t for t in tokens if t != "*" and not t.startswith("[")]
    words = [t for t in words if t not in _QUALIFIERS]
    if words[:1] == ["struct"]:
        words = words[1:]
    if len(words) < 2:
        raise ValueError(f"cannot parse the kernel parameter {text.strip()!r}")
    name, ctype = words[-1], " ".join(words[:-1])

    if structs and ctype in structs:
        if pointers:
            raise ValueError(
                f"cannot check the kernel parameter {text.strip()!r}: structs can "
                "only be passed by value",
            )
        struct = structs[ctype]
        return CudaParameter(name, ctype, struct.dtype, False, struct)
    view = _VIEW.fullmatch(ctype)
    if view is not None:
        element = view.group(3)
        if pointers or element not in _CTYPES:
            raise ValueError(
                f"cannot check the kernel parameter {text.strip()!r}: array views "
                f"take a scalar element type and are passed by value",
            )
        ndim = int(view.group(2))
        dtype = np.dtype(_CTYPES[element])
        return CudaParameter(name, ctype, dtype, False, None, ndim, bool(view.group(1)))
    if ctype == "void" and pointers == 1:
        return CudaParameter(name, ctype, None, True)
    if pointers > 1 or ctype not in _CTYPES:
        raise ValueError(
            f"cannot check the kernel parameter {text.strip()!r}: unsupported type "
            f"{ctype + '*' * pointers!r}",
        )
    return CudaParameter(name, ctype, np.dtype(_CTYPES[ctype]), pointers == 1)


def _split_top_level(text: str) -> list[str]:
    """Split at commas that are not inside ``<...>`` (e.g. ``complex<double>``)."""
    parts, depth, current = [], 0, []
    for char in text:
        if char == "<":
            depth += 1
        elif char == ">":
            depth -= 1
        elif char == "," and depth == 0:
            parts.append("".join(current))
            current = []
            continue
        current.append(char)
    parts.append("".join(current))
    return parts


def _template_arg(value: Any) -> str:
    """Return a template argument as C++ source: a C type for dtypes, else a literal."""
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    return ctype_of(value)


class _TemplateParameter(NamedTuple):
    """A parameter of a ``template <...>`` list."""

    is_type: bool
    name: str
    default: str | None


def _template_parameters(text: str) -> tuple[_TemplateParameter, ...]:
    """Parse a template parameter list such as ``typename T, int N = 3``."""
    parameters = []
    for part in _split_top_level(text):
        part = part.strip()
        if not part:
            continue
        head, equals, default = part.partition("=")
        words = head.split()
        if len(words) < 2 or "..." in head:
            raise ValueError(f"cannot parse the template parameter {part!r}")
        parameters.append(
            _TemplateParameter(
                words[0] in ("typename", "class"),
                words[-1],
                default.strip() if equals else None,
            ),
        )
    return tuple(parameters)


def _find_global(code: str, name: str) -> tuple[str | None, str]:
    """Return the template parameter list (None if no template) and parameter list of `name`."""
    pattern = r"(?:template\s*<(?P<template>[^{};]*?)>\s*)?__global__\s+void\s+"
    match = re.search(pattern + re.escape(name) + r"\s*\(", code)
    if match is None:
        raise ValueError(f"no __global__ function {name!r} found in the CUDA source")

    depth, start = 1, match.end()
    for pos in range(start, len(code)):
        if code[pos] == "(":
            depth += 1
        elif code[pos] == ")":
            depth -= 1
            if depth == 0:
                break
    else:
        raise ValueError(f"unbalanced parentheses in the signature of {name!r}")
    return match.group("template"), code[start:pos].strip()


def parse_cuda_signature(
    source: str,
    name: str,
    *,
    structs: Iterable[CudaStruct] = (),
    template_args: Sequence[Any] | None = None,
) -> tuple[CudaParameter, ...]:
    """Parse the parameters of a ``__global__`` function.

    C types map to dtypes as on Linux (LP64): ``int`` is int32, ``long`` and
    ``long long`` are int64.

    Parameters
    ----------
    source : str
        CUDA C source code.
    name : str
        Name of the ``__global__`` function.
    structs : iterable of CudaStruct, optional
        Struct types that may appear as parameters (by value). A definition
        of the struct in `source` must match.
    template_args : sequence, optional
        Template arguments if `name` is a function template: C types or
        dtypes (see :func:`~cunumpy.cuda.ctype_of`) for type parameters,
        ints or bools for non-type parameters.

    Returns
    -------
    tuple of CudaParameter
        The parameters, in order.

    Raises
    ------
    ValueError
        If there is no such function, `template_args` do not fit, a struct
        definition does not match its :class:`~cunumpy.arguments.CudaStruct`,
        or a parameter type cannot be checked (e.g. a macro or ``double**``).

    Examples
    --------
    >>> source = '''
    ... template <typename T>
    ... __global__ void scale(T* x, T factor, int n) {}'''
    >>> [(p.name, p.ctype, p.pointer) for p in xp.cuda.parse_cuda_signature(
    ...     source, "scale", template_args=[np.float32])]
    [('x', 'float', True), ('factor', 'float', False), ('n', 'int', False)]
    """
    code = _strip_comments(source)
    structs = {s.name: s for s in structs}
    for struct in structs.values():
        struct.check_source(code)

    template, params = _find_global(code, name)
    if template is not None:
        template_params = _template_parameters(template)
        given = () if template_args is None else tuple(template_args)
        required = max(
            (i + 1 for i, p in enumerate(template_params) if p.default is None),
            default=0,
        )
        if not required <= len(given) <= len(template_params):
            raise ValueError(
                f"{name!r} is a template with {len(template_params)} parameters "
                f"({required} without a default); pass them as template_args",
            )
        values = given + tuple(p.default for p in template_params[len(given) :])
        # backwards, so that a default naming an earlier parameter is replaced too
        for param, value in reversed(list(zip(template_params, values))):
            if param.is_type:
                params = re.sub(
                    r"\b" + re.escape(param.name) + r"\b",
                    _template_arg(value),
                    params,
                )
    elif template_args:
        raise ValueError(f"{name!r} is not a template, but template_args were given")

    if params in ("", "void"):
        return ()
    return tuple(_parse_parameter(p, structs) for p in _split_top_level(params))


def _max_view_ndim(params: Iterable[CudaParameter]) -> int:
    """Return the largest `view_ndim` among `params` and their struct fields (0 if none)."""
    best = 0
    for p in params:
        if p.view_ndim is not None:
            best = max(best, p.view_ndim)
        if p.struct is not None:
            best = max(best, _max_view_ndim(p.struct.fields))
    return best
