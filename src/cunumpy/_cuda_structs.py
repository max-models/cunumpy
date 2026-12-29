"""Argument objects of CUDA kernels: flattened groups and C structs by value."""

from __future__ import annotations

import ast
import inspect
import re
import typing
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from cunumpy._cuda_checks import _checker, _field_dtype
from cunumpy._cuda_signature import CudaParameter, _parse_parameter
from cunumpy._cuda_source import _ARRAY_VIEW_INCLUDE, _strip_comments

__all__ = [
    "CudaArguments",
    "CudaStruct",
    "CudaStructArguments",
    "CudaStructValue",
    "write_cuda_header",
]


class CudaArguments:
    """Base class for objects passed to a CUDA kernel as several arguments.

    A :class:`~cunumpy.kernels.CudaKernel` replaces every argument that has a
    ``__cuda_args__()`` method by the values it returns, in order. Subclassing
    is optional: any object with ``__cuda_args__()`` is flattened. See
    :doc:`/kernels/arguments`.

    Parameters
    ----------
    *values
        The kernel arguments this object stands for (CuPy arrays and
        scalars), in the order of the kernel signature.

    Examples
    --------
    >>> class Particles(xp.arguments.CudaArguments):
    ...     def __init__(self, positions, velocities):
    ...         super().__init__(positions, velocities, positions.shape[0])
    >>> Particles(np.zeros(3), np.ones(3)).__cuda_args__()
    (array([0., 0., 0.]), array([1., 1., 1.]), 3)
    >>> kernel(dt, Particles(x, v))  # doctest: +SKIP
    """

    def __init__(self, *values: Any) -> None:
        self._cuda_args = tuple(values)

    def __cuda_args__(self) -> tuple[Any, ...]:
        """Return the kernel arguments this object stands for."""
        return self._cuda_args


# pyccel scalar annotations and their C types; ``int`` is set by ``int_type``
_PYCCEL_SCALARS = {
    "float": "double",
    "float64": "double",
    "float32": "float",
    "bool": "bool",
    "int64": "long long",
    "int32": "int",
    "int16": "short",
    "int8": "signed char",
    "complex": "complex<double>",
    "complex128": "complex<double>",
    "complex64": "complex<float>",
}
_PYCCEL_ANNOTATION = re.compile(
    r"^(?:(?:typing\.)?Final\s*\[\s*)?(?:const\s+)?(?P<scalar>\w+)\s*"
    r"(?:\[(?P<dims>[\s:,]*)\])?\s*\]?$",
)


def _pyccel_ctype(annotation: Any, scalars: Mapping[str, str], what: str) -> str:
    """Return the C type of a pyccel-style annotation, e.g. ``"float[:, :]"``."""
    if annotation is inspect.Parameter.empty:
        raise ValueError(f"{what} has no type annotation")
    if typing.get_origin(annotation) is typing.Final:
        (annotation,) = typing.get_args(annotation)
    if isinstance(annotation, typing.ForwardRef):
        annotation = annotation.__forward_arg__
    if isinstance(annotation, str):
        # with `from __future__ import annotations`, 'float[:]' arrives quoted:
        # "'float[:]'" (and Final['float[:]'] as one string), as in _annotation_text
        text = annotation.replace("'", "").replace('"', "")
        match = _PYCCEL_ANNOTATION.match(text.strip())
        if match is None:
            raise ValueError(f"{what}: cannot parse the annotation {annotation!r}")
        scalar, dims = match.group("scalar"), match.group("dims")
        ndim = 0 if dims is None else len(dims.split(","))
    elif annotation in (int, float, bool, complex):
        scalar, ndim = annotation.__name__, 0
    elif isinstance(annotation, type) and issubclass(annotation, np.generic):
        scalar, ndim = np.dtype(annotation).name, 0
    else:
        raise ValueError(f"{what}: unsupported annotation {annotation!r}")
    if scalar not in scalars:
        raise ValueError(
            f"{what}: unsupported scalar type {scalar!r} in {annotation!r}",
        )
    ctype = scalars[scalar]
    if ndim == 0:
        return ctype
    if ndim > 16:
        raise ValueError(f"{what}: arrays have at most 16 dimensions, got {ndim}")
    return f"Array{ndim}D<{ctype}>"


def _apply_contiguous(
    fields: list[tuple[str, str]],
    contiguous: bool | Iterable[str],
    what: str,
) -> list[tuple[str, str]]:
    """Make all array fields, or the named ones, ``CArray<n>D<T>``."""
    if contiguous is True:
        names = {f for f, ctype in fields if ctype.startswith("Array")}
    elif contiguous is False:
        return fields
    else:
        names = {contiguous} if isinstance(contiguous, str) else set(contiguous)
        arrays = {f for f, ctype in fields if ctype.startswith("Array")}
        if names - arrays:
            raise ValueError(
                f"{what}: contiguous names {sorted(names - arrays)} that are not "
                f"array fields (array fields: {sorted(arrays)})",
            )
    return [(f, f"C{ctype}" if f in names else ctype) for f, ctype in fields]


def _header_guard(name: str) -> str:
    guard = re.sub(r"\W", "_", name).upper().strip("_")
    return guard if re.match(r"[A-Z_]", guard) else f"_{guard}"


def _header_source(
    structs: Sequence[CudaStruct],
    guard: str,
    includes: Iterable[str],
) -> str:
    includes = list(includes)
    if any(f.view_ndim is not None for s in structs for f in s.fields):
        includes.insert(0, _ARRAY_VIEW_INCLUDE)
    lines = [
        "// Generated by cunumpy.arguments.CudaStruct from the Python definition; do not edit.",
        f"#ifndef {guard}",
        f"#define {guard}",
        "",
    ]
    if includes:
        lines += [
            inc if inc.startswith("#include") else f'#include "{inc}"'
            for inc in includes
        ] + [""]
    for struct in structs:
        lines += [struct.declaration]
    lines += [f"#endif  // {guard}", ""]
    return "\n".join(lines)


def _read_python_source(source: str | Path) -> tuple[str, str]:
    """Return ``(text, description)`` of a Python source given as a path or as code."""
    if isinstance(source, Path) or (
        "\n" not in source and source.strip().endswith(".py")
    ):
        path = Path(source)
        return path.read_text(), str(path)
    return str(source), "<source>"


def _find_init(tree: ast.Module, class_name: str, where: str) -> ast.FunctionDef:
    """Return the ``__init__`` of the class `class_name` in a parsed module."""
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "__init__":
                    return item
            raise ValueError(f"class {class_name!r} in {where} has no __init__")
    raise ValueError(f"no class {class_name!r} in {where}")


def _stored_parameters(init: ast.FunctionDef) -> dict[str, str]:
    """Return ``{parameter: attribute}`` for ``self.<attribute> = <parameter>``."""
    stored: dict[str, str] = {}
    for node in ast.walk(init):
        targets: list[ast.expr] = []
        if isinstance(node, ast.Assign):
            targets, value = list(node.targets), node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = [node.target], node.value
        else:
            continue
        if not isinstance(value, ast.Name):
            continue
        for target in targets:
            if (
                isinstance(target, ast.Attribute)
                and isinstance(target.value, ast.Name)
                and target.value.id == "self"
            ):
                stored.setdefault(value.id, target.attr)
    return stored


def _annotation_text(annotation: ast.expr) -> str:
    """Return the pyccel-style annotation string of a parsed annotation."""
    if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
        return annotation.value
    text = ast.unparse(annotation)
    # Final['float[:]'] -> float[:] (the quotes come from the string annotation)
    return text.replace("'", "").replace('"', "")


class CudaStruct:
    """A C struct type passed to CUDA kernels by value.

    Defines the struct once: :attr:`declaration` is its C definition, and
    calling the struct packs values into a :class:`CudaStructValue` with the C
    memory layout (pointers stored as device addresses). Kernels created with
    ``structs=[...]`` check that they get a value of this struct and that a
    definition in their source matches. See :doc:`/kernels/arguments`.

    Parameters
    ----------
    name : str
        Name of the struct type in C.
    fields : sequence of (str, str)
        ``(field name, C type)`` pairs in order, e.g. ``("x", "double*")``.
        Scalars, pointers to scalars (or ``void*``), and array views
        ``Array1D<T>`` to ``Array16D<T>`` (packed as pointer, shape and
        strides in elements) or C-contiguous ``CArray1D<T>`` to
        ``CArray16D<T>`` are supported.

    Raises
    ------
    ValueError
        If the name is not a C identifier, a field type is not supported or
        field names repeat.

    Examples
    --------
    >>> Vec = xp.arguments.CudaStruct("Vec", [("data", "double*"), ("n", "int")])
    >>> print(Vec.declaration, end="")
    struct Vec {
        double* data;
        int n;
    };
    >>> source = Vec.declaration + r'''
    ... extern "C" __global__ void scale(Vec v, double a) {
    ...     int i = blockDim.x * blockIdx.x + threadIdx.x;
    ...     if (i < v.n) v.data[i] *= a;
    ... }'''
    >>> scale = xp.kernels.CudaKernel(source, "scale", structs=[Vec])
    >>> scale(Vec(data=x, n=x.size), 2.0)  # doctest: +SKIP
    """

    def __init__(self, name: str, fields: Sequence[tuple[str, str]]) -> None:
        if not re.fullmatch(r"[A-Za-z_]\w*", name):
            raise ValueError(f"invalid struct name {name!r}")
        parsed = [_parse_parameter(f"{ctype} {fname}") for fname, ctype in fields]
        names = [f.name for f in parsed]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate field names in struct {name!r}: {names}")
        self._name = name
        self._fields = tuple(parsed)
        self._dtype = np.dtype(
            [(f.name, _field_dtype(f)) for f in parsed],
            align=True,
        )
        self._checkers = {f.name: _checker(f, i) for i, f in enumerate(parsed)}

    @classmethod
    def from_signature(
        cls,
        func: Callable[..., Any],
        name: str,
        *,
        int_type: str = "long long",
        scalar_names: Mapping[str, str] | None = None,
        contiguous: bool | Iterable[str] = False,
    ) -> CudaStruct:
        """Build the struct from the annotated parameters of a Python function.

        One field per parameter of `func` (``self`` skipped), in order, typed
        by its pyccel-style annotation: ``float`` -> ``double``, ``int`` ->
        `int_type`, ``bool`` -> ``bool``, ``float[:, :]`` ->
        ``Array2D<double>`` (``Final[...]`` and ``const`` ignored). Real
        types (``int``, ``np.float32``, ...) work too. Typically `func` is the
        ``__init__`` of the host argument class, so that one class defines
        the arguments on host and device.

        Parameters
        ----------
        func : callable
            The function whose parameters define the fields.
        name : str
            Name of the struct type in C.
        int_type : str, optional
            C type for ``int``: ``"long long"`` (default, pyccel integers are
            64 bit) or ``"int"``.
        scalar_names : mapping of str to str, optional
            Additional or changed scalar mappings, e.g. ``{"float": "float"}``
            for single precision.
        contiguous : bool or iterable of str, optional
            Array fields that become C-contiguous views (``CArray2D<double>``):
            True for all, or their names. Packing them raises for a
            non-contiguous array.

        Returns
        -------
        CudaStruct
            The struct.

        Raises
        ------
        ValueError
            If a parameter has no annotation, or one that cannot be mapped
            (an unknown scalar, more than 16 dimensions).

        Examples
        --------
        >>> class MarkerArguments:
        ...     def __init__(self, markers: "float[:, :]", n_markers: int): ...
        >>> MarkerArgs = xp.arguments.CudaStruct.from_signature(
        ...     MarkerArguments.__init__, "MarkerArgs"
        ... )
        >>> print(MarkerArgs.declaration, end="")
        struct MarkerArgs {
            Array2D<double> markers;
            long long n_markers;
        };
        """
        scalars = dict(_PYCCEL_SCALARS, int=int_type)
        if scalar_names:
            scalars.update(scalar_names)
        fields = []
        for param in inspect.signature(func).parameters.values():
            if param.name == "self" or param.kind in (
                param.VAR_POSITIONAL,
                param.VAR_KEYWORD,
            ):
                continue
            what = f"parameter {param.name!r} of {getattr(func, '__qualname__', func)}"
            fields.append((param.name, _pyccel_ctype(param.annotation, scalars, what)))
        what = f"{getattr(func, '__qualname__', func)}"
        return cls(name, _apply_contiguous(fields, contiguous, what))

    @classmethod
    def from_pyccel_class(
        cls,
        source: str | Path,
        class_name: str,
        name: str | None = None,
        *,
        int_type: str = "long long",
        scalar_names: Mapping[str, str] | None = None,
        exclude: Sequence[str] = (),
        attribute_names: bool = True,
        contiguous: bool | Iterable[str] = False,
    ) -> CudaStruct:
        """Build the struct from the ``__init__`` of a class in a Python source.

        Like :meth:`from_signature`, for a class whose module pyccel compiles
        (the compiled ``__init__`` has no Python signature): the source is
        parsed with :mod:`ast`, never imported or executed. A parameter stored
        as ``self.<attribute> = <parameter>`` gives a field named after the
        attribute, as the host kernels use it.

        Parameters
        ----------
        source : str or Path
            Path of the ``.py`` file, or the source code (a string with a
            newline or not ending in ``.py``).
        class_name : str
            Name of the class in the source.
        name : str, optional
            Name of the struct type in C; `class_name` by default.
        int_type : str, optional
            As for :meth:`from_signature`.
        scalar_names : mapping of str to str, optional
            As for :meth:`from_signature`.
        exclude : sequence of str, optional
            Parameter or attribute names that do not become fields, e.g.
            scratch arrays of the host class.
        attribute_names : bool, optional
            Name the fields after the attributes (default), else after the
            parameters.
        contiguous : bool or iterable of str, optional
            As for :meth:`from_signature`, with field names.

        Returns
        -------
        CudaStruct
            The struct.

        Raises
        ------
        ValueError
            If the class or its ``__init__`` is not found, or an annotation
            cannot be mapped.

        Examples
        --------
        >>> source = '''
        ... class MarkerArguments:
        ...     def __init__(self, markers: 'float[:, :]', n: 'int'):
        ...         self.markers = markers
        ...         self.n_markers = n
        ... '''
        >>> MarkerArgs = xp.arguments.CudaStruct.from_pyccel_class(source, "MarkerArguments")
        >>> [f.name for f in MarkerArgs.fields]
        ['markers', 'n_markers']
        """
        text, where = _read_python_source(source)
        init = _find_init(ast.parse(text, filename=where), class_name, where)
        stored = _stored_parameters(init) if attribute_names else {}
        scalars = dict(_PYCCEL_SCALARS, int=int_type)
        if scalar_names:
            scalars.update(scalar_names)
        excluded = set(exclude)
        fields = []
        for arg in init.args.posonlyargs + init.args.args + init.args.kwonlyargs:
            if arg.arg == "self":
                continue
            field = stored.get(arg.arg, arg.arg)
            if arg.arg in excluded or field in excluded:
                continue
            what = f"parameter {arg.arg!r} of {class_name}.__init__ in {where}"
            if arg.annotation is None:
                raise ValueError(f"{what} has no type annotation")
            annotation = _annotation_text(arg.annotation)
            fields.append((field, _pyccel_ctype(annotation, scalars, what)))
        fields = _apply_contiguous(fields, contiguous, f"{class_name} in {where}")
        return cls(class_name if name is None else name, fields)

    @property
    def name(self) -> str:
        """Name of the struct type in C."""
        return self._name

    @property
    def fields(self) -> tuple[CudaParameter, ...]:
        """The fields, as :class:`~cunumpy.cuda.CudaParameter` tuples in order."""
        return self._fields

    @property
    def dtype(self) -> np.dtype:
        """The NumPy structured dtype with the C memory layout of the struct."""
        return self._dtype

    @property
    def has_views(self) -> bool:
        """Whether a field is an array view (``cunumpy/array_view.cuh`` is needed)."""
        return any(f.view_ndim is not None for f in self._fields)

    @property
    def declaration(self) -> str:
        """The C definition, to put after ``cunumpy/array_view.cuh`` if :attr:`has_views`."""
        lines = [
            f"    {f.ctype}{'*' if f.pointer else ''} {f.name};" for f in self._fields
        ]
        return f"struct {self._name} {{\n" + "\n".join(lines) + "\n};\n"

    def to_header(
        self,
        path: str | Path | None = None,
        *,
        guard: str | None = None,
        includes: Iterable[str] = (),
    ) -> str:
        """Return the struct definition as a header, with include guard.

        The header includes ``cunumpy/array_view.cuh`` if the struct has array
        view fields, then any `includes`, then the definition. A test keeps a
        committed header in sync with the Python definition::

            def test_header_is_up_to_date():
                assert Path("pusher_args.cuh").read_text() == MarkerArgs.to_header()

        Parameters
        ----------
        path : str or Path, optional
            If given, the header is also written to this file.
        guard : str, optional
            Include guard macro; ``<NAME>_CUH`` by default.
        includes : iterable of str, optional
            Additional headers, as file names or ``#include`` lines.

        Returns
        -------
        str
            The header source.

        See Also
        --------
        cunumpy.arguments.write_cuda_header : Several structs in one header.
        """
        source = _header_source(
            (self,),
            guard or _header_guard(f"{self._name}_cuh"),
            includes,
        )
        if path is not None:
            Path(path).write_text(source)
        return source

    def check_source(self, source: str) -> None:
        """Check a definition of this struct in a CUDA source against its fields.

        Does nothing if `source` does not define the struct (e.g. it is in a
        header).

        Parameters
        ----------
        source : str
            CUDA C source code.

        Raises
        ------
        ValueError
            If the definition in `source` has other fields or types.
        """
        code = _strip_comments(source)
        match = re.search(
            r"struct\s+" + re.escape(self._name) + r"\s*\{(.*?)\}",
            code,
            re.DOTALL,
        )
        if match is None:
            return
        members = [m for m in match.group(1).split(";") if m.strip()]
        try:
            found = [_parse_parameter(m) for m in members]
        except ValueError as exc:
            raise ValueError(
                f"cannot compare the definition of struct {self._name!r}: {exc}",
            ) from None
        key = [(f.name, f.ctype, f.pointer) for f in self._fields]
        if [(f.name, f.ctype, f.pointer) for f in found] != key:
            raise ValueError(
                f"the definition of struct {self._name!r} in the CUDA source does not "
                f"match its CudaStruct:\n{self.declaration}",
            )

    def layout_source(self, include: str | None = None) -> str:
        """Return the CUDA source of the kernel used by :meth:`verify_layout`.

        The kernel ``cunumpy_layout_<name>(unsigned long long* out)`` writes
        ``sizeof``, ``alignof`` and the offset of every field, as the compiler
        lays out the struct.

        Parameters
        ----------
        include : str, optional
            Header that defines the struct, as a file name or ``#include``
            line; by default :attr:`declaration` is used.

        Returns
        -------
        str
            The CUDA source.
        """
        if include is None:
            lines = ['#include "cunumpy/array_view.cuh"'] if self.has_views else []
            lines.append(self.declaration)
        else:
            line = include.strip()
            lines = [line if line.startswith("#") else f'#include "{line}"']
        offsets = "\n".join(
            f"    out[{i + 2}] = (unsigned long long)((const char*)&s.{f.name}"
            " - (const char*)&s);"
            for i, f in enumerate(self._fields)
        )
        lines.append(
            f'extern "C" __global__ void cunumpy_layout_{self._name}('
            "unsigned long long* out) {\n"
            f"    {self._name} s;\n"
            f"    out[0] = sizeof({self._name});\n"
            f"    out[1] = alignof({self._name});\n"
            f"{offsets}\n"
            "}\n",
        )
        return "\n".join(lines)

    def verify_layout(
        self,
        include: str | None = None,
        *,
        include_dirs: Sequence[str | Path] = (),
        options: Sequence[str] = (),
    ) -> dict[str, int]:
        """Check the CUDA compiler's struct layout against :attr:`dtype`.

        Compiles and runs a one-thread kernel (:meth:`layout_source`) and
        compares size, alignment and field offsets with the dtype values are
        packed into; a difference would make kernels silently read fields at
        the wrong place. Run it once per struct in a GPU test, especially with
        a hand-written header or a new compiler or platform (e.g. ROCm).

        Parameters
        ----------
        include : str, optional
            Header that defines the struct (file name or ``#include`` line),
            found in `include_dirs`; by default :attr:`declaration`.
        include_dirs : sequence of str or Path, optional
            Directories searched for `include`.
        options : sequence of str, optional
            Additional compiler options.

        Returns
        -------
        dict of str to int
            ``"sizeof"``, ``"alignof"`` and the offset of each field, by name.

        Raises
        ------
        ValueError
            If the compiled layout differs from :attr:`dtype` (the message
            lists each difference).
        RuntimeError
            If CuPy is not available.

        Examples
        --------
        >>> Vec.verify_layout()  # doctest: +SKIP
        {'sizeof': 16, 'alignof': 8, 'data': 0, 'n': 8}
        """
        from cunumpy._cuda_kernel import CudaKernel
        from cunumpy.xp import cupy_available, to_numpy

        if not cupy_available():
            raise RuntimeError("verify_layout() compiles a CUDA kernel and needs CuPy")
        import cupy as cp

        kernel = CudaKernel(
            self.layout_source(include),
            f"cunumpy_layout_{self._name}",
            include_dirs=include_dirs,
            options=options,
            structs=[self],
            block_size=1,
        )
        out = cp.zeros(len(self._fields) + 2, dtype=cp.uint64)
        kernel(out, n_threads=1)
        measured = [int(v) for v in to_numpy(out)]
        layout = {"sizeof": measured[0], "alignof": measured[1]}
        layout.update({f.name: n for f, n in zip(self._fields, measured[2:])})

        expected = {"sizeof": self._dtype.itemsize, "alignof": self._dtype.alignment}
        expected.update({f.name: self._dtype.fields[f.name][1] for f in self._fields})
        differences = [
            f"{key}: compiler {layout[key]}, dtype {expected[key]}"
            for key in expected
            if layout[key] != expected[key]
        ]
        if differences:
            raise ValueError(
                f"the compiled layout of struct {self._name!r} differs from its "
                "CudaStruct dtype:\n  " + "\n  ".join(differences),
            )
        return layout

    def __call__(self, **values: Any) -> CudaStructValue:
        """Pack field values, given by name, into a struct value.

        Pointer fields take C-contiguous CuPy arrays of the declared dtype
        (never copied), array view fields CuPy arrays of the declared dtype
        and ndim (contiguous or not), and scalars are checked and cast like
        scalar kernel arguments.

        Parameters
        ----------
        **values
            One value per field.

        Returns
        -------
        CudaStructValue
            The packed value.

        Raises
        ------
        TypeError
            If a field is missing or unknown, or a value has the wrong type.
        OverflowError
            If an integer is out of range of its field type.
        """
        missing = [f.name for f in self._fields if f.name not in values]
        unknown = [k for k in values if k not in self._checkers]
        if missing or unknown:
            raise TypeError(
                f"struct {self._name}: missing fields {missing}, unknown fields "
                f"{unknown}",
            )
        packed = np.zeros((), dtype=self._dtype)
        for field in self._fields:
            value = self._checkers[field.name](values[field.name])
            packed[field.name] = value.data.ptr if field.pointer else value
        return CudaStructValue(self, packed[()], values)

    def __repr__(self) -> str:
        return f"CudaStruct({self._name!r}, {len(self._fields)} fields)"


def write_cuda_header(
    path: str | Path,
    structs: Iterable[CudaStruct],
    guard: str | None = None,
    *,
    includes: Iterable[str] = (),
) -> str:
    """Write the definitions of several structs to one header file.

    The header has an include guard, ``#include "cunumpy/array_view.cuh"`` if
    a struct has array view fields, any `includes`, then the structs in
    order. Commit it next to the kernels and let a test regenerate and
    compare it (see :meth:`CudaStruct.to_header`).

    Parameters
    ----------
    path : str or Path
        File to write.
    structs : iterable of CudaStruct
        The structs, in declaration order.
    guard : str, optional
        Include guard macro; by default from the file name
        (``pusher_args.cuh`` -> ``PUSHER_ARGS_CUH``).
    includes : iterable of str, optional
        Additional headers, as file names or ``#include`` lines.

    Returns
    -------
    str
        The header source that was written.

    Examples
    --------
    >>> import os, tempfile
    >>> Vec = xp.arguments.CudaStruct("Vec", [("data", "double*"), ("n", "int")])
    >>> path = os.path.join(tempfile.mkdtemp(), "vec.cuh")
    >>> print(xp.arguments.write_cuda_header(path, [Vec]), end="")
    // Generated by cunumpy.arguments.CudaStruct from the Python definition; do not edit.
    #ifndef VEC_CUH
    #define VEC_CUH
    <BLANKLINE>
    struct Vec {
        double* data;
        int n;
    };
    <BLANKLINE>
    #endif  // VEC_CUH
    """
    path = Path(path)
    source = _header_source(tuple(structs), guard or _header_guard(path.name), includes)
    path.write_text(source)
    return source


class CudaStructValue:
    """A value of a :class:`CudaStruct`, passed to kernels as one argument.

    Created by calling the struct. Keeps the arrays it points to alive (the
    packed struct only stores device addresses) and flattens into the packed
    struct through ``__cuda_args__()``. Field values are ``value["name"]``.

    Parameters
    ----------
    struct : CudaStruct
        The struct type.
    packed : numpy.void
        The packed struct.
    values : dict
        The field values, by name.

    Examples
    --------
    >>> Params = xp.arguments.CudaStruct("Params", [("dt", "double"), ("n", "int")])
    >>> value = Params(dt=0.1, n=10)
    >>> value["n"], value.packed["n"]
    (10, np.int32(10))
    """

    def __init__(self, struct: CudaStruct, packed: np.void, values: dict) -> None:
        self._struct = struct
        self._packed = packed
        self._values = dict(values)

    @property
    def struct(self) -> CudaStruct:
        """The struct type."""
        return self._struct

    @property
    def packed(self) -> np.void:
        """The packed struct, with the memory layout of the C struct."""
        return self._packed

    def __cuda_args__(self) -> tuple[np.void]:
        """Return the packed struct, the one kernel argument this value stands for."""
        return (self._packed,)

    def __getitem__(self, field: str) -> Any:
        return self._values[field]

    def __repr__(self) -> str:
        return f"<{self._struct.name} value>"


def _field_state(struct: CudaStruct, values: Mapping[str, Any]) -> tuple[Any, ...]:
    """Return what the packed struct depends on, to detect changed fields."""
    state = []
    for field in struct.fields:
        value = values[field.name]
        if field.pointer or field.view_ndim is not None:
            ptr = getattr(getattr(value, "data", None), "ptr", None)
            if ptr is None:
                state.append(("id", id(value)))
            elif field.pointer:
                state.append(ptr)
            else:
                state.append((ptr, tuple(value.shape), tuple(value.strides)))
        elif isinstance(value, (bool, int, float, complex, np.generic)):
            state.append((type(value), value))
        else:
            state.append(("id", id(value)))
    return tuple(state)


class CudaStructArguments(CudaArguments):
    """Base class for argument objects passed to CUDA kernels as one C struct.

    The class form of :class:`CudaStruct`: a subclass sets ``struct_name``
    and ``fields``, stores every field as an attribute of the same name
    and calls :meth:`pack` at the end of its constructor. The object is
    passed to a :class:`~cunumpy.kernels.CudaKernel` as is and arrives as the
    packed struct. See :doc:`/kernels/arguments`.

    The struct is repacked whenever a field changed (another array, shape,
    strides or scalar value), checked at every use, so a field may be a
    property reading an owner's current array (second example). Copies and
    unpickled objects are packed from their own arrays. A subclass setting
    neither ``struct_name`` nor ``fields`` is an intermediate base
    class; setting only one raises ``TypeError``.

    Attributes
    ----------
    struct_name : str
        Name of the C struct type.
    fields : sequence of (str, str)
        ``(field name, C type)`` pairs, as for :class:`CudaStruct`.
    struct : CudaStruct
        The struct type, built once when the subclass is defined.

    Examples
    --------
    >>> class MarkerArguments(xp.arguments.CudaStructArguments):
    ...     struct_name = "MarkerArgs"
    ...     fields = (("markers", "Array2D<double>"), ("n_markers", "int"))
    ...
    ...     def __init__(self, markers):
    ...         self.markers = markers
    ...         self.n_markers = markers.shape[0]
    ...         self.pack()
    >>> print(MarkerArguments.struct.declaration, end="")
    struct MarkerArgs {
        Array2D<double> markers;
        int n_markers;
    };
    >>> push = xp.kernels.CudaKernel(source, "push", structs=[MarkerArguments.struct])  # doctest: +SKIP
    >>> push(MarkerArguments(markers), 0.1)  # doctest: +SKIP

    Fields as properties follow the arrays of an owner object, also after the
    owner replaced them (e.g. resized its marker array):

    >>> class ParticleArguments(xp.arguments.CudaStructArguments):
    ...     struct_name = "ParticleArgs"
    ...     fields = (("markers", "Array2D<double>"), ("n_markers", "int"))
    ...
    ...     def __init__(self, particles):
    ...         self._particles = particles
    ...         self.pack()
    ...
    ...     @property
    ...     def markers(self):
    ...         return self._particles.markers
    ...
    ...     @property
    ...     def n_markers(self):
    ...         return self._particles.markers.shape[0]
    """

    struct_name: str
    fields: Sequence[tuple[str, str]]
    struct: CudaStruct

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        has_name = "struct_name" in cls.__dict__
        has_fields = "fields" in cls.__dict__
        if not has_name and not has_fields:
            return  # an intermediate base class, or a subclass of a complete one
        if not (has_name and has_fields):
            raise TypeError(
                f"{cls.__qualname__} must define both struct_name and fields",
            )
        cls.struct = CudaStruct(cls.struct_name, cls.fields)

    def _field_values(self, struct: CudaStruct) -> dict[str, Any]:
        """Return the current value of every field attribute, by field name."""
        values = {}
        for field in struct.fields:
            try:
                values[field.name] = getattr(self, field.name)
            except AttributeError:
                raise AttributeError(
                    f"{type(self).__qualname__} has no attribute {field.name!r} "
                    f"for the field of struct {struct.name}",
                ) from None
        return values

    def pack(self) -> None:
        """Pack the field attributes into the struct.

        Call it at the end of the constructor, so that invalid values raise
        there; later changes are repacked automatically.

        Raises
        ------
        TypeError
            If the class defines no struct, or a field value has the wrong
            type (see :meth:`CudaStruct.__call__ <cunumpy.arguments.CudaStruct.__call__>`).
        AttributeError
            If a field has no attribute of the same name.
        """
        struct = getattr(type(self), "struct", None)
        if struct is None:
            raise TypeError(
                f"{type(self).__qualname__} does not define struct_name and fields",
            )
        values = self._field_values(struct)
        self._struct_value = struct(**values)
        self._packed_state = _field_state(struct, values)

    @property
    def packed(self) -> np.void:
        """The packed struct, repacked first if a field attribute changed."""
        value = self.__dict__.get("_struct_value")
        if value is None:
            self.pack()
            return self._struct_value.packed
        struct = value.struct
        values = self._field_values(struct)
        if _field_state(struct, values) != self._packed_state:
            self._struct_value = struct(**values)
            self._packed_state = _field_state(struct, values)
        return self._struct_value.packed

    def __cuda_args__(self) -> tuple[np.void]:
        """Return the packed struct, the one kernel argument this object stands for."""
        return (self.packed,)

    def __getstate__(self) -> dict[str, Any]:
        # the packed struct holds the device addresses of the original arrays,
        # which a copy (or another process) does not share
        state = self.__dict__.copy()
        state.pop("_struct_value", None)
        state.pop("_packed_state", None)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self.pack()
