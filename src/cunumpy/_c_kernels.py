"""C, C++ and Fortran host kernels: ``<name>_c.c``, ``<name>_cpp.cpp`` or ``<name>_f.f90``, called like Pyccel's.

A kernel folder may hold a C version of its host kernel next to the Pyccel one,
for loops that the compiler must vectorise (Pyccel's generated C reads arrays
through generic strided accessors, which stops most vectorisation). The C
function takes the arguments of the Pyccel version, in the same order:

=====================  =================================================
Pyccel annotation      C parameters
=====================  =================================================
``"float"``            ``double``
``"float32"``          ``float``
``"int"``, ``"int64"``  ``int64_t``
``"int32"``            ``int32_t``
``"bool"``             ``bool``
``"float[:,:]"``       ``double *x, const int64_t *x_shape`` (C order)
``"float32[:]"``       ``float *x, const int64_t *x_shape``
``"int[:]"``           ``int64_t *x, const int64_t *x_shape``
``"int32[:,:,:]"``     ``int32_t *x, const int64_t *x_shape``
``"bool[:]"``          ``bool *x, const int64_t *x_shape``
=====================  =================================================

Arrays must be C-contiguous; the function returns ``void``. A C++ version
(``<name>_cpp.cpp``, compiled as C++17 with ``CXX``) declares the function
``extern "C"`` and may use templates, classes and the standard library inside.

A Fortran version (``<name>_f.f90``, compiled with ``FC``) is a subroutine
declared ``bind(C)`` that takes the C parameters: scalars with the ``value``
attribute and the kinds of ``iso_c_binding``, each array followed by its shape,
an ``integer(c_int64_t)`` array. The memory is in C order, so the array is
declared with its axes reversed: ``"float[:,:]"`` is ``real(c_double) ::
x(x_shape(2), x_shape(1))`` and Python's ``x[i, j]`` is ``x(j + 1, i + 1)``.

A kernel generic over the element type, annotated as Pyccel takes it with a
``TypeVar`` (``T = TypeVar("T", "float32[:]", "float64[:]")`` and ``x: "T"``),
has one instance per element type, chosen at each call from the array the
type variable is first used for. The C version defines one function per
instance, named after the element types (``push_float32``, ``push_float64``;
with two type variables ``push_float32_float64`` and so on), and so does the
Fortran version; the C++ version defines ``push`` as a function template, not ``extern "C"``, instantiated by
deduction from the pointer types (``template <typename T> void push(T *x,
const int64_t *x_shape, double dt)``).

A type variable may instead be constrained to element types (``S =
TypeVar("S", "float32", "float64")``) and indexed with the rank of each
array (``x: "S[:]", field: "S[:,:]"``, a scalar ``dt: "S"``): every
parameter it annotates then takes the same element type, so a kernel with
arrays of several ranks has one instance per element type, not one per
combination.

A generated
wrapper (CPython fast-call, the buffer protocol, no NumPy headers) is compiled
with the kernel into one extension module, so a call costs about as much as a
Pyccel one. :class:`CCache` builds and caches the modules like
:class:`~cunumpy.kernels.PyccelCache`; the build flags default to
``-O3 -march=native`` (the build key then includes the CPU, so a cache shared
between different machines keeps one build per CPU) and OpenMP.
"""

from __future__ import annotations

import hashlib
import inspect
import itertools
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import typing
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cunumpy._pyccel_cache import (
    _FALSE,
    _check_importable,
    _load_extension,
    _writable,
)

__all__ = [
    "CCache",
    "CInstance",
    "CParameter",
    "CSignature",
    "c_parameters",
    "c_signature",
    "instances_source",
    "wrapper_source",
]

#: Pyccel element types: (C type, buffer format kind, item size).
_ELEMENT_TYPES = {
    "float": ("double", "f", 8),
    "float64": ("double", "f", 8),
    "float32": ("float", "f", 4),
    "int": ("int64_t", "i", 8),
    "int64": ("int64_t", "i", 8),
    "int32": ("int32_t", "i", 4),
    "bool": ("bool", "b", 1),
}

#: The element type names used in the function names of generic instances.
_CANONICAL = {"float": "float64", "int": "int64"}

_ANNOTATION = re.compile(r"^\s*(\w+)\s*(?:\[\s*([:,\s]*)\])?\s*$")

#: Suffixes of C++ sources, compiled with ``CXX`` as :data:`CXX_STANDARD`.
CXX_SUFFIXES = (".cpp", ".cc", ".cxx")

#: The C++ standard of C++ kernels.
CXX_STANDARD = "-std=c++17"

#: Suffix of Fortran sources, compiled with ``FC``.
FORTRAN_SUFFIX = ".f90"

#: Default flags of the builds; ``<PREFIX>_C_FLAGS`` replaces them for C and C++,
#: ``<PREFIX>_FORTRAN_FLAGS`` for Fortran.
DEFAULT_FLAGS = "-O3 -march=native"

#: Format version of the generated wrapper; part of the build key.
WRAPPER_VERSION = "2"


@dataclass(frozen=True)
class CParameter:
    """One parameter of a C kernel: its name, C element type and dimensions (0: scalar)."""

    name: str
    c_type: str
    kind: str
    itemsize: int
    ndim: int


@dataclass(frozen=True)
class CInstance:
    """One instance of a C kernel: the function the wrapper calls, its element types and parameters."""

    function: str
    types: tuple[str, ...]
    parameters: tuple[CParameter, ...]


@dataclass(frozen=True)
class CSignature:
    """The C form of a kernel: one instance, or one per element type of its type variables.

    `type_vars` are the names of the ``TypeVar`` annotations, `deduced_from`
    the index of the array parameter each is read from at a call.
    """

    type_vars: tuple[str, ...]
    deduced_from: tuple[int, ...]
    instances: tuple[CInstance, ...]

    @property
    def generic(self) -> bool:
        """Whether the kernel has type variables (several instances)."""
        return bool(self.type_vars)


def _annotation_text(annotation: Any) -> str:
    if isinstance(annotation, str):
        return annotation
    if isinstance(annotation, typing.ForwardRef):
        return annotation.__forward_arg__
    return getattr(annotation, "__name__", str(annotation))


def _type_var(function: Callable[..., Any], annotation: Any) -> typing.TypeVar | None:
    """Return the ``TypeVar`` an annotation names (directly or by its name in the module)."""
    if isinstance(annotation, typing.TypeVar):
        return annotation
    if isinstance(annotation, str):
        candidate = getattr(function, "__globals__", {}).get(annotation.strip())
        if isinstance(candidate, typing.TypeVar):
            return candidate
    return None


def _indexed_type_var(
    function: Callable[..., Any], text: str
) -> tuple[typing.TypeVar, str] | None:
    """Return the ``TypeVar`` and the index (``"[:, :]"``) of an annotation ``"S[:, :]"``."""
    match = _ANNOTATION.match(text)
    if match is None or match.group(2) is None:
        return None
    candidate = getattr(function, "__globals__", {}).get(match.group(1))
    if not isinstance(candidate, typing.TypeVar):
        return None
    return candidate, f"[{match.group(2)}]"


def _c_parameter(kernel: str, name: str, text: str) -> CParameter:
    match = _ANNOTATION.match(text)
    if match is None or match.group(1) not in _ELEMENT_TYPES:
        raise NotImplementedError(
            f"{kernel}: annotation {text!r} of {name} has no C form"
        )
    c_type, kind, itemsize = _ELEMENT_TYPES[match.group(1)]
    ndim = 0 if match.group(2) is None else match.group(2).count(":")
    if match.group(2) is not None and ndim == 0:
        raise NotImplementedError(f"{kernel}: annotation {text!r}")
    return CParameter(name, c_type, kind, itemsize, ndim)


def _element_name(text: str) -> str:
    element = _ANNOTATION.match(text).group(1)  # type: ignore[union-attr]
    return _CANONICAL.get(element, element)


def _formats(parameter: CParameter) -> str:
    """Return the buffer format characters an array of this parameter may have."""
    if parameter.kind == "f":
        return "d" if parameter.itemsize == 8 else "f"
    return "bhilqBHILQnN" if parameter.kind == "i" else "?"


def c_signature(
    function: Callable[..., Any],
    name: str | None = None,
    *,
    cxx: bool = False,
) -> CSignature:
    """Return the C form of a kernel, from the Pyccel annotations of ``function``.

    A parameter annotated with a ``TypeVar`` whose constraints are Pyccel
    array types, ``T = TypeVar("T", "float32[:]", "float64[:]")`` (as Pyccel
    takes it), makes the kernel generic: one instance per combination of the
    constraints, chosen at a call from the element type of the first array
    annotated with each type variable.

    A ``TypeVar`` constrained to element types instead, ``S = TypeVar("S",
    "float32", "float64")``, is indexed with the rank of each array it
    annotates (``"S[:]"``, ``"S[:,:]"``) or annotates a scalar (``"S"``); all
    of them take the same element type, read from the first array.

    Parameters
    ----------
    function : callable
        The Python form of the Pyccel kernel.
    name : str, optional
        The kernel function in the C source; by default the name of `function`.
    cxx : bool, optional
        Whether the source is C++. The instances of a generic C kernel are
        the source's functions ``<name>_<types>`` (``push_float32``); those of
        a generic C++ kernel are generated functions that call the source's
        function template ``<name>``, its template arguments deduced.

    Returns
    -------
    CSignature
        The instances: one for a kernel without type variables.

    Raises
    ------
    NotImplementedError
        For an annotation the C wrapper does not take (Fortran order, complex,
        keyword-only parameters, a return value), a type variable with
        constraints of both array and element types or with two constraints
        of the same element type, an array type variable indexed, or an
        element type variable used for no array.
    """
    name = function.__name__ if name is None else name
    signature = inspect.signature(function)
    if signature.return_annotation not in (None, "None", inspect.Signature.empty):
        raise NotImplementedError(f"{name}: C kernels return nothing")
    # a slot is a fixed parameter, or a type variable and the index it is used with
    slots: list[CParameter | tuple[str, str]] = []
    type_vars: dict[str, tuple[str, ...]] = {}
    element_vars: set[str] = set()  # constrained to element types: used as S[:] or S
    for parameter in signature.parameters.values():
        if parameter.kind not in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            raise NotImplementedError(
                f"{name}: parameter {parameter.name} is not positional"
            )
        annotation = parameter.annotation
        if annotation is inspect.Parameter.empty:
            raise NotImplementedError(
                f"{name}: parameter {parameter.name} has no annotation"
            )
        type_var, index = _type_var(function, annotation), ""
        if type_var is None:
            text = _annotation_text(annotation)
            indexed = _indexed_type_var(function, text.strip().strip("'\""))
            if indexed is None:
                slots.append(_c_parameter(name, parameter.name, text))
                continue
            type_var, index = indexed
        var = type_var.__name__
        if var not in type_vars:
            constraints = tuple(_annotation_text(c) for c in type_var.__constraints__)
            ranks = {_c_parameter(name, parameter.name, t).ndim for t in constraints}
            if ranks == {0}:
                element_vars.add(var)
            elif 0 in ranks:
                raise NotImplementedError(
                    f"{name}: type variable {var} must be constrained to array "
                    f"types or to element types, got {constraints}"
                )
            elements = [_element_name(text) for text in constraints]
            if not constraints or len(set(elements)) != len(elements):
                raise NotImplementedError(
                    f"{name}: type variable {var} needs constraints "
                    f"of distinct element types, got {constraints}"
                )
            type_vars[var] = constraints
        if index and var not in element_vars:
            raise NotImplementedError(
                f"{name}: type variable {var} is constrained to array types, "
                f"{parameter.name} cannot index it ({var}{index})"
            )
        slots.append((var, index))

    if not type_vars:
        fixed = tuple(slot for slot in slots if isinstance(slot, CParameter))
        return CSignature((), (), (CInstance(name, (), fixed),))
    names = [p.name for p in signature.parameters.values()]
    deduced = []
    for var in type_vars:
        arrays = [
            i
            for i, slot in enumerate(slots)
            if isinstance(slot, tuple)
            and slot[0] == var
            and (slot[1] or var not in element_vars)
        ]
        if not arrays:
            raise NotImplementedError(
                f"{name}: type variable {var} is not used for an array, "
                "so a call cannot choose its element type"
            )
        deduced.append(arrays[0])
    deduced_from = tuple(deduced)
    instances = []
    for combination in itertools.product(*type_vars.values()):
        chosen = dict(zip(type_vars, combination))
        types = tuple(_element_name(text) for text in combination)
        parameters = tuple(
            _c_parameter(name, names[i], chosen[slot[0]] + slot[1])
            if isinstance(slot, tuple)
            else slot
            for i, slot in enumerate(slots)
        )
        function_name = f"{name}_{'_'.join(types)}"
        if cxx:
            function_name = f"cunumpy_{function_name}"
        instances.append(CInstance(function_name, types, parameters))
    return CSignature(tuple(type_vars), deduced_from, tuple(instances))


def c_parameters(function: Callable[..., Any]) -> list[CParameter]:
    """Return the C parameters of a kernel without type variables.

    Parameters
    ----------
    function : callable
        The Python form of the Pyccel kernel (its annotations are strings).

    Returns
    -------
    list of CParameter
        One per positional parameter.

    Raises
    ------
    NotImplementedError
        For an annotation without a C form (see :func:`c_signature`), or a
        generic kernel (use :func:`c_signature`).
    """
    signature = c_signature(function)
    if signature.generic:
        raise NotImplementedError(
            f"{function.__name__} has type variables: use c_signature"
        )
    return list(signature.instances[0].parameters)


def _prototype(name: str, parameters: Sequence[CParameter]) -> str:
    """Return the C declaration of the kernel function."""
    pieces = []
    for p in parameters:
        if p.ndim:
            pieces += [f"{p.c_type} *{p.name}", f"const int64_t *{p.name}_shape"]
        else:
            pieces.append(f"{p.c_type} {p.name}")
    return f"void {name}({', '.join(pieces) or 'void'})"


def _instance_call(index: int, instance: CInstance) -> str:
    """Return the C function converting the arguments and calling one instance."""
    declarations, conversions, releases, call = [], [], [], []
    for position, p in enumerate(instance.parameters):
        if p.ndim:
            declarations.append(
                f"    Py_buffer b{position} = {{0}};\n"
                f"    int64_t s{position}[{p.ndim}];\n"
            )
            conversions.append(
                f"    if (cunumpy_array(args[{position}], &b{position}, s{position}, "
                f'{p.ndim}, "{_formats(p)}", {p.itemsize}, "{p.name}") < 0) goto done;\n'
            )
            releases.append(
                f"    if (b{position}.obj) PyBuffer_Release(&b{position});\n"
            )
            call += [f"({p.c_type} *)b{position}.buf", f"s{position}"]
            continue
        declarations.append(f"    {p.c_type} a{position};\n")
        if p.kind == "f":
            conversions.append(
                f"    {{ double v = PyFloat_AsDouble(args[{position}]);\n"
                f"      if (v == -1.0 && PyErr_Occurred()) goto done;\n"
                f"      a{position} = ({p.c_type})v; }}\n"
            )
        elif p.kind == "i":
            conversions.append(
                f"    {{ long long v = PyLong_AsLongLong(args[{position}]);\n"
                f"      if (v == -1 && PyErr_Occurred()) goto done;\n"
                f"      a{position} = ({p.c_type})v; }}\n"
            )
        else:
            conversions.append(
                f"    {{ int v = PyObject_IsTrue(args[{position}]);\n"
                f"      if (v < 0) goto done;\n"
                f"      a{position} = (bool)v; }}\n"
            )
        call.append(f"a{position}")
    return f"""\
static PyObject *cunumpy_call_{index}(PyObject *const *args)
{{
    PyObject *result = NULL;
{"".join(declarations)}{"".join(conversions)}    Py_BEGIN_ALLOW_THREADS
    cunumpy_kernel_{instance.function}({", ".join(call)});
    Py_END_ALLOW_THREADS
    result = Py_None;
    Py_INCREF(result);
    goto done;
done:
{"".join(releases)}    return result;
}}
"""


def _dispatch(name: str, signature: CSignature) -> str:
    """Return the body of the module function: choose the instance and call it."""
    if not signature.generic:
        return "    return cunumpy_call_0(args);\n"
    first = signature.instances[0].parameters
    lines = []
    for var, index in enumerate(signature.deduced_from):
        lines.append(
            f"    char f{var}; Py_ssize_t z{var}; int d{var};\n"
            f"    if (cunumpy_describe(args[{index}], &f{var}, &z{var}, &d{var}, "
            f'"{first[index].name}") < 0) return NULL;\n'
        )
    for k, instance in enumerate(signature.instances):
        tests = []
        for var, index in enumerate(signature.deduced_from):
            p = instance.parameters[index]
            tests.append(
                f'cunumpy_matches(f{var}, z{var}, d{var}, "{_formats(p)}", '
                f"{p.itemsize}, {p.ndim})"
            )
        lines.append(f"    if ({' && '.join(tests)}) return cunumpy_call_{k}(args);\n")
    found = ", ".join(
        f"{first[index].name} '%c' of %zd bytes in %d dimensions"
        for index in signature.deduced_from
    )
    values = ", ".join(
        f"f{var} ? f{var} : '?', z{var}, d{var}"
        for var in range(len(signature.deduced_from))
    )
    types = ", ".join("/".join(i.types) for i in signature.instances)
    lines.append(
        f'    PyErr_Format(PyExc_TypeError, "{name}: no instance ({types}) takes '
        f'{found}", {values});\n'
        "    return NULL;\n"
    )
    return "".join(lines)


def wrapper_source(
    name: str,
    module: str,
    signature: CSignature | Sequence[CParameter],
) -> str:
    """Return the C source of the extension module ``module`` calling the kernel ``name``.

    Parameters
    ----------
    name : str
        The kernel's name: of the module function, and of the C function if
        the kernel has no type variables.
    module : str
        The name of the extension module (its ``PyInit_`` function).
    signature : CSignature or sequence of CParameter
        The kernel's instances (:func:`c_signature`), or the parameters of a
        kernel without type variables (:func:`c_parameters`).

    Returns
    -------
    str
        The wrapper's C source.
    """
    if not isinstance(signature, CSignature):
        signature = CSignature((), (), (CInstance(name, (), tuple(signature)),))
    count = len(signature.instances[0].parameters)
    prototypes = "".join(
        f"{_prototype(f'cunumpy_kernel_{i.function}', i.parameters)}"
        f' CUNUMPY_SYMBOL("{i.function}");\n'
        for i in signature.instances
    )
    calls = "\n".join(
        _instance_call(k, instance) for k, instance in enumerate(signature.instances)
    )
    return f"""\
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

/* The kernels are declared under a prefixed name bound to their symbol: a kernel may be
   named like a function these headers declare (gamma). */
#define CUNUMPY_STRING(x) #x
#define CUNUMPY_PREFIX(x) CUNUMPY_STRING(x)
#define CUNUMPY_SYMBOL(name) __asm__(CUNUMPY_PREFIX(__USER_LABEL_PREFIX__) name)

{prototypes}
static char cunumpy_format(const Py_buffer *buffer)
{{
    const char *format = buffer->format ? buffer->format : "B";
    if (*format == '<' || *format == '=' || *format == '@' || *format == '!' ||
        *format == '>') format++;
    return format[0] != '\\0' && format[1] == '\\0' ? format[0] : '\\0';
}}

static int cunumpy_matches(char format, Py_ssize_t itemsize, int ndim,
                           const char *formats, Py_ssize_t want_itemsize, int want_ndim)
{{
    return format != '\\0' && strchr(formats, format) != NULL &&
           itemsize == want_itemsize && ndim == want_ndim;
}}

static int cunumpy_buffer(PyObject *object, Py_buffer *buffer, const char *name)
{{
    int flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT;
    if (PyObject_GetBuffer(object, buffer, flags | PyBUF_WRITABLE) < 0) {{
        PyErr_Clear();
        if (PyObject_GetBuffer(object, buffer, flags) < 0) {{
            PyErr_Format(PyExc_TypeError,
                         "{name}: argument %s must be a C-contiguous array", name);
            return -1;
        }}
    }}
    return 0;
}}

static int cunumpy_describe(PyObject *object, char *format, Py_ssize_t *itemsize,
                            int *ndim, const char *name)
{{
    Py_buffer buffer = {{0}};
    if (cunumpy_buffer(object, &buffer, name) < 0) return -1;
    *format = cunumpy_format(&buffer);
    *itemsize = buffer.itemsize;
    *ndim = buffer.ndim;
    PyBuffer_Release(&buffer);
    return 0;
}}

static int cunumpy_array(PyObject *object, Py_buffer *buffer, int64_t *shape,
                         int ndim, const char *formats, Py_ssize_t itemsize,
                         const char *name)
{{
    if (cunumpy_buffer(object, buffer, name) < 0) return -1;
    if (buffer->ndim != ndim) {{
        PyErr_Format(PyExc_TypeError, "{name}: argument %s must have %d dimensions, "
                     "got %d", name, ndim, buffer->ndim);
        return -1;
    }}
    if (!cunumpy_matches(cunumpy_format(buffer), buffer->itemsize, ndim, formats,
                         itemsize, ndim)) {{
        PyErr_Format(PyExc_TypeError, "{name}: argument %s has element type '%s' of "
                     "%zd bytes", name, buffer->format ? buffer->format : "B",
                     buffer->itemsize);
        return -1;
    }}
    for (int axis = 0; axis < ndim; ++axis) shape[axis] = (int64_t)buffer->shape[axis];
    return 0;
}}

{calls}
static PyObject *cunumpy_call(PyObject *self, PyObject *const *args, Py_ssize_t nargs)
{{
    (void)self;
    if (nargs != {count}) {{
        PyErr_Format(PyExc_TypeError, "{name}() takes {count} arguments, got %zd", nargs);
        return NULL;
    }}
{_dispatch(name, signature)}}}

static PyMethodDef cunumpy_methods[] = {{
    {{"{name}", (PyCFunction)(void (*)(void))cunumpy_call, METH_FASTCALL, NULL}},
    {{NULL, NULL, 0, NULL}},
}};

static struct PyModuleDef cunumpy_module = {{
    PyModuleDef_HEAD_INIT, "{module}", NULL, -1, cunumpy_methods,
    NULL, NULL, NULL, NULL,
}};

PyMODINIT_FUNC PyInit_{module}(void) {{ return PyModule_Create(&cunumpy_module); }}
"""


def instances_source(source: Path, name: str, signature: CSignature) -> str:
    """Return the C++ source defining the instances of a generic C++ kernel.

    It includes `source` and defines one ``extern "C"`` function per instance
    that calls the function template `name`, whose template arguments C++
    deduces from the pointer types.

    Parameters
    ----------
    source : Path
        The C++ source with the function template.
    name : str
        The function template.
    signature : CSignature
        The kernel's instances, from :func:`c_signature` with ``cxx=True``.

    Returns
    -------
    str
        The C++ source.
    """
    functions = []
    for instance in signature.instances:
        arguments = []
        for p in instance.parameters:
            arguments += [p.name, f"{p.name}_shape"] if p.ndim else [p.name]
        functions.append(
            f'extern "C" {_prototype(instance.function, instance.parameters)} {{\n'
            f"    {name}({', '.join(arguments)});\n}}\n"
        )
    return f'#include <cstdint>\n#include "{source}"\n\n' + "\n".join(functions)


#: ``#include "file"`` of C, and Fortran's ``include 'file'``.
_INCLUDE = re.compile(
    r"""^\s*#?\s*include\s*["']([^"']+)["']""", re.MULTILINE | re.IGNORECASE
)


def _included_sources(source: Path, include_dirs: Sequence[Path]) -> dict[str, str]:
    """Return the text of every included file (:data:`_INCLUDE`) reachable from ``source`` (for the build key)."""
    found: dict[str, str] = {}
    pending = [source]
    while pending:
        current = pending.pop()
        text = current.read_text()
        for include in _INCLUDE.findall(text):
            for directory in (current.parent, *include_dirs):
                path = Path(directory) / include
                if path.is_file():
                    key = str(path.resolve())
                    if key not in found:
                        found[key] = path.read_text()
                        pending.append(path)
                    break
    return found


def _is_cxx(source: Path) -> bool:
    """Whether ``source`` is C++ (by its suffix, :data:`CXX_SUFFIXES`)."""
    return source.suffix in CXX_SUFFIXES


def _is_fortran(source: Path) -> bool:
    """Whether ``source`` is Fortran (by its suffix, :data:`FORTRAN_SUFFIX`)."""
    return source.suffix == FORTRAN_SUFFIX


def _language(source: Path) -> str:
    if _is_fortran(source):
        return "Fortran"
    return "C++" if _is_cxx(source) else "C"


def _cpu_identity() -> str:
    """Return the model and instruction-set flags of this CPU (for ``-march=native`` builds)."""
    try:
        text = Path("/proc/cpuinfo").read_text()
    except OSError:
        # macOS: the chip, since platform.processor() is "arm" on all of them
        command = ["sysctl", "-n", "machdep.cpu.brand_string"]
        chip = (
            shutil.which(command[0])
            and subprocess.run(
                command, capture_output=True, text=True, check=False
            ).stdout.strip()
        )
        return platform.machine() + (chip or platform.processor())
    model = re.search(r"^model name\s*:\s*(.*)$", text, re.MULTILINE)
    flags = re.search(r"^(?:flags|Features)\s*:\s*(.*)$", text, re.MULTILINE)
    return (model.group(1) if model else "") + (flags.group(1) if flags else "")


class MissingCompilerError(RuntimeError):
    """There is no compiler to build a kernel with, as opposed to a build that failed."""


#: How to get a Fortran compiler, for the error without one.
NO_FORTRAN_HINT = (
    ": install a Fortran compiler (`apt install gfortran`, `brew install gcc`), "
    "or name one in FC"
)


def _links(command: list[str], directory: Path) -> bool:
    """Whether the linker command, which only names a library, succeeds."""
    result = subprocess.run(
        [*command, "-o", str(directory / "probe")], capture_output=True, check=False
    )
    return result.returncode == 0


class CCache:
    """Compile C, C++ and Fortran host kernels on first use and keep the builds on disk.

    The builds live next to the Pyccel ones (``<PREFIX>_KERNEL_CACHE``, default
    ``~/.cache/<name>/kernels``), under ``c/``. ``<PREFIX>_C_FLAGS`` replaces
    the default flags :data:`DEFAULT_FLAGS` of C and C++,
    ``<PREFIX>_FORTRAN_FLAGS`` those of Fortran; ``<PREFIX>_OPENMP=0`` builds
    without OpenMP; ``CC``, ``CXX`` and ``FC`` name the compilers (``cc``,
    ``c++`` and ``gfortran`` by default). A build is imported once in a subprocess before it is published, as Pyccel builds are.

    Parameters
    ----------
    name : str
        The package name.
    env_prefix : str, optional
        Prefix of the environment variables; by default `name` in upper case
        with ``_`` for other characters.
    """

    def __init__(self, name: str, *, env_prefix: str | None = None) -> None:
        if not name:
            raise ValueError("CCache needs a package name")
        self.name = name
        self.env_prefix = (
            env_prefix
            if env_prefix is not None
            else re.sub(r"[^0-9A-Za-z]", "_", name).upper()
        )

    @property
    def flags_env(self) -> str:
        """Name of the environment variable replacing the default C and C++ flags."""
        return f"{self.env_prefix}_C_FLAGS"

    @property
    def fortran_flags_env(self) -> str:
        """Name of the environment variable replacing the default Fortran flags."""
        return f"{self.env_prefix}_FORTRAN_FLAGS"

    def compiler(self) -> list[str]:
        """Return the C compiler command (``CC``, default ``cc``)."""
        return shlex.split(os.environ.get("CC", "cc"))

    def cxx_compiler(self) -> list[str]:
        """Return the C++ compiler command (``CXX``, default ``c++``)."""
        return shlex.split(os.environ.get("CXX", "c++"))

    def fortran_compiler(self) -> list[str]:
        """Return the Fortran compiler command (``FC``, default ``gfortran``)."""
        return shlex.split(os.environ.get("FC", "gfortran"))

    def flags(self) -> list[str]:
        """Return the optimisation flags (``<PREFIX>_C_FLAGS`` or :data:`DEFAULT_FLAGS`) and OpenMP."""
        flags = shlex.split(os.environ.get(self.flags_env, DEFAULT_FLAGS))
        if self.openmp_enabled() and sys.platform != "darwin":
            flags.append("-fopenmp")
        return flags

    def fortran_flags(self) -> list[str]:
        """Return the Fortran flags (``<PREFIX>_FORTRAN_FLAGS`` or :data:`DEFAULT_FLAGS`) and OpenMP.

        OpenMP also on macOS: unlike Apple's clang, gfortran brings its runtime.

        Returns
        -------
        list of str
            The compiler arguments.
        """
        flags = shlex.split(os.environ.get(self.fortran_flags_env, DEFAULT_FLAGS))
        return [*flags, "-fopenmp"] if self.openmp_enabled() else flags

    def openmp_enabled(self) -> bool:
        """Whether builds use OpenMP (``<PREFIX>_OPENMP=0`` turns it off)."""
        return os.environ.get(f"{self.env_prefix}_OPENMP", "1").lower() not in _FALSE

    def cache_root(self) -> Path:
        """Directory holding the builds."""
        default = Path.home() / ".cache" / self.name / "kernels"
        return Path(os.environ.get(f"{self.env_prefix}_KERNEL_CACHE", default)) / "c"

    def fallback_root(self) -> Path:
        """Directory for builds when :meth:`cache_root` is not writable."""
        return Path(tempfile.gettempdir()) / f"{self.name}-kernels" / "c"

    @staticmethod
    def _compiler_version(compiler: list[str], hint: str = "") -> str:
        try:
            result = subprocess.run(
                [*compiler, "--version"],
                capture_output=True,
                text=True,
                check=False,
            )
        except OSError as error:
            raise MissingCompilerError(
                f"no compiler {' '.join(compiler)!r}{hint}"
            ) from error
        return result.stdout.splitlines()[0] if result.stdout else ""

    def build_key(
        self,
        source: Path,
        wrapper: str,
        include_dirs: Sequence[Path],
        libraries: Sequence[str] = (),
        library_dirs: Sequence[Path] = (),
    ) -> str:
        """Return a hash of what the build depends on.

        The sources (the kernel, the headers it includes, the wrapper), the
        compilers (also ``CXX`` for a C++ source, ``FC`` for a Fortran one),
        their versions and flags, the names of the libraries and the library and
        include directories (not the contents of the libraries), the Python
        version, and the CPU when the flags tune for it.

        Parameters
        ----------
        source : Path
            The C, C++ or Fortran source.
        wrapper : str
            The generated wrapper source.
        include_dirs : sequence of Path
            The include directories.
        libraries : sequence of str, optional
            The libraries the kernel is linked with.
        library_dirs : sequence of Path, optional
            The directories they are searched in.

        Returns
        -------
        str
            The first 16 hexadecimal digits of a SHA-256.
        """
        flags = self.flags()
        parts = [
            WRAPPER_VERSION,
            source.read_text(),
            wrapper,
            *sorted(_included_sources(source, include_dirs).values()),
            " ".join(self.compiler()),
            self._compiler_version(self.compiler()),
            " ".join(flags),
            sys.version,
            sysconfig.get_config_var("EXT_SUFFIX") or "",
            repr([[str(d) for d in include_dirs], list(libraries)]),
            repr([str(d) for d in library_dirs]),
        ]
        if _is_cxx(source):
            compiler = self.cxx_compiler()
            parts += [
                CXX_STANDARD,
                " ".join(compiler),
                self._compiler_version(compiler),
            ]
        if _is_fortran(source):
            compiler = self.fortran_compiler()
            flags = [*flags, *self.fortran_flags()]
            parts += [
                " ".join(compiler),
                self._compiler_version(compiler, NO_FORTRAN_HINT),
                " ".join(self.fortran_flags()),
            ]
        if any("native" in flag for flag in flags):
            parts.append(_cpu_identity())
        return hashlib.sha256("\0".join(parts).encode()).hexdigest()[:16]

    def _build(
        self,
        source: Path,
        wrapper: str,
        stem: str,
        include_dirs: Sequence[Path],
        staging: Path,
        instances: str | None = None,
        libraries: Sequence[str] = (),
        library_dirs: Sequence[Path] = (),
    ) -> Path:
        build = staging / "build"
        build.mkdir()
        wrapper_path = build / f"{stem}_wrapper.c"
        wrapper_path.write_text(wrapper)
        kernel_source = source
        if instances is not None:
            # a generic C++ kernel: the instances include the source
            kernel_source = build / f"{stem}_instances.cpp"
            kernel_source.write_text(instances)
        suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
        # the wrapper must call this kernel, not a function of that name in another image
        # (libm's `gamma`; on macOS another kernel, with a wrapper as FC=mpifort that links
        # with a flat namespace)
        link = (
            ["-bundle", "-undefined", "dynamic_lookup"]
            + [f"-Wl,-exported_symbol,_PyInit_{stem}"]
            if sys.platform == "darwin"
            else ["-shared", "-Wl,-Bsymbolic-functions"]
        )
        includes = [
            f"-I{sysconfig.get_paths()['include']}",
            f"-I{source.parent}",
            *(f"-I{directory}" for directory in include_dirs),
        ]
        output = ["-o", str(build / f"{stem}{suffix}")]
        # after the objects (the linker drops libraries named before their use), with the
        # directories also searched when the extension is loaded
        search = [f"{o}{d}" for d in library_dirs for o in ("-L", "-Wl,-rpath,")]
        link_libraries = [*search, *(f"-l{library}" for library in libraries)]
        linker = [*self.compiler(), *self.flags()]
        if _is_cxx(source) or _is_fortran(source):
            # the wrapper as C, linked by the kernel's compiler, which adds its runtime
            linker = (
                [*self.fortran_compiler(), *self.fortran_flags()]
                if _is_fortran(source)
                else [*self.cxx_compiler(), CXX_STANDARD, *self.flags()]
            )
            kernel_object = build / f"{stem}_kernel.o"
            wrapper_object = build / f"{stem}_wrapper.o"
            commands = [
                [
                    *linker,
                    "-fPIC",
                    *includes,
                    "-c",
                    str(kernel_source),
                    "-o",
                    str(kernel_object),
                ],
                [
                    *self.compiler(),
                    *self.flags(),
                    "-fPIC",
                    *includes,
                    "-c",
                    str(wrapper_path),
                    "-o",
                    str(wrapper_object),
                ],
                [
                    *linker,
                    *link,
                    str(kernel_object),
                    str(wrapper_object),
                    *link_libraries,
                    *output,
                ],
            ]
        else:
            commands = [
                [
                    *linker,
                    "-fPIC",
                    *link,
                    *includes,
                    str(source),
                    str(wrapper_path),
                    *link_libraries,
                    *output,
                ]
            ]
        for command in commands:
            try:
                result = subprocess.run(
                    command,
                    capture_output=True,
                    text=True,
                    check=False,
                    # every Fortran compiler writes .mod files to the current directory
                    cwd=build if _is_fortran(source) else None,
                )
            except OSError as error:
                raise MissingCompilerError(f"no compiler {command[0]!r}") from error
            if result.returncode != 0:
                missing = [
                    library
                    for library in libraries
                    if not _links(
                        [*linker, "-shared", *search, f"-l{library}"], staging
                    )
                ]
                reason = (
                    f" the kernel folder {source.parent} declares libraries the linker "
                    f"does not find: {', '.join(missing)} (library_dirs: "
                    f"{', '.join(map(str, library_dirs)) or 'none'})"
                    if missing
                    else ""
                )
                raise RuntimeError(
                    f"building the {_language(source)} kernel {source.name} failed:"
                    f"{reason}\n"
                    f"{' '.join(command)}\n{result.stdout}{result.stderr}"
                )
        return build

    def compile(
        self,
        source: str | Path,
        name: str,
        reference: Callable[..., Any],
        include_dirs: Sequence[str | Path] = (),
        libraries: Sequence[str] = (),
        library_dirs: Sequence[str | Path] = (),
    ) -> Callable[..., Any]:
        """Return the compiled kernel ``name`` of ``source``, building it on first use.

        Parameters
        ----------
        source : str or Path
            The C source (``<name>_c.c``), the C++ source (``<name>_cpp.cpp``,
            any suffix of :data:`CXX_SUFFIXES`), which defines ``name`` as
            ``extern "C"``, or the Fortran source (``<name>_f.f90``), which
            defines it as ``bind(C)``.
        name : str
            The kernel function in it.
        reference : callable
            The Pyccel version, whose annotations give the arguments.
        include_dirs : sequence of str or Path, optional
            Directories for ``#include "..."`` (Fortran: ``include`` and
            ``.mod`` files) besides the source's own.
        libraries : sequence of str, optional
            External libraries to link with, by linker name (``"openblas"`` for
            ``-lopenblas``).
        library_dirs : sequence of str or Path, optional
            Directories they are searched in before the system's, when linking
            and when the kernel is loaded.

        Returns
        -------
        callable
            The kernel, called with the arguments of `reference`.

        Raises
        ------
        NotImplementedError
            If an annotation has no C form (see :func:`c_signature`).
        RuntimeError
            With the compiler output if the build fails, naming the libraries
            that were not found; or if there is no compiler.
        ImportError
            If a stored build does not load, e.g. because a library it was
            linked with is gone.
        PermissionError
            If neither the cache nor the fallback directory is writable.
        """
        source = Path(source).resolve()
        include_dirs = [Path(directory).resolve() for directory in include_dirs]
        library_dirs = [Path(directory).resolve() for directory in library_dirs]
        cxx = _is_cxx(source)
        signature = c_signature(reference, name, cxx=cxx)
        stem = f"{name}_{'f' if _is_fortran(source) else 'cpp' if cxx else 'c'}"
        wrapper = wrapper_source(name, stem, signature)
        instances = (
            instances_source(source, name, signature)
            if cxx and signature.generic
            else None
        )
        key = self.build_key(
            source, wrapper + (instances or ""), include_dirs, libraries, library_dirs
        )
        directory = f"{stem}-{key}"
        roots = [self.cache_root(), self.fallback_root()]
        for root in roots:
            if (root / directory).is_dir():
                try:
                    extension = _load_extension(root / directory, stem)
                except ImportError as error:  # a library it links with is gone
                    raise ImportError(
                        f"the build {root / directory} of {source} does not load, "
                        f"delete it to build again: {error}"
                    ) from error
                if extension is not None:
                    return getattr(extension, name)
        target = next((root / directory for root in roots if _writable(root)), None)
        if target is None:
            raise PermissionError(f"No writable kernel cache among {roots}")
        # absolute: a Fortran build runs inside it, so a relative cache path must not move
        staging = Path(
            tempfile.mkdtemp(prefix=f".{stem}-", dir=target.parent)
        ).absolute()
        try:
            build = self._build(
                source,
                wrapper,
                stem,
                include_dirs,
                staging,
                instances,
                libraries,
                library_dirs,
            )
            _check_importable(build, stem)
            try:
                os.rename(build, target)
            except OSError:
                pass  # another process published the same build first
        finally:
            shutil.rmtree(staging, ignore_errors=True)
        extension = _load_extension(target, stem)
        if extension is None:
            raise ImportError(
                f"compiled {_language(source)} kernel {stem} not found in {target}"
            )
        return getattr(extension, name)

    def __repr__(self) -> str:
        return f"CCache({self.name!r}, env_prefix={self.env_prefix!r})"
