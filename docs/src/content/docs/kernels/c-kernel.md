---
title: "C and C++ host kernels"
description: "A <name>_c.c or <name>_cpp.cpp next to the Pyccel version, for loops the compiler must vectorise."
---

A kernel folder may hold a C version of its host kernel, `<name>_c.c`, next to
the Pyccel one. Use it for the loops that decide a program's speed and that
the compiler must vectorise: Pyccel's generated C reads arrays through generic
strided accessors, which stops most vectorisation. In picnic's 3D particle push
(trilinear gather of E and B, Boris rotation, drift; one million markers sorted
by cell, one core with AVX-512) a scalar loop took 57 ns per marker, the Pyccel
version with `#$ omp simd` and `-O3 -march=native` about 20 ns, and the C version
with `#pragma omp simd` 9.9 ns.

## The function

The C function takes the arguments of the Pyccel version, in the same order,
and returns `void`:

| Pyccel annotation | C parameters |
| --- | --- |
| `float` | `double` |
| `float32` | `float` |
| `int`, `int64` | `int64_t` |
| `int32` | `int32_t` |
| `bool` | `bool` |
| `float[:,:]` | `double *x, const int64_t *x_shape` |
| `float32[:]` | `float *x, const int64_t *x_shape` |
| `int[:]` | `int64_t *x, const int64_t *x_shape` |
| `int32[:,:,:]` | `int32_t *x, const int64_t *x_shape` |
| `bool[:]` | `bool *x, const int64_t *x_shape` |

Arrays arrive C-contiguous, with their shape. A kernel call with a strided NumPy
array (a column slice, `x[:, ::2]`) runs the next implementation instead, Pyccel
where it builds, so a C version can sit next to a kernel whose callers pass views.
Calling the C implementation itself with such an array, another element type or
another number of dimensions raises `TypeError`.

`kernel.selected()` still says `"cpp"` for such a call. If the next implementation is
the NumPy or Python one, the kernel warns once. To find every such call, run the
tests with `CUNUMPY_CHECK_LAYOUT=1` (or `xp.kernels.set_layout_check(True)`): it
raises `xp.kernels.StridedArrayError`. Create the array in C order then, or copy it
with `xp.ascontiguousarray`. A kernel that takes strided arrays on purpose says so,
`from_folder(__name__, strided=True)`; its Pyccel or numba version may run. Choosing
`"cpp"`, `"c"` or `"fortran"` with `set_host_kernel_implementation` raises the same
error, also without the check.

```c
// my_sim/kernels/axpy/axpy_c.c, next to axpy_pyccel.py:
//   def axpy(x: "float[:]", y: "float[:]", a: float) -> None
#include <stdint.h>

void axpy(double *x, const int64_t *x_shape, double *y, const int64_t *y_shape,
          double a) {
    (void)y_shape;
    #pragma omp simd
    for (int64_t i = 0; i < x_shape[0]; ++i) y[i] += a * x[i];
}
```

## C++

A `<name>_cpp.cpp` is the C++ version: the same function and parameters,
declared `extern "C"`, compiled as C++17. Inside it may use templates, classes
and the standard library (`std::vector`, `<algorithm>`), e.g. for geometry
code that sorts and searches rather than only loops.

```cpp
// my_sim/kernels/axpy/axpy_cpp.cpp, next to axpy_pyccel.py
#include <cstdint>

extern "C" void axpy(double *x, const int64_t *x_shape, double *y,
                     const int64_t *y_shape, double a) {
    (void)y_shape;
    for (int64_t i = 0; i < x_shape[0]; ++i) y[i] += a * x[i];
}
```

It gets the implementation `"cpp"`, which a call prefers to `"c"` and
`"pyccel"`. The kernel is compiled with `CXX` (default `c++`), the generated
wrapper with `CC`, and the two linked by `CXX`; both compilers are part of
the build key.

## float32 and float64 from one kernel

A kernel generic over the element type is annotated as Pyccel takes it, with a
`TypeVar` constrained to array types. Pyccel compiles one module that takes
both; the C and C++ versions get one instance per element type, and the
wrapper picks it at each call from the first array annotated with the type
variable (another element type raises `TypeError`):

```python
# scale_pyccel.py
from typing import TypeVar

T = TypeVar("T", "float32[:]", "float64[:]")


def scale(x: "T", factor: float, n: int) -> None:
    for i in range(n):
        x[i] *= factor
```

The C++ version is a function template (not `extern "C"`); C++ deduces its
template arguments from the pointer types. Scalars and the other arrays keep
their types, so the markers can be stored in float32 and computed in double:

```cpp
// scale_cpp.cpp
#include <cstdint>

template <typename Real>
void scale(Real *x, const int64_t *x_shape, double factor, int64_t n) {
    for (int64_t i = 0; i < n; ++i) x[i] = static_cast<Real>(x[i] * factor);
}
```

The C version defines one function per instance, named after the element
types: `scale_float32` and `scale_float64` (with two type variables
`scale_float32_float64` and so on), e.g. from one macro. Each type variable
multiplies the instances, and each type variable needs distinct element types.

A kernel with arrays of several ranks would need one such type variable per
rank, and the instances would multiply. Constrain the type variable to
element types instead and index it with each array's rank: every parameter
then takes the same element type, so there is one instance per element type
(`push_float32`, `push_float64`):

```python
# push_pyccel.py
from typing import TypeVar

S = TypeVar("S", "float32", "float64")


def push(x: "S[:]", field: "S[:,:]", dt: float, n: int) -> None: ...
```

A scalar may be annotated `S` too, but Pyccel then takes only a NumPy scalar
of the arrays' dtype (`np.float32(0.1)`, not `0.1`), while the C wrapper
converts any number. Annotate scalars `float` (computed in double) unless the
arithmetic must be in the element type.

## External libraries

A kernel folder declares the libraries its C, C++ and
[Fortran](/cunumpy/kernels/fortran-kernel/) kernels call in its `__init__.py`:

```python
# my_sim/kernels/matvec/__init__.py
from my_sim.kernels import KERNEL_PACKAGE

kernel = KERNEL_PACKAGE.from_folder(__name__, libraries=["blas"])
```

```c
// my_sim/kernels/matvec/matvec_c.c, next to matvec_pyccel.py:
//   def matvec(a: "float[:,:]", x: "float[:]", y: "float[:]") -> None
#include <stdint.h>

void dgemv_(const char *trans, const int *m, const int *n, const double *alpha,
            const double *a, const int *lda, const double *x, const int *incx,
            const double *beta, double *y, const int *incy);

void matvec(double *a, const int64_t *a_shape, double *x, const int64_t *x_shape,
            double *y, const int64_t *y_shape) {
    (void)x_shape;
    // BLAS reads the C-ordered matrix as its transpose
    const int rows = (int)a_shape[1], columns = (int)a_shape[0], one = 1;
    const double alpha = 1.0, beta = 0.0;
    for (int64_t i = 0; i < y_shape[0]; i++) y[i] = 0.0;
    if (rows == 0 || columns == 0) return; // BLAS ends the process for lda = 0
    dgemv_("T", &rows, &columns, &alpha, a, &rows, x, &one, &beta, y, &one);
}
```

- A library may end the process on arguments it refuses instead of raising, so
  the kernel handles empty arrays before the call.
- `libraries` are linker names (`"openblas"` for `-lopenblas`), in link order.
- `library_dirs` are the directories of libraries outside the system's; they are
  searched when linking and when the kernel is loaded.
- `include_dirs` are the directories of headers. Given ones replace the default,
  the source root of the package; add it back with
  `xp.kernels.source_roots("my_sim")`.
- A relative path is relative to the kernel folder. The file is Python, so a
  path that differs between machines can be computed or read from the
  environment.
- All three are part of the build key. A library the linker does not find is
  named in the build error, with the kernel folder.

## Building and dispatch

`KernelPackage` passes its `c_cache` (a `CCache`) to `Kernel.from_folder` as
`compile_c`, so a folder with `<name>_c.c` gets the implementation `"c"`, which a
call prefers to `"fortran"` and `"pyccel"` (and `<name>_cpp.cpp` gets `"cpp"`, preferred to all). On first use the source is compiled, with a
generated CPython wrapper, into one extension module and kept in the package's
kernel cache under `c/`; a call then costs about as much as a Pyccel one
(0.3 µs). If the build fails, or there is no compiler, `"c"` is unavailable
(the reason is in `kernel.host_kernel.kernel.errors`) and the call runs the
next version. A failed build warns once per kernel and raises with
`CUNUMPY_CHECK_LAYOUT=1`; a machine without a compiler does neither. `set_host_kernel_implementation("pyccel")` chooses it
explicitly.

- `#include "..."` finds headers next to the source and in the folder's
  `include_dirs` (by default the source root, as for the CUDA versions); the
  headers are part of the build key.
- Flags: `-O3 -march=native` and OpenMP by default; `<PREFIX>_C_FLAGS`
  replaces the first two, `<PREFIX>_OPENMP=0` drops OpenMP, `CC` names the
  compiler. With `-march=native` the build key includes the CPU, so a cache
  shared by different machines holds one build per CPU.
- Keep the Pyccel version: it is the reference the tests compare against, and
  the fallback where no C compiler is available (Pyodide).
