---
title: "Fortran host kernels"
description: "A <name>_f.f90 next to the Pyccel version, for existing Fortran code, intrinsics and library calls."
---

A kernel folder may hold a Fortran version of its host kernel, `<name>_f.f90`,
next to the Pyccel one. Use it for what Pyccel cannot express: existing Fortran
code, Fortran's array intrinsics, or BLAS, LAPACK and FFT calls inside the
kernel. It is built, cached and called like the [C
version](/cunumpy/kernels/c-kernel/), with the same arguments.

## The subroutine

The Fortran version is a subroutine declared `bind(C)` that takes the
arguments of the Pyccel version, in the same order. Every array is followed by
its shape:

| Pyccel annotation | Fortran dummy arguments (`iso_c_binding` kinds) |
| --- | --- |
| `float` | `real(c_double), value :: a` |
| `float32` | `real(c_float), value :: a` |
| `int`, `int64` | `integer(c_int64_t), value :: n` |
| `int32` | `integer(c_int32_t), value :: n` |
| `bool` | `logical(c_bool), value :: flag` |
| `float[:]` | `real(c_double) :: x(x_shape(1))` and `integer(c_int64_t) :: x_shape(1)` |
| `float[:,:]` | `real(c_double) :: x(x_shape(2), x_shape(1))` and `integer(c_int64_t) :: x_shape(2)` |

Arrays of the other element types take the kinds of their scalars. Declare a
shape before the array that uses it. `bind(C)` alone gives the lower-case name;
a kernel with capitals needs `bind(C, name="...")`.

**The axes are reversed.** The memory is not copied or transposed: it is in C
order, where the last axis is contiguous, and in Fortran the first one is. So
the shape arrives in Python's order and the array is declared with it reversed:
Python's `x[i, j]` is `x(j + 1, i + 1)`, and the inner loop runs over the first
Fortran index. An array declared `x(x_shape(1), x_shape(2))` compiles and runs,
and is wrong unless it is square and symmetric.

```python
# my_sim/kernels/scale_rows/scale_rows_pyccel.py
def scale_rows(x: "float[:,:]", w: "float[:]") -> None:
    """x[i, j] *= w[i]."""
    for i in range(x.shape[0]):
        for j in range(x.shape[1]):
            x[i, j] *= w[i]
```

```f90
! my_sim/kernels/scale_rows/scale_rows_f.f90
subroutine scale_rows(x, x_shape, w, w_shape) bind(C)
  use, intrinsic :: iso_c_binding
  implicit none
  integer(c_int64_t), intent(in) :: x_shape(2), w_shape(1)
  real(c_double), intent(inout) :: x(x_shape(2), x_shape(1))
  real(c_double), intent(in) :: w(w_shape(1))
  integer(c_int64_t) :: i

  !$omp parallel do
  do i = 1, x_shape(1)
    x(:, i) = w(i) * x(:, i)
  end do
end subroutine scale_rows
```

```python
# my_sim/kernels/scale_rows/__init__.py
from my_sim.kernels import KERNEL_PACKAGE

kernel = KERNEL_PACKAGE.from_folder(__name__)
```

- Fortran assumes that an array it writes does not overlap another argument. Do
  not pass the same array twice if the kernel writes it.
- The file may define modules and other procedures; their `.mod` files go to
  the build folder, never next to the source. Code shared by several kernels
  comes in with `include "file.inc"`, which is part of the build key.
- A kernel [generic over the element
  type](/cunumpy/kernels/c-kernel/#float32-and-float64-from-one-kernel) defines
  one subroutine per instance, `push_float32` and `push_float64`, as in C.

## Calling BLAS and LAPACK

The folder declares the libraries of its C, C++ and Fortran kernels in its
`__init__.py` (see [External libraries](/cunumpy/kernels/c-kernel/#external-libraries)
for the paths and the C version of this kernel):

```python
# my_sim/kernels/matvec/__init__.py
from my_sim.kernels import KERNEL_PACKAGE

kernel = KERNEL_PACKAGE.from_folder(__name__, libraries=["blas"])
```

```python
# my_sim/kernels/matvec/matvec_pyccel.py
def matvec(a: "float[:,:]", x: "float[:]", y: "float[:]") -> None:
    """y = a x."""
    for i in range(a.shape[0]):
        y[i] = 0.0
        for j in range(a.shape[1]):
            y[i] += a[i, j] * x[j]
```

The matrix arrives with its axes reversed, so to Fortran it is the transpose
of Python's, and `y = a x` is a `dgemv` with `"T"`:

```f90
! my_sim/kernels/matvec/matvec_f.f90
subroutine matvec(a, a_shape, x, x_shape, y, y_shape) bind(C)
  use, intrinsic :: iso_c_binding
  implicit none
  integer(c_int64_t), intent(in) :: a_shape(2), x_shape(1), y_shape(1)
  real(c_double), intent(in) :: a(a_shape(2), a_shape(1)), x(x_shape(1))
  real(c_double), intent(inout) :: y(y_shape(1))
  external :: dgemv
  integer :: rows, columns

  rows = int(a_shape(2))
  columns = int(a_shape(1))
  y = 0
  if (size(a) == 0) return  ! BLAS ends the process for a leading dimension of 0
  call dgemv("T", rows, columns, 1.0_c_double, a, rows, x, 1, 0.0_c_double, y, 1)
end subroutine matvec
```

## Building and dispatch

A folder with `<name>_f.f90` gets the implementation `"fortran"`. A call runs the
first available of `"cpp"`, `"c"`, `"fortran"`, `"pyccel"`, `"numba"` and
`"numpy"`: with both `<name>_c.c` and `<name>_f.f90` the C version runs.
`xp.kernels.set_host_kernel_implementation("fortran")`, or
`CUNUMPY_HOST_KERNEL_IMPLEMENTATION=fortran` for a whole run, chooses the
Fortran one; `package="my_sim"` keeps the choice to one package.

- `FC` names the compiler (default `gfortran`: `apt install gfortran`, `brew
  install gcc`). It also links the extension, so its runtime is found. The
  generated wrapper is C and needs `CC` too.
- Flags: `-O3 -march=native` and OpenMP by default, as for C.
  `<PREFIX>_FORTRAN_FLAGS` replaces the first two and `<PREFIX>_OPENMP=0` drops
  OpenMP.
- On macOS the Fortran kernels run with OpenMP (gfortran brings its `libgomp`),
  unlike the C ones, whose Apple clang has none. `libgomp` and a `libomp` that
  another package loads work side by side, each with its own threads (see
  [Threads](/cunumpy/guides/threads/)).
- The build key covers the source and what it includes, the compilers with
  their versions and flags, and the declared libraries and paths. It does not
  cover the contents of a library or of a `.mod` file in `include_dirs`: after
  replacing a static library, delete the build.
- Without a Fortran compiler, or if the build fails, `"fortran"` is unavailable
  and a call runs the next implementation. The reason, with the compiler's
  message, is in `kernel.host_kernel.kernel.errors["fortran"]`.
- List the sources as package data, or the wheel lacks them:
  `[tool.setuptools.package-data] my_sim = ["kernels/*/*_f.f90"]`.
