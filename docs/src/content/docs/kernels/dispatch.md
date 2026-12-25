---
title: "Pairing host and CUDA kernels"
description: "Kernel holds a host kernel and, once it is written, its CUDA counterpart, and calls the one matching the active backend."
---

`Kernel` holds a host kernel and, once it is written, its CUDA counterpart, and
calls the one matching the active backend. `KernelCatalog` collects all kernels
of a package. Together they let a code base port its kernels incrementally while
every call site stays the same.

## `Kernel`

```python
import cunumpy as xp

AXPY = r"""
extern "C" __global__
void axpy(double a, const double* x, double* y, int n) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < n) y[i] += a * x[i];
}
"""


def axpy_host(a, x, y, n):
    for i in range(n):
        y[i] += a * x[i]


axpy = xp.kernels.Kernel(axpy_host, xp.kernels.CudaKernel(AXPY, "axpy"), name="axpy")

axpy(2.0, x, y, x.size)  # infer n_threads = x.shape[0]
```

* On the **NumPy backend** the host kernel is called with the positional
  arguments; `n_threads`, `grid`, `block`, `shared_mem` and `stream` are
  ignored.
* On the **CuPy backend** the CUDA kernel is launched; thread counts default to
  the first array's leading shape axes. Explicit `n_threads` or `grid` overrides
  this choice; `n_threads_from=None` requires an explicit size.
* A plain host function is wrapped in a [`PyccelKernel`](/cunumpy/kernels/pyccel-kernel/);
  pass `host_options={"outputs": (2,)}` to configure that wrapper, or pass a
  `PyccelKernel` you built yourself.
* Kernels take positional arguments only, passed to the selected kernel as
  they are: pass the host argument objects on the host and the CUDA ones on
  the device (see [Kernel arguments and structs](/cunumpy/kernels/arguments/)).
* `kernel.compile()` compiles the CUDA kernel now; `kernel.has_cuda` tells
  whether there is one.

### Kernels without CUDA version

`Kernel(host, None)` is a kernel not yet ported. On the CuPy backend:

* `missing_cuda="raise"` (default) raises `NotImplementedError`, naming
  `cuda_path` if given, the file where the CUDA kernel is expected.
* `missing_cuda="fallback"` calls the host kernel through `PyccelKernel`,
  copying the arrays to the host and back at every call. A `RuntimeWarning` is
  emitted once per kernel, and `count_transfers()` records a `fallback` event
  per call.

For the fallback to find device arrays inside your own objects, the wrapper
needs to know them: `host_options={"object_modules": ("my_package.",)}`.

`kernel.get_kernel()` returns the kernel for the active backend. Calling it
once at setup surfaces a missing CUDA kernel immediately instead of in the
middle of a run.

## `KernelCatalog`: one folder per kernel

`KernelCatalog.from_package()` finds kernels by convention:

```text
my_sim/kernels/
├── __init__.py               # catalog = xp.kernels.KernelCatalog.from_package(__name__)
├── push/
│   ├── push_kernels.py       # def push(...): ...        host kernel
│   └── push_cuda.cu          # __global__ void push(...)  CUDA kernel
├── deposit/
│   ├── deposit_kernels.py
│   └── deposit_cuda.cu
└── sort/
    └── sort_kernels.py       # not ported yet
```

```python
# my_sim/kernels/__init__.py
import cunumpy as xp

catalog = xp.kernels.KernelCatalog.from_package(__name__, missing_cuda="fallback")
```

```python
# anywhere in the code
from my_sim.kernels import catalog

catalog["push"](markers, dt, n_markers, n_threads=n_markers)
```

For every subfolder `<name>` containing `<name>_kernels.py`, the function
`<name>` in that module is the host kernel, and `<name>_cuda.cu` (or
`<name>_cuda_c.cu`) in the same folder, if present, provides the CUDA C kernel
`__global__ void <name>(...)`. Other `__global__` functions in that file are
ignored by the catalog (load them with `CudaKernel.all_from_file`). CUDA
kernels written in Python, the function `<name>` of `<name>_cupy_jit.py`
(`cupyx.jit`) or `<name>_numba_cuda.py` (numba-cuda), are device
implementations too, see [CUDA kernels in Python](/cunumpy/kernels/python-kernels/).
The suffixes are configurable with `host_suffix`, `cuda_suffix`,
`cupy_jit_suffix` and `numba_cuda_suffix`.

Options:

* `missing_cuda`: passed to every `Kernel`.
* `host_options`: `PyccelKernel` options for all host kernels, or a function of
  the kernel name for per-kernel output declarations:

  ```python
  OUTPUTS = {"push": (0,), "deposit": (2,)}
  catalog = xp.kernels.KernelCatalog.from_package(
      __name__,
      host_options=lambda name: {"outputs": OUTPUTS.get(name)},
  )
  ```

* `include_dirs`: extra include directories for the CUDA kernels. By default
  the source root of the top-level package is one, so a kernel can write
  `#include "my_sim/kernels/common.cuh"`. Each kernel's own folder is always
  searched.
* Other keyword arguments (`block_size`, `structs`, `options`, ...) go to every
  `CudaKernel.from_file()`.

A catalog is a read-only mapping: `catalog["push"]`, `"push" in catalog`,
`len(catalog)`, iteration over names. `KernelCatalog()` plus
`catalog.register(kernel)` builds one by hand.

### One folder, declared in its own `__init__.py`

`Kernel.from_folder()` builds the kernel of one folder, with the same options
as `from_package` (`from_package` calls it for every folder). The folder's
`__init__.py` can then declare its kernel, and code imports the kernel from
where it is written:

```text
my_sim/kernels/push/
├── __init__.py          # kernel = xp.kernels.Kernel.from_folder(__name__, ...)
├── push_pyccel.py       # "pyccel" (compiled with compile_host) and "python" (as is)
├── push_numba.py        # "numba": def push(...) decorated with numba.njit
├── push_numpy.py        # "numpy": vectorized
└── push_cuda.cu         # the CUDA kernel
```

```python
# my_sim/kernels/push/__init__.py
import cunumpy as xp

kernel = xp.kernels.Kernel.from_folder(
    __name__,
    host_suffix="_pyccel",
    compile_host=compile_kernels,  # see below
    dispatch="arrays",
    n_threads_from="first_array",
)
```

```python
# anywhere in the code
from my_sim.kernels.push import kernel as push

push(positions, velocities, dt)  # CUDA for CuPy arrays, host kernel otherwise
```

Per-kernel options (`missing_cuda`, launch defaults) then sit next to the
kernel instead of in mappings keyed by name.

### Several host implementations

Every file of the folder is one implementation; only the host side has a
choice. A call with host arrays runs the first available of `"cpp"`, `"c"`
(see [C and C++ host kernels](/cunumpy/kernels/c-kernel/)), `"fortran"`
([Fortran host kernels](/cunumpy/kernels/fortran-kernel/)), `"pyccel"`, `"numba"` and `"numpy"` (an implementation is unavailable if it fails to
compile or import), and the uncompiled `"python"` version, with a warning, if
none is. Device arrays run the CUDA kernel. To choose, use the same pattern as
for the array backend:

```python
xp.kernels.set_host_kernel_implementation("numpy")  # like xp.set_backend
with xp.kernels.use_host_kernel_implementation("numba"):  # like xp.use_backend
    push(positions, velocities, dt)
xp.kernels.set_host_kernel_implementation(None)  # back to the default
```

or `CUNUMPY_HOST_KERNEL_IMPLEMENTATION=numpy` for a whole run (read at import, like
`CUNUMPY_BACKEND`). A chosen implementation that a kernel does not have, or
cannot load, raises `LookupError` instead of running another one: a benchmark
of numba never silently measures NumPy.

The setting reaches every kernel, from every package. To reach only one
package's kernels, pass its top-level name: a test that compares a package's
NumPy and Pyccel versions still steps the packages it depends on, and those may
have no NumPy version at all:

```python
with xp.kernels.use_host_kernel_implementation("numpy", package="fluidplasma"):
    model.step()  # fluidplasma's kernels run their NumPy versions, patchwork's its own
```

A package's setting beats the global one; `get_host_kernel_implementation()`
returns the global one and `get_host_kernel_implementation("<package>")` the
package's, or None. `kernel.implementations` lists the
implementations, `kernel.selected()` names the one a call with host arrays runs
now (`kernel.selected(device=True)` for device arrays), and
`kernel.host_kernel.kernel.errors` holds why an implementation failed to load.

### Device implementation selection

A kernel can have three device implementations, tried in this order
(`xp.kernels.DEVICE_KERNEL_ORDER`): `"cuda_c"` (a `CudaKernel`), `"cupy_jit"`
and `"numba_cuda"` (CUDA kernels in Python, see [CUDA kernels in
Python](/cunumpy/kernels/python-kernels/)). A call with device arrays runs the
first one that loads. `"cuda"` requires any of them (no host fallback), and
`"cuda_c"`, `"cupy_jit"` or `"numba_cuda"` select exactly one, e.g. to compare a
Python port with the C one:

```python
xp.kernels.set_device_kernel_implementation("cuda")
assert xp.kernels.get_device_kernel_implementation() == "cuda"
with xp.kernels.use_device_kernel_implementation(None):
    push(positions, velocities, dt)  # automatic selection, normal fallback policy
xp.kernels.set_device_kernel_implementation(None)  # restore automatic selection
```

`CUNUMPY_DEVICE_KERNEL_IMPLEMENTATION=cuda` sets the same choice at import (the
value is case-insensitive and stripped of whitespace; an unsupported value makes
the import fail). The setter raises `ValueError` for unsupported values and
keeps the previous setting. The getter reports the requested setting, so it
returns `None` in automatic mode even when calls use CUDA. An explicit choice raises
`LookupError` for a missing (or not loadable) device implementation, including
kernels configured with `missing_cuda="fallback"`. The default (`None`, or an unset/empty environment
variable) preserves that fallback policy. This setting controls the device
dispatch of `Kernel` and `KernelCatalog` only: the array backend and host
implementation are selected independently, and direct `CudaKernel` (or CuPy
`RawKernel`) calls are not affected. Like the other selections it is global,
not per thread.

## Compiled Pyccel host kernels

By default the host kernel is the Python function itself, which is fine for
NumPy-vectorized code but slow for the loops of a Pyccel kernel. cunumpy does
not compile Pyccel code, but `from_package` can call your compile function on
each host kernel module, on the kernel's first call, and fall back to another
version when that fails (no Pyccel, no compiler):

```python
import cunumpy as xp

from my_sim.kernels.numpy_versions import NUMPY_VERSIONS  # {"push": push_numpy, ...}

# builds once with `pyccel compile`, kept in ~/.cache/my-sim/kernels for later runs
compile_kernels = xp.kernels.PyccelCache("my-sim")

catalog = xp.kernels.KernelCatalog.from_package(
    __name__,
    host_suffix="_pyccel",  # push/push_pyccel.py next to push/push_cuda.cu
    dispatch="arrays",  # see "Choosing the kernel by where the arrays are"
    compile_host=compile_kernels,
    host_fallback=NUMPY_VERSIONS,
)
```

Without `compile_host` the plain Python functions are called; without
`host_fallback` a kernel whose compilation fails runs its uncompiled Python
function, with a warning. `Kernel.from_folder()` takes `compile_host` too (pass
a fallback there as `extra_implementations={"numpy": ...}`), and
`CompiledHostKernel(module, name, compiler, fallback=...)` wraps a single host
kernel by hand.

`host_fallback` becomes each kernel's `"numpy"` implementation (see "Several
host implementations" above); `catalog["push"].host_kernel.kernel.available("pyccel")`
reports whether the compiled version builds, and `catalog["push"].selected()`
which version runs. To test the path of a machine without Pyccel, run the code
inside `with xp.kernels.use_host_kernel_implementation("numpy"):` (or set
`CUNUMPY_HOST_KERNEL_IMPLEMENTATION=numpy` for a whole run); give `package=` to
keep it to the package under test.

`epyccel` compiles again on every call, in every process. `PyccelCache(name)`
compiles a module once with the `pyccel compile` command and keeps the build
on disk, keyed on the module source, the OpenMP setting, the compiler flags, the Pyccel, NumPy and
Python versions and the platform, so only the first run after an edit compiles:

- builds go to `~/.cache/<name>/kernels`, or the directory in
  `<NAME>_KERNEL_CACHE`; if that is not writable, to `<tmp>/<name>-kernels`;
- modules are built with OpenMP; `<NAME>_OPENMP=0` builds them serial, except
  modules that call the OpenMP runtime;
- `<NAME>_FLAGS` passes extra C compiler flags, such as `-march=native` (none by
  default: such a build may not run on another CPU); they are part of the key;
- a module adds its own flags with a source line `# cunumpy: flags <flags>`, for
  example `# cunumpy: flags -ffast-math` in a kernel whose `exp` should vectorise;
  they come before those of `<NAME>_FLAGS` and are part of the key with the source;
- builds are published with an atomic rename, so MPI ranks compiling the same
  module on a cold cache never load a partial build;
- a new build is imported once in a subprocess before it is published; if that
  import fails or crashes the interpreter (an extension linked to `libpython` in
  a Python that has it built in), `compile` raises instead and nothing is
  stored, so the process that uses the cache does not crash;
- the key covers the sources of the modules the kernel imports too (below), so
  editing one of them rebuilds the kernel.

`<NAME>` is the name in upper case with `-` and `.` replaced by `_` (pass
`env_prefix=` to choose it).

#### Pyccel's options

Every option of `pyccel compile` can be given, as on its command line:

| from | for | example |
|---|---|---|
| `PyccelCache(..., pyccel_args=[...])`, `KernelPackage(..., pyccel_args=...)` | what a package's kernels need | `["--libs", "m"]` |
| `CUNUMPY_PYCCEL_ARGS` | every package | `--compiler-config ~/pyccel/icx.json` |
| `<NAME>_PYCCEL_ARGS` | one package | `--compiler-family LLVM --debug` |

A later source wins for single-valued options (`--language`, the compiler,
`--debug`); `--include`, `--libdir` and `--libs` accumulate, and `--flags` and
`--wrapper-flags` are joined (`<NAME>_FLAGS` is appended to `--flags`). Within
one source `--compiler-family` and `--compiler-config` exclude each other; a later
source's choice replaces the earlier one. `--openmp` turns OpenMP on even with
`<NAME>_OPENMP=0`.

The options that change a build are part of the key: the language, the compiler
family, the contents of the JSON configuration, the compiler and the first line
of its `--version` (the configuration's `exec`, or the family's from `pyccel
config export`; `mpi_exec` with `--mpi`), `--flags`, `--wrapper-flags`, the debug
setting (`--debug`, `--no-debug` or `PYCCEL_DEBUG_MODE`), `--include`,
`--libdir`, `--libs`, `--mpi` and OpenMP. A build with another compiler, or after
a compiler upgrade, is therefore a new build. The output options (`-v`,
`--developer-mode`, `--conda-warnings`, `--time-execution`) reach Pyccel but not
the key. The headers in an `--include` directory are not keyed: clear
`<NAME>_KERNEL_CACHE` after editing one.

Options that give no importable extension are refused with the reason: `-x`,
`-e`, `-t` (they stop before the build), `--output` (the cache sets it),
`--export-compiler-config` and `--language python`. An unknown option, both a
family and a configuration in one source, or a missing configuration file raise
`ValueError` naming the variable. `cache.options()` returns the parsed
`xp.kernels.PyccelOptions`, and `cunumpy compile --list` prints each package's
command and compiler.

For a compiler configuration or a family other than GNU, Pyccel builds its STC
library with `meson` and `ninja` (`uv add meson ninja`) unless it finds one
under `~/.pyccel/<family>/STC`. To build every kernel before a run, for example
before starting MPI ranks, compile the catalog's host kernels:

```python
results = catalog.compile_host(jobs=8)  # {"push": {"c": None, "pyccel": None}, ...}
```

`Kernel.compile_host()` builds every compiled version a kernel has (C++, C, Fortran
and Pyccel; a kernel with a C or Fortran version runs its Pyccel one for strided arrays, so both
are built), not only the one a call would select; it returns the error of each
version that fails instead of raising. From the shell, `cunumpy compile` does
this for every installed package (see "Compiling every package ahead of the
first call" below).

Packages that compile their kernels at install time with the `pyccel` command
do not need `compile_host`: the compiled modules are imported like the Python
ones.

### Code shared between kernels

A Pyccel kernel can import functions from other modules, also from other
packages, and the cache builds them with it:

```python
# other_pkg/kernels/boris_pyccel.py
from pyccel.decorators import inline


@inline
def boris_rotate(vx: float, vy: float, vz: float, tx: float, ty: float, tz: float): ...


# my_sim/kernels/push/push_pyccel.py
from other_pkg.kernels.boris_pyccel import boris_rotate
```

`PyccelCache.dependencies(module)` lists them: every `from <module> import ...`
(also relative) of a module with a Python source outside the standard library,
NumPy and Pyccel, and their own imports in turn. They are copied into the
staging folder under flat names (`other_pkg__kernels__boris_pyccel`, with the
imports rewritten) and built before the kernel, into the same output folder.
Pyccel links their code into the kernel's extension, which is the only file
kept, and inlines their `@inline` functions, which it does only from a
top-level module. A cycle of imports is an `ImportError`. In Python (the
`"python"` implementation) the imports work as written.

### One set of options per package

A package with many kernel folders passes the same options to every
`from_folder()`. A `KernelPackage` holds them, with the package's
`PyccelCache`, so they are declared once:

```python
# my_sim/kernels/__init__.py
KERNEL_PACKAGE = xp.kernels.KernelPackage("my-sim")

# my_sim/kernels/push/__init__.py
from my_sim.kernels import KERNEL_PACKAGE

kernel = KERNEL_PACKAGE.from_folder(__name__)

# my_sim/kernels/push/push_metal.py
_KERNEL = KERNEL_PACKAGE.metal_kernel("push", SOURCE, ["x", "v"], ["x_new"])
```

The defaults are `host_suffix="_pyccel"`, `dispatch="arrays"` (see below),
`block_size=256` and `n_threads_from="last_axis"` (the marker count of a
component-major `(ncomp, N)` array). A folder overrides any of them in its own
call, e.g. `KERNEL_PACKAGE.from_folder(__name__, n_threads_from=rows)`;
`KERNEL_PACKAGE.options` are the same options for
`KernelCatalog.from_package()`. `metal_kernel()` builds a `MetalKernel` with
`threadgroup=256`, `float64="cast"` and `init_value=0`.

A CUDA source that includes another package's header (`#include
"other_pkg/kernels/cell.cuh"`) needs that package's source root as an include
directory; `xp.kernels.source_roots()` finds it without importing the package:

```python
kernel = KERNEL_PACKAGE.from_folder(
    __name__, include_dirs=xp.kernels.source_roots("my_sim", "other_pkg")
)
```

### Compiling every package ahead of the first call

A package with kernel folders registers the package that holds them under the
entry point group `cunumpy.kernels`, in its `pyproject.toml`:

```toml
[project.entry-points."cunumpy.kernels"]
my-sim = "my_sim.kernels"
```

`cunumpy compile` then builds the host kernels of every registered package that
is installed, one line per kernel, so that no test or run compiles them at its
first call (e.g. once on a new machine, or after an upgrade of Pyccel or NumPy):

```console
$ cunumpy compile --list
my-sim (my_sim.kernels): 12 kernels, 12 with compiled host versions, 9 with CUDA
$ cunumpy compile              # every registered package; or: cunumpy compile my-sim
ok     my-sim.push: c, pyccel
FAILED my-sim.sort: pyccel: RuntimeError: pyccel compile failed ...
ok     my-sim.plain: nothing to compile
my-sim: 12 kernels in 41.3 s
```

- `KernelCatalog.from_kernel_folders("my_sim.kernels")` collects the kernels:
  the `Kernel` defined in each folder's `__init__.py`, with that folder's
  options; a `tests` subpackage is skipped.
- The builds go to the package's caches (`~/.cache/<name>/kernels`), keyed as
  above: `<NAME>_FLAGS`, `<NAME>_C_FLAGS` and `<NAME>_OPENMP` apply as at a
  call, so set them the same way for the compile and for the runs. A second
  `cunumpy compile` loads every build from the cache.
- `--jobs N` compiles N kernels at a time (default: the number of CPUs);
  `--cuda` also compiles the CUDA kernels (`compile_all()`, needs CuPy and a
  GPU). Metal kernels build at run time on macOS and are not compiled.
- The exit status is 1 if a kernel failed to compile or a package did not
  import (the others are still compiled), 2 for an unknown package name or
  `--cuda` without a GPU. A package's own command can reuse the arguments with
  `xp.kernels.add_compile_arguments(parser)` and run them with
  `xp.kernels.run_compile(args)`.
- A newly added entry point is seen after the package is installed again
  (`uv sync`): entry points are package metadata.

## Choosing the kernel by where the arrays are

`Kernel` picks the CUDA kernel on the CuPy backend. Real codes also hand host
arrays to kernels while CuPy is active: a diagnostic on a copy, a buffer staged
for MPI, a path that has no GPU version yet. With `dispatch="arrays"` such calls
run the host kernel:

```python
catalog = xp.kernels.KernelCatalog.from_package(__name__, dispatch="arrays")

catalog["gather"](positions, field, result, n_threads=n)  # CUDA if positions are CuPy
catalog["gather"](host_positions, host_field, host_result)  # host kernel, also on CuPy
```

The CUDA kernel runs if any top-level argument is on the GPU: a CuPy array, or
a CUDA argument object (`CudaArguments`, `CudaStructArguments`, a struct
value). Host arguments go to the host function directly: the call bypasses the
device-array conversion of `PyccelKernel`, so it costs nothing extra. On device
arguments without a CUDA kernel, `missing_cuda` applies as usual.

The arguments of one call must then all be on one side, with the dtype and
layout the kernels take. `xp.kernels.as_kernel_array(value, like, dtype)` brings an
input to the side of the main array `like` (no copy if it already fits), and
`xp.kernels.kernel_output(out, like, dtype)` gives the buffer for an output, copied
back into `out` after the block if it had to be converted:

```python
from functools import partial

convert = partial(xp.kernels.as_kernel_array, like=field, dtype=float)
with xp.kernels.kernel_output(result, like=field, dtype=float) as buffer:
    catalog["gather"](convert(positions), convert(field), buffer, n_threads=n)
```

For a kernel that writes several arrays, `xp.kernels.kernel_outputs(*outs, like=...,
dtype=...)` does the same for all of them in one block, which is cheaper at every
step than nested `kernel_output` blocks:

```python
with xp.kernels.kernel_outputs(pos, vel, like=field, dtype=float) as (p, v):
    catalog["push"](p, v, convert(field), dt)
```

Pyccel host kernels also take arrays in C order with gaps, such as the stored
markers `storage[:, :n]` of a component-major buffer with spare capacity. Pass
`strided=True` to both helpers to hand those over without a copy on the host
(see [Array ordering and strides](/cunumpy/guides/array-ordering/)).

## Same parameters on both sides

The call site is the same for both kernels only if they take the same
parameters in the same order. Check it once, in a test:

```python
def test_kernel_signatures():
    catalog.check_signatures()
```

It compares the parameter names of each host function (for a compiled host
kernel, its Python source, or the `__pyccel__/<module>.pyi` stub that pyccel
writes next to a compiled extension module) with the parsed `__global__`
signature, and the parameters of a compiled host kernel's fallback with the host
function's, and lists every kernel that differs, e.g.
`kernel 'push': the host kernel takes (x, v, dt, n), the CUDA kernel (x, v, n, dt)`.

## Porting status and setup

```python
print(catalog.summary())
# CUDA kernels: 2 of 3 (missing: sort)

catalog.without_cuda  # ['sort']
catalog.with_cuda  # ['deposit', 'push']
```

`summary()` is handy for a `--status` command line flag or the start-up log.

At setup, on the GPU backend, compile everything at once:

```python
if xp.cupy_backend:
    catalog.compile_all(jobs=8)  # threads; jobs=None uses all CPUs
```

All kernels are compiled even if one fails; the first error is raised
afterwards. On later runs CuPy loads the binaries from its disk cache, so this
is fast.

`from_package()` also warns about kernel names that pyccel's Fortran backend
cannot compile: the wrapper module `bind_c_<name>_kernels` must fit Fortran's
63-character limit, so a kernel name has at most 48 characters
(`check_name_length=False` silences it, e.g. for the C backend).

## Launch size from the arguments

When the number of threads is a property of an argument (the marker count of
a particle argument object), set it once instead of at every call site:

```python
catalog["push"].cuda_kernel.n_threads_from = lambda args: args[0].n_markers
push(args_markers, dt)  # no n_threads needed, on either backend
```

An explicit `n_threads` or `grid` still wins.

## Calls in a tight loop

A call of a `Kernel` costs one to two microseconds on top of the kernel: it
picks the kernel, opens its profiling region and checks whether arrays must be
converted. That adds up for many small calls, e.g. one per patch and step.
`resolve` returns what a call with such arguments runs, the plain host function
(for example the Pyccel-compiled one) for host arrays:

```python
deposit_patch = deposit.resolve(*patch_arguments[0])
for args in patch_arguments:
    deposit_patch(*args)  # no dispatch, no profiling region
```

For device arguments it returns the `CudaKernel` (see `bind` in [Writing CUDA
kernels](/cunumpy/kernels/cuda-kernel/#repeated-launches) for its launch
overhead). Resolve again after changing the backend, the host implementation
or the kind of arguments. `PyccelKernel.resolve` does the same for a single
host kernel.

## Recommended project layout

* One folder per kernel, the host kernel and its CUDA port side by side, so a
  reviewer sees both at once.
* Shared device helpers (`__device__` functions) in `.cuh` headers next to the
  kernels or in a `common/` folder, included with quotes. Test them with
  `device_function_kernel` ([Testing kernels](/cunumpy/kernels/testing/)).
* Generated struct headers (`write_cuda_header`) committed next to the kernels,
  with a test that they are up to date.
* One parametrised parity test over `catalog.parity_cases()`, and
  `catalog.check_signatures()` in a test.
* Declare the `.cu` and `.cuh` files as package data (e.g.
  `[tool.setuptools.package-data] my_sim = ["kernels/*/*_cuda.cu",
  "kernels/*.cuh"]`); otherwise wheels contain the host kernels but no CUDA
  sources, and every kernel looks unported after `pip install`.
* `missing_cuda="fallback"` while porting, `"raise"` once the time loop is fully
  ported.
