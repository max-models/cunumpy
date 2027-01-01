---
title: "Installation"
---

## Install the package

```bash
uv add cunumpy
```

This installs CuNumpy with its two dependencies, NumPy and `array-api-compat`.
That is all that is needed for the CPU (NumPy) backend, and CuNumpy runs on any
platform NumPy runs on, including [Pyodide](/cunumpy/pyodide/). CuNumpy requires
Python 3.10 or newer.

## Add GPU support

The GPU backend uses [CuPy](https://cupy.dev). CuNumpy does not install CuPy or
CUDA itself, because the right CuPy package depends on the CUDA version of the
machine. Install the CuPy wheel that matches your CUDA toolkit or driver, for
example:

```bash
uv add cupy-cuda12x   # CUDA 12.x
uv add cupy-cuda13x   # CUDA 13.x
```

CuNumpy supports CuPy 14.0 or newer (`xp.MIN_CUPY_VERSION`); the GPU CI tests
14.0 and the newest release. CuPy 13 lacks parts of `cupyx.scipy` that
CuNumpy relies on (`interpolate.UnivariateSpline`, `NdBSpline`,
`CubicSpline`, ...): selecting the CuPy backend with an older CuPy warns.
`xp.backend_info()` shows the installed and the minimum version.

On HPC clusters, load the site's CUDA module first and check the CuPy
installation guide for the matching package name. Then verify that CuNumpy can
use it:

```python
import cunumpy as xp

print("CuPy usable:", xp.cupy_available())
print("visible GPUs:", xp.cuda.device_count())

xp.set_backend("cupy")
print("active backend:", xp.get_backend())  # 'cupy' if the GPU works
```

If `cupy_available()` is `False`, CuNumpy quietly falls back to NumPy when CuPy
is requested. See [Troubleshooting](/cunumpy/troubleshooting/) for the usual causes.

## Apple silicon GPUs

CuPy does not run on Macs. The GPU of an Apple silicon Mac can run
[Metal kernels](/cunumpy/kernels/metal-kernel/) on NumPy float32 arrays through MLX:

```bash
uv add 'cunumpy[metal]'
```

```python
import cunumpy as xp

print("Metal usable:", xp.kernels.metal_available())
```

## Optional extras

| Extra | Installs | Use it for |
| --- | --- | --- |
| `cunumpy[metal]` | `mlx` (Apple silicon Macs only) | [`MetalKernel`](/cunumpy/kernels/metal-kernel/) on the Mac GPU |
| `cunumpy[test]` | `pytest`, `coverage` | running the test suite, using `cunumpy.kernel_testing` |
| `cunumpy[test-compiled]` | the above plus `pyccel` | tests that compile host kernels with Pyccel |
| `cunumpy[docs]` | `griffe` | building this documentation (the API reference) |
| `cunumpy[dev]` | all of the above plus formatters | developing CuNumpy itself |

For MPI programs, install `mpi4py` against your MPI library as usual. For GPU
MPI the library must be CUDA-aware; see [Multi-GPU programs with
MPI](/cunumpy/guides/mpi/).

## Install from source

```bash
git clone https://github.com/max-models/cunumpy.git
cd cunumpy
uv sync --extra dev
uv run pytest tests/unit
```

Tests that need a GPU are skipped automatically where CuPy is not functional.

On `devel`, cunumpy is developed against the `devel` branches of the other max-models packages
(currently maybempi and scope-profiler): `uv sync` picks them up from `[tool.uv.sources]`. CI
does the same for pull requests to `devel`; pull requests to `main` and the PyPI release set
`UV_NO_SOURCES=true` and use PyPI versions only. `requirements-devel.txt` is for the GitLab GPU
jobs and the Pyodide wheels, which do not use `uv sync`.

## Environment variables

| Variable | Effect |
| --- | --- |
| `CUNUMPY_BACKEND=cupy` | start with the CuPy backend instead of NumPy (read once, at import) |
| `CUNUMPY_CUDA_DEBUG=1` | enable [CUDA debug mode](/cunumpy/kernels/debugging/) for all kernels |
| `CUNUMPY_HOST_KERNEL_IMPLEMENTATION=numpy` | choose the host kernel implementation (read at import) |
| `CUNUMPY_DEVICE_KERNEL_IMPLEMENTATION=cuda` | require CUDA for device kernel dispatch (read at import); unset allows the kernel's configured fallback |
| `CUNUMPY_CHECK_LAYOUT=1` | raise when a kernel call leaves its C++ version because an array is not C-contiguous, or when that version failed to build (read at import, see [C and C++ kernels](/cunumpy/kernels/c-kernel/)) |
| `MAYBEMPI=1` / `0` | require MPI / use serial MPI regardless of launcher detection (read by [maybempi](https://max-models.github.io/maybempi/)) |
| `CUNUMPY_FAKE_CUPY=1` | install the strict CPU stand-in for CuPy for tests |
| `CUNUMPY_REQUIRE_CUDA=1` | require a real usable GPU when starting the test suite (CI guard) |

The two kernel implementation variables are case-insensitive and stripped of
whitespace; an unset or empty value means the default (automatic) selection,
and an unsupported value raises `ValueError` when CuNumpy is imported.

Use `CUNUMPY_BACKEND` in job scripts; the former `ARRAY_BACKEND` setting is no
longer read. Standard toolchain/device variables such as `CXX` and
`CUDA_VISIBLE_DEVICES` keep their standard meanings.

Use `CUNUMPY_HOST_KERNEL_IMPLEMENTATION` instead of the former
`CUNUMPY_KERNEL_IMPLEMENTATION`, which is no longer read. This selects host
implementations only; CUDA dispatch is unaffected. The Python functions
`set_host_kernel_implementation`, `get_host_kernel_implementation`, and
`use_host_kernel_implementation` provide runtime selection under `xp.kernels`.

MPI launchers also export node-local rank variables (`OMPI_COMM_WORLD_LOCAL_RANK`,
`SLURM_LOCALID`, ...), which `xp.mpi.local_rank()` reads to pick a GPU per process.

## Build the documentation

The site is built with Astro and Starlight (Node 22 or newer):

```bash
make docs-install   # the docs extra and the npm packages
make docs-build     # output in docs/dist
```

See [Building the docs](/cunumpy/development/docs/).
