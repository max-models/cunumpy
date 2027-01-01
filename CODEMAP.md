# CODEMAP: cunumpy

cunumpy gives one NumPy-like namespace (`import cunumpy as xp`) that runs on NumPy (CPU) or
CuPy (NVIDIA GPU, also ROCm through CuPy's HIP build), plus a kernel layer that pairs a host
kernel (Pyccel, C, Numba, NumPy or plain Python) with CUDA versions and picks one per call.
Around that it has explicit host/device transfers, MPI with device buffers, profiling of
transfers, SciPy on either backend, and explicit converters to JAX, PyTorch, MLX and Julia.
It builds on maybempi (serial MPI stand-in) and scope-profiler (profiling regions). Most of
the ecosystem depends on it: mpiarray, mpifield, mpiparticles, patchwork, plasmacoll,
simgeometry, picnic, and others (freeofcharge, beamtracer, tree-d-3d, struphy, OpenCR).

## Layout

```
src/cunumpy/
  __init__.py          top-level namespace: backend names copied in, re-exports from xp.py, submodules on first use
  __init__.pyi         type stub (exposes numpy names for completion)
  xp.py                ArrayBackend, set_backend/use_backend, to_numpy/to_cupy/to_cunumpy, get_array_module
  _numpy_compat.py     array_api_compat.numpy without loading numpy.random, numpy.testing, ... at import
  LLM_GUIDE.md         self-contained usage rules and decision table, shipped in the wheel
  kernels.py           public facade: Kernel, KernelCatalog, PyccelKernel, CudaKernel, PyccelCache, ...
  arguments.py         public facade: CudaArguments, CudaStruct, CudaStructArguments, write_cuda_header
  cuda/__init__.py     public facade: devices, streams/events, CUDA graphs, debug mode, header tools
  cuda/include/cunumpy/*.cuh  device headers: array_view, atomic, index, morton, random, reduce, scan
  algorithms.py        public facade: morton_*, hilbert_encode, sort_by_key, segment_sum, compact_by_mask
  memory.py            public facade: HostStaging, DeviceMirror, DeviceCopies
  mpi.py               maybempi re-exports + mpi_buffer, exchange, MPIStaging, CUDA-aware checks
  profiling.py         public facade: timed_region, nvtx_range, count_transfers, TransferBudget
  rng.py               public facade: random_streams, get_rng, philox_*
  optimize.py, integrate.py   SciPy solvers with device callbacks; batched newton on the device
  petsc.py             petsc_vec: PETSc Vec sharing memory with a NumPy/CuPy array
  threads.py           BLAS/OpenMP thread pools per MPI rank; `python -m cunumpy.threads`
  kernel_testing.py    pytest helpers: backend fixtures, fake CuPy sessions, kernel parity checks
  interop/             dlpack.py, jax.py, torch.py, mlx.py, julia.py; shared rules in _common.py
  _dispatch.py         Kernel (host + device versions, from_folder) and KernelCatalog (from_package)
  _kernel.py           PyccelKernel, HostImplementations, CompiledHostKernel, implementation settings
  _cuda_kernel.py      CudaKernel (NVRTC via cupy.RawKernel/RawModule), BoundLaunch, CudaKernelVariants
  _cuda_template.py    CudaKernelTemplate, cuda_kernel_from_file
  _cuda_structs.py     CudaArguments, CudaStruct, CudaStructArguments, write_cuda_header
  _cuda_launch.py      launch configuration shared with _python_kernels.py: block shape, thread counts
  _cuda_checks.py      checks and casts of the arguments of a call
  _cuda_signature.py   parse_cuda_signature, CudaParameter, C types and dtypes
  _cuda_source.py      shipped headers, resolve_includes, include_hash, cuda_kernel_names
  _python_kernels.py   CupyJitKernel (cupyx.jit), NumbaCudaKernel (numba-cuda)
  _metal_kernel.py     MetalKernel: Metal Shading Language on Apple GPUs through MLX
  _kernel_package.py   KernelPackage (shared cache and launch options of one package), source_roots
  _pyccel_cache.py     PyccelCache: `pyccel compile` in a subprocess, on-disk build cache
  _c_kernels.py        CCache: `<name>_c.c`, `<name>_cpp.cpp` and `<name>_f.f90` host kernels built with the system compilers
  _emulation.py        run CUDA C kernels on the CPU as C++ (tests without a GPU)
  _fake_cupy.py, _fake_cupy_impl.py, _fake_cupyx.py, _fake_cupyx_jit.py   strict host-memory CuPy stand-in
  _transfers.py        transfer event recording behind count_transfers/assert_no_transfers
  _scipy_backend.py    xp.scipy: ScipyNamespace forwarding to scipy or cupyx.scipy
  _scipy_host.py, _optimize.py, _linalg.py   host SciPy with device callbacks; newton; solve_circulant
  _host.py             host_call, evaluate_on_host, setup_on_host
  _device.py, _streams.py, _graphs.py   devices/memory/debug mode; streams and events; CudaGraph
  _staging.py, _mirror.py, _device_copies.py   implementations behind memory.py and to_host_async
  _mpi.py              implementations behind mpi.py
  _algorithms.py, _morton.py, _hilbert.py, _philox.py, _random_streams.py   behind algorithms.py and rng.py
  _kernels_src/radix_argsort/  internal C++ stable radix argsort (OpenMP) + NumPy fallback
  _fusion.py           fuse (cupy.fuse on CuPy arrays, plain call otherwise)
  _profiling.py, _profile_tags.py   timed_region, nvtx_range; the opt-in "cunumpy" profiler tag
tests/unit/            pytest suite (one file per feature), plus kernel fixture modules
tests/portable/        compiler-free tests also run in Pyodide (tests/pyodide/run.mjs)
testing/               cupyx_names.py (fake vs real cupyx.scipy names), smoke_wheel.py (wheel check)
profiling/             particles.py weak-scaling benchmark, scope-profiler job and site config
docs/                  Astro/Starlight site; content in docs/src/content/docs/
conftest.py            doctest namespace (xp, np) on the NumPy backend
.gitlab-ci.yml         GPU CI (NVIDIA and AMD) at MPCDF, triggered from .github/workflows/gpu_ci_trigger.yml
```

## Main objects

| Name | File | What it does, key methods |
|---|---|---|
| `ArrayBackend`, `array_backend` | `src/cunumpy/xp.py` | Process-wide backend state; `set`, `use_backend`, `add_listener` (used by `__init__.py` to recopy names). |
| `set_backend`, `use_backend`, `get_backend`, `backend_info` | `src/cunumpy/xp.py` | Select/scope/query the backend; `strict=True` raises instead of falling back to NumPy. |
| `to_numpy`, `to_cupy`, `to_cunumpy`, `as_device_array`, `get_array_module`, `get_array_backend` | `src/cunumpy/xp.py` | Explicit conversions (counted as transfers) and array inspection. |
| `host_call`, `evaluate_on_host`, `setup_on_host` | `src/cunumpy/_host.py` | Run host-only code with arguments of either backend. |
| `scipy` (`ScipyNamespace`) | `src/cunumpy/_scipy_backend.py` | `xp.scipy.<sub>.<name>` resolves to SciPy or `cupyx.scipy`; `FILLS` adds missing CuPy functions. |
| `Kernel` | `src/cunumpy/_dispatch.py` | Host kernel + up to three device kernels; `__call__`, `from_folder`, `resolve`, `selected`, `compile`, `check_signature`. |
| `KernelCatalog` | `src/cunumpy/_dispatch.py` | Mapping of the kernels of a package; `from_package`, `register`, `summary`, `check_signatures`, `compile_all`. |
| `PyccelKernel` | `src/cunumpy/_kernel.py` | Host kernel callable with CuPy arrays: copies inputs to host and declared `outputs` back. |
| `HostImplementations`, `CompiledHostKernel` | `src/cunumpy/_kernel.py` | Lazy loaders of cpp/c/fortran/pyccel/numba/numpy/python versions; compile-on-first-call with fallback. |
| `set_/use_/get_host_kernel_implementation`, `..._device_kernel_implementation` | `src/cunumpy/_kernel.py` | Global choice of implementation (`HOST_IMPLEMENTATIONS`, `DEVICE_IMPLEMENTATIONS`). |
| `as_kernel_array`, `kernel_output(s)`, `outputs_from_annotations` | `src/cunumpy/_kernel.py` | Bring kernel arguments to the side of a main array; find written arguments from annotations. |
| `CudaKernel`, `BoundLaunch`, `CudaKernelVariants` | `src/cunumpy/_cuda_kernel.py` | CUDA C kernel: parse signature, check/cast arguments, compile on first call; `from_file`, `bind`, `compile`, `launch_shape`. |
| `CudaKernelTemplate`, `cuda_kernel_from_file` | `src/cunumpy/_cuda_template.py` | CUDA function template: type parameters deduced from the dtypes of `T*`/`ArrayND<T>` arguments, one cached `CudaKernel` per instantiation. |
| `CudaArguments`, `CudaStruct`, `CudaStructArguments` | `src/cunumpy/_cuda_structs.py` | Argument objects (`__cuda_args__`): flattened groups or C structs by value; `CudaStruct.from_signature`. |
| `CupyJitKernel`, `NumbaCudaKernel` | `src/cunumpy/_python_kernels.py` | Device kernels written in Python, launched like `CudaKernel`. |
| `MetalKernel` | `src/cunumpy/_metal_kernel.py` | MSL kernel through MLX, NumPy float32 in/out; not part of `Kernel` dispatch. |
| `KernelPackage` | `src/cunumpy/_kernel_package.py` | One per downstream package: `cache` (PyccelCache), `c_cache`, `options`, `from_folder`, `metal_kernel`. |
| `PyccelCache` | `src/cunumpy/_pyccel_cache.py` | Builds a module with `pyccel compile`, keyed on source + deps + versions; callable as `compile_host`. |
| `CCache` | `src/cunumpy/_c_kernels.py` | Builds `<name>_c.c` (`CC`) `<name>_cpp.cpp` (`CXX`, C++17) or `<name>_f.f90` (`FC`) with a generated Python wrapper, linked with the folder's `libraries`; `compile`. Pyccel `TypeVar` kernels get one instance per element type, chosen at the call. |
| `count_transfers`, `assert_no_transfers`, `TransferBudget` | `src/cunumpy/_transfers.py` | Record transfer/sync/fallback events while active. |
| `HostStaging`, `to_host_async`, `DeviceMirror`, `DeviceCopies` | `_staging.py`, `_mirror.py`, `_device_copies.py` | Non-blocking device-to-host copies; device copy of a host buffer; cached device tables. |
| `mpi_buffer`, `exchange`, `MPIStaging`, `mpi_is_cuda_aware` | `src/cunumpy/_mpi.py` | MPI with device buffers (CUDA-aware or pinned staging). |
| `random_streams` (`RandomStreams`), `philox_*` | `_random_streams.py`, `_philox.py` | Per-rank reproducible RNG; host twin of `random.cuh`. |
| `morton_keys`, `sort_by_key`, `segment_sum`, `SegmentPlan`, `compact_by_mask` | `_morton.py`, `_algorithms.py` | Particle-code building blocks on either backend. |
| `emulate_cuda_kernel`, `emulated_launches` | `src/cunumpy/_emulation.py` | Compile a CUDA kernel as C++ and run it thread by thread on the CPU. |
| `assert_kernels_agree`, `check_parity`, `fake_cupy_session`, `run_in_fake_cupy_subprocess` | `src/cunumpy/kernel_testing.py` | Test host vs device kernels and CuPy code paths without a GPU. |

## How it fits together

1. **Backend selection.** `xp.py` creates `array_backend` at import, from `CUNUMPY_BACKEND`
   (default numpy). `set_backend("cupy")` loads `array_api_compat.cupy` if `cupy_available()`
   (CuPy importable, a device usable, version >= `MIN_CUPY_VERSION`), else silently stays on
   NumPy unless `strict=True`. Each change calls the listeners; `__init__.py`'s
   `_sync_backend_namespace` copies the public names of the new module into the `cunumpy`
   namespace (fast `xp.zeros`), and `__getattr__` covers the rest via `xp.xp`.
2. **Arrays.** `xp.zeros(...)` etc. are plain `numpy.ndarray`/`cupy.ndarray`; no wrapper type.
   Changing the backend never moves arrays: `to_numpy`/`to_cupy`/`to_cunumpy` do, and record a
   `TransferEvent` in `_transfers.py` when a counter is active.
3. **Kernels: writing.** A downstream package keeps one folder per kernel
   (`<pkg>/kernels/<name>/`) with `<name>_pyccel.py` (host, Pyccel-compatible Python; the
   suffix is `_kernels` by default in `Kernel.from_folder`, `_pyccel` in `KernelPackage`),
   optionally `<name>_cpp.cpp`, `<name>_c.c`, `<name>_f.f90`, `<name>_numba.py`, `<name>_numpy.py`, `<name>_cuda.cu` (or
   `_cuda_c.cu`), `<name>_cupy_jit.py`, `<name>_numba_cuda.py`, `<name>_test_args.py`. Its
   `__init__.py` calls `KERNEL_PACKAGE.from_folder(__name__)` (a `KernelPackage` in
   `<pkg>/kernels/__init__.py`), or `xp.kernels.Kernel.from_folder(...)` directly.
4. **Kernels: building.** `from_folder` (`_dispatch.py`) imports nothing and compiles nothing; it
   parses the `.cu` signature and sets up loaders in a `HostImplementations`. The Pyccel version
   is compiled at its first host call by `PyccelCache.compile` (`pyccel compile` in a
   subprocess, test-imported in another subprocess, published by atomic rename under
   `~/.cache/<name>/kernels`). C, C++ and Fortran versions by `CCache`. A failed build is recorded in `errors`
   and the next implementation runs (order cpp, c, fortran, pyccel, numba, numpy, then python with a
   warning). CUDA C is compiled by NVRTC through CuPy on the first launch (`CudaKernel.compile`),
   with a hash of the included headers in the options so header edits recompile.
5. **Kernels: dispatch.** `Kernel.__call__` picks host or device: `dispatch="backend"` (default
   of `Kernel`) by `get_backend()`, `dispatch="arrays"` (default of `KernelPackage`) by whether
   any argument is a CuPy array or has `__cuda_args__`. On the device it takes the first of
   `DEVICE_KERNEL_ORDER` (`cuda_c`, `cupy_jit`, `numba_cuda`) or the one set globally; with none,
   `missing_cuda="raise"` raises and `"fallback"` runs the `PyccelKernel`, which copies arrays to
   the host and back (recorded as a fallback). Launch size comes from `n_threads`/`grid` or
   `n_threads_from` (first array's leading axes, or last axis for `(ncomp, N)` markers).
6. **Downstream use.** Library code only does `import cunumpy as xp` and calls `xp.<name>` at
   the point of use; it never calls `set_backend` (the application does, once). Packages ship
   kernel folders as above and test them with `cunumpy.kernel_testing`.

## Where to look for ...

- Change how a backend is chosen or when CuPy counts as available → `src/cunumpy/xp.py` (`cupy_available`, `ArrayBackend._load_backend`, `MIN_CUPY_VERSION`).
- Why `xp.<numpy name>` resolves the way it does → `src/cunumpy/__init__.py` (`_sync_backend_namespace`, `__getattr__`).
- Add a new public helper → the private `_*.py` module, then re-export in the public facade (`kernels.py`, `memory.py`, ...) and its `__all__`; update `__init__.pyi` and `LLM_GUIDE.md` if top-level.
- Kernel folder file names and suffixes → `src/cunumpy/_dispatch.py` (`Kernel.from_folder`, `KernelCatalog.from_package`).
- Host implementation order and selection → `src/cunumpy/_kernel.py` (`HOST_IMPLEMENTATIONS`, `HostImplementations`, `set_host_kernel_implementation`).
- Device implementation order → `src/cunumpy/_kernel.py` (`DEVICE_KERNEL_ORDER`, `set_device_kernel_implementation`) and `Kernel._device_kernel` in `_dispatch.py`.
- Which arguments are copied back after a host fallback → `PyccelKernel` in `src/cunumpy/_kernel.py` (`outputs`), `outputs_from_annotations`.
- Pyccel build cache, keys, OpenMP and compiler flags → `src/cunumpy/_pyccel_cache.py` (`PyccelCache.build_key`, `compile`, `dependencies`).
- C, C++ and Fortran host kernels and their generated wrapper → `src/cunumpy/_c_kernels.py` (`c_signature`, `wrapper_source`, `instances_source` for generic C++ kernels, `CCache`).
- CUDA argument checks → `src/cunumpy/_cuda_checks.py`; struct packing → `_cuda_structs.py` (`CudaStruct`); signatures → `_cuda_signature.py` (`parse_cuda_signature`); launch config → `_cuda_launch.py` (`_LaunchConfig`); compile and launch → `_cuda_kernel.py` (`CudaKernel`).
- Device-side helpers (indexing, atomics, reductions, RNG, Morton) → `src/cunumpy/cuda/include/cunumpy/*.cuh`; host twins in `_philox.py`, `_morton.py`.
- Python-written CUDA kernels → `src/cunumpy/_python_kernels.py`.
- MPI with device buffers → `src/cunumpy/_mpi.py` (`mpi_buffer`, `exchange`, `synchronize_for_mpi`); serial stand-in comes from maybempi via `mpi.py`.
- Transfer counting and budgets → `src/cunumpy/_transfers.py`; profiler regions tag → `_profile_tags.py`.
- SciPy subpackages forwarded, or a missing cupyx function → `src/cunumpy/_scipy_backend.py` (`SUBMODULES`, `FILLS`), `_linalg.py`.
- Host SciPy solvers with device callbacks → `src/cunumpy/_scipy_host.py`; batched Newton → `_optimize.py`.
- Framework conversions (copy/dtype rules) → `src/cunumpy/interop/_common.py`, then the per-framework module.
- The fake CuPy used in CI → `src/cunumpy/_fake_cupy.py` (install), `_fake_cupy_impl.py` (the `cupy` module body), `_fake_cupyx.py` (`NAMES`).
- Running CUDA kernels on the CPU in tests → `src/cunumpy/_emulation.py`, `kernel_testing.emulated_launches`.
- Thread pools / oversubscription under MPI → `src/cunumpy/threads.py` (`configure_threads`, `limit_blas_threads`).

## Tests, examples and docs

- `tests/unit/`: one `test_<feature>.py` per module or feature (backend, kernels, dispatch,
  emulation, fake CuPy, MPI, interop, staging, transfers, ...). Kernel fixtures:
  `pyccel_kernels.py`, `gpu_kernels_cupy_jit.py`, `gpu_kernels_numba_cuda.py`.
  `tests/conftest.py` fails the run when `CUNUMPY_REQUIRE_CUDA=1` and no real GPU works.
- Doctests: `pytest --doctest-modules src/cunumpy` (root `conftest.py` injects `xp`, `np`).
- `tests/portable/` runs natively and in Pyodide (`.github/workflows/pyodide.yml`).
- CI: `.github/workflows/testing.yml` (Python 3.10-3.14, plus a job with Pyccel and the fake CuPy),
  `macos.yml` (Metal), `static_analysis.yml`, `docs.yml`, `publish.yml`;
  GPU tests on GitLab (`.gitlab-ci.yml`) via `gpu_ci_trigger.yml`.
- Docs: `docs/src/content/docs/` in Markdown: `guides/` (backends, data movement, MPI, interop,
  profiling, solvers, threads, ...), `kernels/` (overview, dispatch, pyccel-kernel, cuda-kernel,
  c-kernel, python-kernels, metal-kernel, arguments, testing, debugging), `examples/`,
  `reference/` (API reference generated from docstrings with griffe). Build with the `Makefile`
  (`make docs-dev`, `make docs-build`; `make profiling` pulls the profiling section).
  `docs/src/snippets/particle_recipes.py` is tested by `tests/unit/test_particle_recipes.py`.
- `src/cunumpy/LLM_GUIDE.md` is the densest usage reference (rules, decision table, cheat sheet).

## Conventions and gotchas

- Always `import cunumpy as xp` and call `xp.zeros` at the point of use; `from cunumpy import zeros`
  freezes the backend active at import. Read `xp.cupy_backend` each time.
- `set_backend("cupy")` falls back to NumPy without error; check `get_backend()` or pass
  `strict=True`. Backend state is process-global and not thread-safe.
- Environment variables read at import: `CUNUMPY_BACKEND`, `CUNUMPY_FAKE_CUPY` (installs the fake
  CuPy before anything else), `CUNUMPY_HOST_KERNEL_IMPLEMENTATION`,
  `CUNUMPY_DEVICE_KERNEL_IMPLEMENTATION`, `CUNUMPY_CHECK_LAYOUT`, `CUNUMPY_CUDA_DEBUG`. Others: `CUNUMPY_EMULATION_CACHE`,
  `CUNUMPY_REQUIRE_CUDA` (tests). `CUNUMPY_BOUNDS_CHECK` is a C macro (set by debug mode, checked
  in `array_view.cuh`), not an environment variable.
  Per downstream package: `<PREFIX>_KERNEL_CACHE`, `<PREFIX>_OPENMP`, `<PREFIX>_FLAGS`,
  `<PREFIX>_C_FLAGS` (prefix = package name upper-cased, `-`/`.` to `_`); `CC`, `CXX`.
- Do not set `CUNUMPY_HOST_KERNEL_IMPLEMENTATION=python` to work around compile problems; it
  runs uncompiled loops.
- cunumpy itself never imports Pyccel at import time; Pyccel is needed only when a host kernel
  is first called (`uv add cunumpy[test-compiled]` for the tests that compile).
- `CudaKernel` never copies: pointer arguments must be C-contiguous CuPy arrays of the exact
  dtype. `Kernel` calls are positional plus launch keywords (`n_threads`, `grid`, `block`,
  `shared_mem`, `stream`); host and CUDA versions keep the same name and argument order.
- Undeclared `outputs` on a `PyccelKernel` fallback leave stale device data silently;
  `outputs=None` copies everything back.
- The fake CuPy refuses to install when a real CuPy is importable; its arrays are not
  `numpy.ndarray`, so compiled kernels reject them like real CuPy arrays. Raw CUDA kernels
  only run on it inside `kernel_testing.emulated_launches()`.
- Profiler regions use the opt-in scope-profiler tag `"cunumpy"`; they record nothing unless the
  application enables it.
- Public API lives in modules without `_`; private modules must not be imported downstream.
  numpydoc validation applies to the public API only (`pyproject.toml`).
- Pyccel names the wrapper `bind_c_<module>`; past `FORTRAN_NAME_LIMIT` (63) characters the
  Fortran backend fails, so `from_folder` warns about long kernel names.
