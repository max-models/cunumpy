---
title: "Threads: BLAS and OpenMP"
description: "Keep BLAS threads from slowing the OpenMP kernels, and fit the threads of the ranks to the cores."
---

A process that uses cunumpy usually runs two kinds of thread pools: the OpenMP
pool of the compiled kernels (Pyccel's `#$ omp parallel for`), and the BLAS that
NumPy and SciPy load (OpenBLAS in the wheels, MKL or BLIS elsewhere), each with
one thread per core. Under MPI every rank starts its own. That goes wrong in two
ways:

- **Spinning BLAS threads.** After a BLAS call (`numpy.dot`, `vdot`, a SciPy
  solve) OpenBLAS keeps its threads spinning for a while, and an OpenMP kernel
  that runs next competes with them for the cores. In picnic a kernel of about
  10 µs took about 5 ms after a `vdot`, on one rank with four threads; limiting
  BLAS to one thread made a 3D particle step 1.7 times faster (402 to 236 ms).
- **Oversubscription.** Four ranks on an eight-core node, each with eight BLAS
  or OpenMP threads, run 32 threads on 8 cores. In struphy the SuperLU solves of
  its projectors became hundreds of times slower that way.

## One BLAS thread at import

`import cunumpy` puts every BLAS on one thread, so the OpenMP kernels own the
cores in every program that uses them: applications, tests, benchmarks and
scripts alike. Before it loads NumPy it sets `OPENBLAS_NUM_THREADS`,
`MKL_NUM_THREADS` and `BLIS_NUM_THREADS` to 1, so a BLAS loaded afterwards
starts with one thread (NumPy's, and SciPy's own copy). A BLAS loaded before
(NumPy imported first) is limited with threadpoolctl.

- A library whose variable you set keeps your count: `OPENBLAS_NUM_THREADS=8`
  (or `GOTO_NUM_THREADS`, `MKL_NUM_THREADS`, `BLIS_NUM_THREADS`) before Python
  starts. An MKL setting does not exempt OpenBLAS.
- While running, `blas_threads(n)` gives a block `n` threads (below). It loads
  SciPy's linear algebra first, so that SciPy's BLAS copy follows too.
- The variables cunumpy set are named in `CUNUMPY_SET_BLAS_THREADS`, so that a
  later check does not take them for yours; a value other than 1 is yours.
- Child processes inherit the variables, and with them one BLAS thread.

This is what libraries that mix OpenMP code with NumPy usually do (scikit-learn
limits BLAS inside its parallel sections); NumPy and SciPy alone start one BLAS
thread per core. Code whose time goes into large dense linear algebra with no
kernels between asks for threads (see the last section).

## One call at the start: `configure_threads`

```python
from maybempi import MPI
import cunumpy as xp

report = xp.threads.configure_threads(MPI.COMM_WORLD)
print(report.summary())
# 8 cores, 1 rank(s) per node, 8 OpenMP and 1 BLAS thread(s) per rank
```

It limits every loaded BLAS to one thread again (one the import did not see)
and warns with
`OversubscriptionWarning` when the ranks of a node run more OpenMP threads than
the node has cores (ranks bound to their own cores are judged by those). It is
collective: every rank must call it. Call it after NumPy and SciPy are imported,
since a BLAS loaded later starts with all cores.

- A BLAS whose own variable is set keeps its count: `OPENBLAS_NUM_THREADS` (or
  `GOTO_NUM_THREADS`), `MKL_NUM_THREADS`, `BLIS_NUM_THREADS`
  (`xp.threads.BLAS_THREAD_ENV_VARS`). An MKL setting does not exempt OpenBLAS.
- The OpenMP pool is not changed. Set it with `OMP_NUM_THREADS`: under MPI, the
  cores per rank, with the ranks bound to them
  (`mpirun --map-by slot:PE=<threads> --bind-to core`, or
  `srun --cpus-per-task=<threads>`); while running, with `set_openmp_threads`
  (below).
- A BLAS built with OpenMP shares the OpenMP pool; it is left alone, with a
  warning, so that the kernels keep their threads.
- Without threadpoolctl, or without a BLAS it can control (Apple's Accelerate),
  nothing changes and a warning says so.

`blas=None` only reports and warns; `warn=False` stays silent.

## Only around a block: `blas_threads`

```python
with xp.threads.blas_threads(1):
    for _ in range(steps):
        step()  # OpenMP kernels and BLAS calls, without spinning BLAS threads
```

`limit_blas_threads(n)` sets the BLAS pools and returns their former counts, and
`restore_blas_threads(previous)` gives them back.

## Little work: one OpenMP thread

Every `#$ omp parallel` region of a compiled kernel starts on all the threads of
the pool and waits for the slowest. For a loop over a few thousand markers that
costs more than the loop itself, and on a CPU with performance and efficiency
cores the slow cores set the pace. Measured on a Core Ultra 7 255HX (8 + 12
cores), a 1D particle step (picnic, a slab with injection, one rank), in ms per
step:

| markers | 1 thread | 4 threads | 20 threads |
| ---: | ---: | ---: | ---: |
| 330 | 0.26 | 0.34 | 1.18 |
| 4 000 | 0.34 | 0.45 | 1.28 |
| 29 000 | 0.53 | 0.66 | 2.15 |
| 159 000 | 1.42 | 1.28 | 1.93 |

The kernels read the thread count at each region (`omp_get_max_threads()`), so
it can be changed while running, for every package at once and without
rebuilding:

```python
import cunumpy as xp

previous = xp.threads.set_openmp_threads(1)  # None if no kernel is loaded yet
...  # small steps
xp.threads.set_openmp_threads(previous)  # the pool again
xp.threads.openmp_threads()  # what the next region gets
```

- It overrides `OMP_NUM_THREADS` for the rest of the process. An application
  that decides by itself (picnic's `Simulation` does, from the markers per rank)
  should leave a set `OMP_NUM_THREADS` alone: that is the user's choice.
- It sets the pool of the calling thread (OpenMP's `nthreads-var`): call it from
  the thread that runs the kernels.
- Each MPI rank sets its own pool; nothing is collective, and ranks with
  different work may run different counts.
- It sets the runtimes loaded at the call (a scan through threadpoolctl, about
  0.2 ms); before the first kernel has loaded one it returns `None` and changes
  nothing. A process often has two: LLVM's `libomp` from one package and GCC's
  `libgomp` from the Pyccel kernels, each loaded with the first kernel that
  needs it. A runtime loaded after the call starts on all cores, so call it
  again after the first step and now and then: in the slab above, setting one
  thread after the first step missed `libgomp`, loaded at the second, and the
  step took twice as long as with `OMP_NUM_THREADS=1`.

`sort_by_key` decides by itself: its compiled radix sort uses the threads from
200,000 int64 keys on, when the digit counts of all threads together are small
next to the keys, and one thread otherwise.

## Forked processes

The threads of `libgomp` do not survive a `fork`: once a compiled kernel has run
on several threads, a parallel region in a forked child would wait forever. So cunumpy
sets one OpenMP thread in every process forked from Python (`os.fork`,
`multiprocessing` with `"fork"`), for the kernels of all packages. Do not raise it
there with `set_openmp_threads`. Children that need threads of their own are started
with `multiprocessing.get_context("spawn")`.

## Idle threads: `GOMP_SPINCOUNT`

GCC's `libgomp`, which runs the compiled kernels, lets its threads spin for
about 300 000 iterations after a parallel region (well under a millisecond),
then puts them to sleep. A simulation step runs a few kernels with Python in
between (0.3 to 1 ms), so each kernel used to start by waking threads on cores
that had dropped into deep idle states and lower clocks. `import cunumpy`
therefore sets `GOMP_SPINCOUNT=10000000` (tens of milliseconds of spinning,
then sleep) unless `OMP_WAIT_POLICY` or `GOMP_SPINCOUNT` is already set; it
must come before the first kernel loads `libgomp`, which reads it once.

| picnic `slab_3d`, float32, Core Ultra 7 255HX | default spin | `GOMP_SPINCOUNT=10000000` |
|---|---:|---:|
| step on 8 threads | 5.8 ms | 3.6 ms |
| step on 20 threads | 7.9 ms | 3.5 ms |
| push on 8 threads | 1.37 ms | 0.84 ms |
| `E = -grad(phi)`, 34k nodes, 8 threads | 0.28 ms | 0.02 ms |

To give the cores back between steps (a shared node, a laptop on battery), set
`OMP_WAIT_POLICY=passive` before starting Python.

### Other thread pools lose

The spinning threads hold every core of the pool for tens of milliseconds after
each kernel. Work that starts its own threads in that window gets no free core:
threaded FFTs (`scipy.fft` with `workers`), threaded BLAS (see above), a
threaded sparse solver. On 4 cores, a picnic Poisson solve at 513² nodes (FFT
with an electrode, then the compiled field kernel), in ms per solve:

| `GOMP_SPINCOUNT` | 1 FFT thread | 4 FFT threads |
|---|---:|---:|
| 300 000 (libgomp's default) | 16.3 | 14.2 |
| 1 000 000 | 16.7 | 17.3 |
| 3 000 000 | 16.4 | 17.5 |
| 10 000 000 (cunumpy's) | 19.0 | 18.0 |
| `OMP_WAIT_POLICY=passive` | 19.3 | 16.3 |

A smaller spin count is no middle way: from 10^6 iterations (a few
milliseconds) the threads spin through the FFT that runs right after the kernel,
and only libgomp's default lets four threads gain. The kernels need about that
much to bridge the Python between them (above), so cunumpy keeps 10^7. The
gain of spinning comes from the idle states of real cores: on the 4 cores of
this virtual machine three kernels on 33³ nodes with 0.5 ms of Python between
took 1.72 ms per step with the default spin and 1.79 ms with 10^7.

So, between kernels:

- Run Krylov loops and other BLAS calls on one BLAS thread (the default
  since `import cunumpy`).
- Run FFTs on one thread (the default of `scipy.fft`), unless they take most of
  the step: then set `OMP_WAIT_POLICY=passive` and give them the cores.
- `GOMP_SPINCOUNT` and `OMP_WAIT_POLICY` are read once, when the first kernel
  loads `libgomp`: set them before starting Python, not around a call.

## What a process has: `thread_report`

`xp.threads.thread_report(comm)` returns a `ThreadReport`: the cores of the
process (its affinity mask), the ranks per node, the OpenMP and BLAS threads,
every pool (`thread_pools()`), the thread environment variables, and the flags
`oversubscribed` and `blas_competes`. `report.as_dict()` is plain data, for the
metadata of a benchmark. From the shell, also under `mpirun`:

```bash
python -m cunumpy.threads            # one line per rank, then the pools
python -m cunumpy.threads --limit    # after limiting BLAS
python -m cunumpy.threads --json
```

## When to keep BLAS threads

A program whose time goes into large dense linear algebra (matrix products,
dense factorizations) on one rank, with no OpenMP kernels between, gains from
threaded BLAS: give it its threads with `OPENBLAS_NUM_THREADS`, or run that part
in `blas_threads(n)` with the cores. Measure both: in picnic's profiling
benchmark, one BLAS thread made no case slower.
