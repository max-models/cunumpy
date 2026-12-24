---
title: "Multi-GPU programs with MPI"
description: "The common layout for GPU simulations is one MPI rank per GPU."
---

The common layout for GPU simulations is one MPI rank per GPU. Getting it right
takes four steps, each of which fails silently or with a segfault if skipped.
CuNumpy provides one helper per step.

## The start-up sequence

```python
import cunumpy as xp

xp.set_backend("cupy")
xp.cuda.bind_local_device()  # 1. pick this rank's GPU, before MPI_Init

from mpi4py import MPI  # 2. MPI_Init happens here

xp.mpi.require_cuda_aware_mpi()  # 3. fail clearly if MPI cannot take GPU buffers

comm = MPI.COMM_WORLD
send = xp.full(1000, comm.rank, dtype=xp.float64)
recv = xp.empty_like(send)

xp.mpi.synchronize_for_mpi(send, recv)  # 4. before every MPI call on device buffers
comm.Sendrecv(
    send,
    dest=(comm.rank + 1) % comm.size,
    recvbuf=recv,
    source=(comm.rank - 1) % comm.size,
)
```

The same file runs on the NumPy backend: `bind_local_device()` returns `None`,
`require_cuda_aware_mpi()` does nothing, and `synchronize_for_mpi()` ignores
host buffers.

### 1. Bind the device before `MPI_Init`

Without device selection every rank on a node uses GPU 0. A CUDA-aware MPI also
binds to whatever device is current when `MPI_Init` runs, so the device must be
chosen *before* `from mpi4py import MPI`. At that point MPI cannot be asked for
the rank yet, but launchers export the node-local rank in environment
variables, which `xp.mpi.local_rank()` reads (Open MPI, MVAPICH2, Intel MPI/MPICH,
PMI, Cray PALS, Slurm and `LOCAL_RANK`).

`xp.cuda.bind_local_device()` selects device `local_rank() % device_count()`,
creates its CUDA context, and returns the device id. If the launcher already
restricts each rank to one GPU (`CUDA_VISIBLE_DEVICES` per rank, or Slurm's
`--gpus-per-task=1`), every process sees one device and selects it.

`set_device_for_rank(rank)` is an older alternative that needs the global MPI
rank and assumes ranks are numbered contiguously per node. Prefer
`bind_local_device()`.

### 2. Initialize MPI

Importing `mpi4py.MPI` initializes MPI by default. Do it after step 1.

To run the same program serially without starting MPI, get the module from
`xp.mpi.get_mpi()` instead of importing it: it returns `mpi4py.MPI` when the
process was started by `mpirun`/`mpiexec`/`srun`, and otherwise a serial
stand-in whose `COMM_WORLD` has size 1. `get_mpi()`, `launched_under_mpi()`,
`local_rank()` and the serial stand-in come from
[maybempi](https://max-models.github.io/maybempi/), which documents them, and
are re-exported in `xp.mpi`:

```python
MPI = xp.mpi.get_mpi()
comm = MPI.COMM_WORLD
```

### 3. Check that MPI is CUDA-aware

Only an MPI library built with CUDA support can send and receive CuPy arrays
directly. A plain build reads the device pointer as a host address: the result
is a segfault, or garbage values without any error.

`mpi_library_cuda_aware()` asks the library without sending any device buffer:
Open MPI through `MPIX_Query_cuda_support` and MPICH/Cray through
`MPICH_GPU_SUPPORT_ENABLED` (`1` for yes). `detect_mpi_cuda_aware()` records
that answer, with an unknown library treated as not CUDA-aware so that
`mpi_buffer()` stages through the host. `mpi_buffer()` calls it on the first
device buffer when nothing was recorded yet. An explicit
`set_mpi_cuda_aware(True/False)` overrides it, as does an application's own
environment variable, e.g. `PICNIC_CUDA_AWARE_MPI`.

`require_cuda_aware_mpi()` is the stronger check: it performs a tiny
`Sendrecv` of a device array on every rank, verifies the received values, and
raises a `RuntimeError` with hints on getting a CUDA-aware build if it fails.
The check is collective: call it once, on all ranks, at start-up. The boolean
variant `mpi_is_cuda_aware(comm)` lets a program choose a fallback instead,
such as staging buffers through the host:

```python
if xp.cupy_backend and not xp.mpi.mpi_is_cuda_aware(comm):
    stage_through_host = True
```

A segfault *inside* the probe means the same as `False`: the MPI library is
not CUDA-aware.

### 4. Synchronize before every MPI call

CuPy kernels run asynchronously, and MPI knows nothing about CUDA streams. A
buffer that a kernel is still writing would be sent as it is at that moment.
`synchronize_for_mpi(*buffers)` waits for each device represented by the CuPy
arrays, and costs nothing for host arrays. Pass `stream=` or `event=` to wait
only for a known producer dependency:

```python
def exchange_halo(field, comm, left, right):
    # field has shape (nx + 2, ny): one ghost row on each side
    send_l, send_r = field[1], field[-2]
    recv_l, recv_r = xp.empty_like(send_l), xp.empty_like(send_r)
    xp.mpi.synchronize_for_mpi(send_l, send_r)
    comm.Sendrecv(send_l, dest=left, recvbuf=recv_r, source=right)
    comm.Sendrecv(send_r, dest=right, recvbuf=recv_l, source=left)
    field[0], field[-1] = recv_l, recv_r
```

Note that MPI buffers must be contiguous: rows of a C-ordered array are,
columns are not (copy them with `xp.ascontiguousarray()` first, or use
`mpi_buffer()` below, which packs non-contiguous device views on the device,
never through the host). No synchronization is needed after MPI returns;
kernels launched afterwards see the received data.

### 5. One call site for both MPI builds: `mpi_buffer`

Code that must also run with an MPI library that is not CUDA-aware (or on
the NumPy backend) stages device buffers through the host. `mpi_buffer()`
does the right thing for each case, so the MPI call is written once:

```python
xp.mpi.detect_mpi_cuda_aware()  # or mpi_is_cuda_aware(comm) for a full probe

with (
    xp.mpi.mpi_buffer(send_r) as sendbuf,
    xp.mpi.mpi_buffer(recv_l, send=False, recv=True) as recvbuf,
):
    comm.Sendrecv(sendbuf, dest=right, recvbuf=recvbuf, source=left)
```

A host array is yielded as it is. A device array is yielded as it is (after
`synchronize_for_mpi`) when MPI is CUDA-aware; a non-contiguous device view is
copied to a contiguous device buffer (not the host) and written back on
receives. Otherwise the device array is replaced by a pinned host copy:
filled from the device before the block when `send=True`, copied back into the
device array after the block when `recv=True`. A receive-only device buffer
also waits for preceding device work before MPI writes into the host copy. The
copies are counted by `count_transfers()`, so a GPU run with a plain MPI build
is visible in the transfer report. To reuse pinned staging buffers instead of
allocating them per call, pass an `xp.mpi.MPIStaging` (see
[Execution helpers](/cunumpy/guides/execution-helpers/)). Without a recorded
answer, `mpi_buffer()` calls `detect_mpi_cuda_aware()` itself, staging through
the host when the library is unknown.

### Exchange several buffers: `exchange`

For a group of point-to-point transfers, `exchange()` manages the buffer
contexts and waits for all requests internally:

```python
xp.mpi.exchange(
    comm,
    sends=[(send_r, right, 0), (send_l, left, 1)],
    receives=[(recv_l, left, 0), (recv_r, right, 1)],
)
# recv_l and recv_r are ready, including any copies back to the GPU.
```

Each entry is `(array, peer_rank, tag)`. The helper prepares every buffer,
posts all receives followed by all sends, and waits before closing any
context. `cuda_aware=` has the same meaning as for `mpi_buffer()`. Each
device receive slice gets its own staging buffer when staging is needed.
Receive buffers must not overlap each other or send buffers; non-contiguous
device buffers are packed on the device for MPI. Empty lists do nothing, while zero-length
arrays still send or receive messages and need matching peer operations.

Preparation errors propagate before any local requests are posted. An error
while posting or waiting aborts the communicator with `comm.Abort(1)`, because
outstanding MPI requests may still access the buffers. On success the helper
returns `None`; use `mpi_buffer()` directly when you need request statuses or
control over asynchronous progress.

## Reproducible random numbers

Each rank needs its own random stream, and a run is reproducible only if every
draw comes from a seeded generator. Seed `xp.rng.random_streams` once, after MPI is
initialized, and draw from it everywhere:

```python
xp.rng.random_streams.seed(config.seed, rank=comm.Get_rank())

positions = xp.rng.random_streams.random((n, 3))
velocities = xp.rng.random_streams.normal(0.0, v_th, (n, 3))
rng = xp.rng.random_streams.generator()  # for other distributions
```

Rank `r` draws the stream `(seed, r)`; the same seed and number of ranks give
the same results, and different ranks never share numbers. Avoid unseeded
generators (`np.random.default_rng()` without a seed) anywhere in the time loop:
one of them makes every run different.

To save a run and go on later with the same numbers, keep the state of the streams,
and that of every generator a component made for itself:

```python
state = xp.rng.random_streams.state()  # a dict to pickle
own = xp.rng.generator_state(rng)
...
xp.rng.random_streams.set_state(state)
xp.rng.set_generator_state(rng, own)
```

## Launching

```bash
# Open MPI, 4 GPUs on one node
mpirun -n 4 python simulate.py --gpu

# Slurm, 2 nodes with 4 GPUs each
srun --nodes=2 --ntasks-per-node=4 --gpus-per-task=1 python simulate.py --gpu
```

Print the binding once at start-up to catch mapping errors early:

```python
device = xp.cuda.bind_local_device()
from mpi4py import MPI

print(f"rank {MPI.COMM_WORLD.rank}: local rank {xp.mpi.local_rank()}, device {device}")
```

## Common failures

| Symptom | Cause |
| --- | --- |
| all ranks on a node run on GPU 0 | no device binding, or binding after `MPI_Init` |
| segfault in the first `Send`/`Recv` of a CuPy array | MPI is not CUDA-aware; `require_cuda_aware_mpi()` turns this into a clear error |
| device buffers staged through the host on a CUDA-aware MPI | the library query was unknown or overridden; check `detect_mpi_cuda_aware()` and `get_mpi_cuda_aware()` |
| received data is occasionally stale or zero | missing `synchronize_for_mpi()` before the call |
| `BufferError` or wrong values with array slices | non-contiguous buffer passed to MPI |
