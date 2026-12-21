---
title: "Interop"
description: "Move arrays and nested containers explicitly between NumPy or CuPy and JAX, PyTorch or MLX, with copy, dtype and device rules and no hidden gradients."
---

The adapters in `cunumpy.interop` (`jax`, `torch`, `mlx`, and host-only
`julia`) convert arrays explicitly between NumPy or CuPy and another library.
They share memory where they can, never change a dtype that was not asked for,
report every copy to the transfer profiler, and give no gradients through
cunumpy code. They do not switch the active backend of `cunumpy as xp`.

Each adapter is optional and imported lazily. Install its extra only where you
need it, e.g. `uv add "cunumpy[jax]"` in a project or `uv pip install
"cunumpy[jax]"` into an existing environment; the extras are `jax`, `torch`,
`mlx` (Apple Silicon) and `julia`. Importing cunumpy without them works; using
an adapter without its framework raises an `ImportError` naming the extra.

## Explicit conversions

Every adapter has `to_framework` and `from_framework`, plus short aliases
`to_jax` / `from_jax`, `to_torch` / `from_torch`, `to_mlx` / `from_mlx`.
The `to_*` direction takes a NumPy or CuPy array; the `from_*` direction takes a
framework array and builds a NumPy array by default, or a CuPy array with
`backend="cupy"`.

```python
import numpy as np
from cunumpy.interop import jax as cj

cj.enable_x64()  # keep float64, see below

a = np.arange(4.0)
jax_array = cj.to_jax(a)             # NumPy -> JAX
back = cj.from_jax(jax_array)        # JAX -> NumPy
device_array = cj.from_jax(jax_array, backend="cupy")  # JAX -> CuPy
```

An array that is already of the target framework passes through (`to_jax` of a
JAX array returns the same object, unless `copy=True`). Lists and other things
the framework accepts through `asarray`/`as_tensor` are converted too.

Shared keyword arguments:

- `dtype`: cast the result explicitly. Without it the source dtype is kept, or
  a `TypeError` is raised when the target cannot keep it (see
  [Dtypes and float64](#dtypes-and-float64)).
- `device`: put the result on a device (JAX and PyTorch); for MLX it names the
  device the array is meant for (see [Devices](#devices)).
- `copy`: control whether a conversion may copy (see
  [Copy semantics](#copy-semantics-and-transfers)).
- `backend` (`from_framework` only): `"numpy"` (default) or `"cupy"`.

A conversion error names the memory involved, e.g. a CuPy array on a CUDA
device that JAX cannot see raises `ValueError` saying so; move it to the host
first with `xp.to_numpy(array)`.

## Copy semantics and transfers

Memory is shared when the frameworks and the two sides of the transfer allow
it: NumPy and CuPy host arrays to PyTorch through DLPack, a JAX array and a
NumPy array on the same host memory, an MLX array and a NumPy array on Apple's
unified memory, or a framework array and a CuPy array in the same device
memory. Otherwise the conversion copies. `copy` makes that choice explicit:

| `copy` | When memory can be shared | When it cannot |
| --- | --- | --- |
| `None` (default) | shared, no copy recorded | copies, recorded as a transfer |
| `False` | shared, no copy recorded | raises `ValueError` |
| `True` | copies anyway | copies, recorded as a transfer |

The transfers that happen through cunumpy are visible in the profiler: a
conversion that shares memory records nothing, one between host and device is
a `to_host` or `to_device` event, and one that stays in the same memory is a
`device_copy` event. Check a hot path with `count_transfers` or require no
copies with `assert_no_transfers` (see [Profiling](/cunumpy/guides/profiling/)):

```python
import numpy as np
from cunumpy.interop import torch as ct
from cunumpy.profiling import assert_no_transfers, count_transfers

a = np.arange(4.0)
with assert_no_transfers():
    tensor = ct.to_torch(a, copy=False)
    back = ct.from_torch(tensor, copy=False)

with count_transfers() as counter:
    _ = ct.to_torch(a, copy=True)
    _ = ct.to_torch([1.0, 2.0])
print(counter.count("device_copy"), counter.total)  # 2 2
```

XLA shares only aligned host buffers, so a small NumPy array may be copied on a
JAX round trip even when it is contiguous; do not rely on `copy=False` for an
arbitrary NumPy buffer, and use `count_transfers` when it matters. MLX always
copies into its own memory, so `to_mlx(..., copy=False)` always raises;
`from_mlx` to NumPy shares on Apple unified memory.

## Dtypes and float64

A conversion never changes a dtype without being asked. Where a framework
cannot keep the source dtype it raises `TypeError` with advice instead of
silently narrowing; pass `dtype=` for the cast you want. `supports_float64` in
each adapter reports whether the target keeps float64 on a device:

```python
import numpy as np
from cunumpy.interop import jax as cj

cj.enable_x64()               # jax_enable_x64, before creating JAX arrays
assert cj.supports_float64()
cj.to_jax(np.arange(3.0))     # float64
cj.to_jax(np.arange(3.0), dtype="float32")  # explicit narrow

cj.enable_x64(False)
cj.supports_float64()         # False
cj.to_jax(np.arange(3.0))     # TypeError: JAX would turn float64 into float32; ...
cj.to_jax(np.arange(3.0), dtype="float32")  # works
```

- **JAX** keeps 64-bit types only with `jax_enable_x64` on; call
  `cj.enable_x64()` once at start-up. On an Apple GPU (`jax-metal`) float64 is
  not available even with x64.
- **PyTorch** keeps float64 on the CPU and CUDA, not on an Apple GPU
  (`"mps"`): `ct.to_torch(a, device="mps")` raises for a float64 array;
  `ct.supports_float64("mps")` is `False`. Ask for `dtype=torch.float32` there.
- **MLX** has float64 on the CPU only. `cm.to_mlx(a, device=mx.cpu)` keeps it;
  with the default GPU device a float64 value raises unless you ask for
  `dtype=mx.float32`.

## Devices

The adapters move data explicitly; a conversion never silently changes device.

- **JAX**: pass `device=jax.devices()[0]` (or another JAX device) to
  `to_jax`; without it the default device is used. An array on a CUDA device
  JAX cannot take raises `ValueError` naming the memory.
- **PyTorch**: `to_torch(a, device="cpu" | "cuda:0" | "mps")` places the tensor;
  a float64 tensor for `"mps"` raises (see above). `from_torch(tensor,
  backend="numpy")` copies a device tensor to host, and `from_torch(tensor,
  backend="cupy")` keeps it on device when it is already there through DLPack;
  the copy is recorded and `copy=False` raises if one is needed.
- **MLX**: MLX arrays have no device of their own. `to_mlx(device=...)` names
  the device the array will be used on, which only decides whether float64 is
  kept (CPU) or raises (GPU); MLX offers no cross-device placement here.
- **CuPy**: use `from_*` with `backend="cupy"` for a CuPy result. A host array
  to CuPy is a host-to-device copy, so `copy=False` raises; a framework array
  already in CUDA memory shares through DLPack. MLX always copies to CuPy, and
  rejects arrays that are not in host memory.

## Ownership and lifetime

A zero-copy conversion returns a new array object that views the same buffer
as its source: writing through either changes the other, and both must stay
alive as long as the buffer is used. The frameworks manage the reference that
keeps a shared DLPack buffer alive, but an explicit `copy=True` is the clear
choice when you want an independent result that survives the source, or when
the source may be reallocated while the consumer runs. This matters with
PyTorch autograd, whose views may keep a whole computation graph's storage
alive, and before handing memory to a library that mutates it.

`from_torch` detaches the tensor from autograd before converting, so the NumPy
result has no gradient graph; it still shares storage with the detached view,
so copy it if you are going to modify it. `to_torch` passes an existing tensor
through unchanged (copying only for `copy=True`), keeping its autograd history.
Other framework arrays are inputs only: the adapters do not track ownership of
gradients for you.

## DLPack helpers

The adapters use the Python DLPack protocol internally. The shared helpers in
`cunumpy.interop.dlpack` expose it directly for objects outside the three
adapters:

```python
import jax.numpy as jnp
import numpy as np
from cunumpy.interop import dlpack

jax_array = jnp.arange(4.0)
from_jax = dlpack.from_dlpack(jax_array)  # object with __dlpack__ -> NumPy/CuPy
a = np.arange(4.0)
capsule = dlpack.to_dlpack(a)             # raw DLPack capsule for a framework
```

`dlpack.from_dlpack(source, backend="numpy", copy=None)` takes an object
implementing `__dlpack__` (a JAX, PyTorch, CuPy or other DLPack array) and
returns a NumPy or CuPy array; `copy=False` rejects a conversion that cannot
share memory. `dlpack.to_dlpack(array)` returns the capsule of
`array.__dlpack__()` and raises `TypeError` for objects without the protocol,
for a framework's capsule-taking entry point (for example
`torch.from_dlpack(capsule)`). A capsule can be consumed once.

## Nested containers

`tree_to_framework` and `tree_from_framework` convert every array in nested
dicts, lists and tuples (named tuples included) and keep the structure; numbers,
strings and `None` pass through unchanged. The keyword arguments (`device`,
`dtype`, `copy`, `backend`) apply to each array. The JAX adapter maps over any
JAX pytree.

```python
import numpy as np
from cunumpy.interop import jax as cj

cj.enable_x64()
state = {"density": np.ones(64), "fields": (np.zeros(64), np.zeros(64)), "step": 10}
params = cj.tree_to_jax(state)  # jax arrays, same structure, "step" stays 10
back = cj.tree_from_jax(params)  # NumPy arrays again
```

The aliases `tree_to_jax`, `tree_to_torch`, `tree_to_mlx` (and `tree_from_*`)
name the same functions.

## Scalar objectives

`scalar` returns an objective or a diagnostic as a 0-d framework array, which
is what a loss function or `jax.pure_callback` expects. It takes a Python number,
a NumPy or CuPy scalar, or any array with one element, and raises for more.
A Python float counts as float64, so the dtype rules hold: without
`jax_enable_x64` ask for the cast.

```python
loss = cj.scalar(np.sum(back["density"] ** 2))  # 0-d float64 jax array
loss32 = cj.scalar(0.5, dtype="float32")
```

## Gradients and tracing

The adapters are not differentiable: a call to cunumpy code from JAX, PyTorch
or MLX has no gradient of its own. This is deliberate, and it is the user's
job to write the small explicit wrapper where a gradient is wanted. JAX tracers
have no concrete values, so converting one inside `jax.jit`, `jax.grad` or
`jax.vmap` raises a clear `TypeError`; convert outside the transformation, or
call the host solver through `jax.pure_callback` or a `custom_vjp`.

Here is a tiny cunumpy solver used by the gradient examples:

```python
import cunumpy as xp

def run_solver(frequency):
    """A stand-in for a simulation; returns a Python float objective."""
    t = xp.linspace(0.0, 1.0, 256)
    return xp.sum(xp.cos(frequency * t) ** 2) * (t[1] - t[0])
```

### JAX: `pure_callback` and `custom_vjp`

A JAX objective that calls the solver through `pure_callback` returns a JAX
scalar, and `custom_vjp` supplies the derivative yourself (here a central
finite difference through the solver; an analytic derivative or an adjoint of
the solver works as well):

```python
import jax
import jax.numpy as jnp
import numpy as np
from cunumpy.interop import jax as cj

cj.enable_x64()

@jax.jit
def objective(frequency):
    return jax.pure_callback(
        lambda f: np.asarray(cj.from_jax(cj.scalar(run_solver(float(f))))),
        jax.ShapeDtypeStruct((), np.float64),
        frequency,
    )

@jax.custom_vjp
def loss(frequency):
    return objective(frequency)

def loss_fwd(frequency):
    return objective(frequency), (frequency,)

def loss_bwd(residual, grad):
    (frequency,) = residual
    f = float(frequency)
    eps = 1e-6
    derivative = (run_solver(f + eps) - run_solver(f - eps)) / (2 * eps)
    return (grad * cj.scalar(derivative),)

loss.defvjp(loss_fwd, loss_bwd)

value = objective(jnp.array(2 * np.pi))      # 0-d JAX scalar
gradient = jax.grad(loss)(jnp.array(2 * np.pi))  # 0-d JAX scalar
```

Inside `objective`, `cj.scalar` turns the NumPy scalar into a JAX scalar and
`cj.from_jax` brings it back to NumPy for the callback's return value. In the
backward pass `cj.scalar(derivative)` makes a JAX scalar that multiplies
`grad_output` under JAX's tracing rules.

### PyTorch: `autograd.Function`

Wrap the solver in a `torch.autograd.Function` that returns only a scalar
objective; `backward` computes the derivative in NumPy or cunumpy and converts
it back with `ct.scalar`:

```python
import numpy as np
import torch
from cunumpy.interop import torch as ct

class SolverObjective(torch.autograd.Function):
    @staticmethod
    def forward(ctx, frequency):
        ctx.save_for_backward(frequency)
        return ct.scalar(run_solver(float(frequency)))

    @staticmethod
    def backward(ctx, grad_output):
        (frequency,) = ctx.saved_tensors
        f = float(frequency)
        eps = 1e-6
        derivative = (run_solver(f + eps) - run_solver(f - eps)) / (2 * eps)
        return grad_output * ct.scalar(derivative)

frequency = torch.tensor(2 * np.pi, dtype=torch.float64, requires_grad=True)
value = SolverObjective.apply(frequency)   # 0-d tensor with grad_fn
value.backward()
frequency.grad                             # 0-d tensor, the solver derivative
```

Converting a tensor back with `ct.from_torch` detaches autograd in the other
direction as well: compute losses and gradients in the framework, and move the
resulting parameters or diagnostics to NumPy only at the boundary.

## Examples

### A JAX surrogate over a cunumpy simulation result

Convert the simulation's diagnostics to JAX with `tree_to_jax`, train a
scalar-loss surrogate in JAX, and convert only the scalar diagnostics back
with `tree_from_jax`:

```python
import jax
import jax.numpy as jnp
import numpy as np
from cunumpy.interop import jax as cj

cj.enable_x64()

state = {
    "density": np.array([1.0, 2.0, 3.0]),
    "energy": np.array([0.5, 1.5, 2.5]),
}
data = cj.tree_to_jax(state)
x, y = data["density"], data["energy"]

def mse(params):
    slope, offset = params
    return jnp.mean((slope * x + offset - y) ** 2)

@jax.jit
def step(params):
    gradient = jax.grad(mse)(params)
    return params - 0.1 * gradient

params = jnp.array([0.0, 0.0])
for _ in range(2000):
    params = step(params)

diagnostics = cj.tree_from_jax(
    {"loss": mse(params), "slope": params[0], "offset": params[1]}
)
print(diagnostics)  # NumPy scalars: loss near 0, slope near 1, offset near -0.5
```

### A PyTorch surrogate

The same workflow in PyTorch: arrays arrive from NumPy with `tree_to_torch`
(or from CuPy on the GPU), the loss and optimiser stay in PyTorch, and only
the fitted parameters come back with `from_torch`:

```python
import numpy as np
import torch
from cunumpy.interop import torch as ct

state = {
    "density": np.array([1.0, 2.0, 3.0]),
    "energy": np.array([0.5, 1.5, 2.5]),
}
data = ct.tree_to_torch(state)
x, y = data["density"], data["energy"]

params = torch.zeros(2, dtype=torch.float64, requires_grad=True)
optimizer = torch.optim.SGD([params], lr=0.1)
for _ in range(2000):
    loss = torch.mean((params[0] * x + params[1] - y) ** 2)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

slope, offset = ct.from_torch(params).tolist()
print(slope, offset)  # near 1.0, -0.5
```

### An MLX round trip

On Apple Silicon, `to_mlx` copies a NumPy array into MLX memory and
`from_mlx` returns a NumPy array that shares the unified memory (with
`copy=False` it raises if that is not possible). Name the CPU device for
float64 work:

```python
import mlx.core as mx
import numpy as np
from cunumpy.interop import mlx as cm

a = np.arange(4.0, dtype=np.float32)
value = cm.to_mlx(a, device=mx.cpu)     # MLX always copies into its memory
assert cm.to_mlx(value) is value        # already an MLX array
back = cm.from_mlx(value, copy=False)   # shares memory on Apple unified memory

energy = cm.to_mlx(np.array(1.5), device=mx.cpu)   # float64 kept on the CPU
# cm.to_mlx(np.array(1.5), device=mx.gpu)  # TypeError: MLX would turn float64 ...
# cm.to_mlx(a, copy=False)                 # ValueError: MLX copies into its own memory
```
