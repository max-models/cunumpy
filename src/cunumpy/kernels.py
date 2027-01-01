"""Kernels that run on either backend: dispatch, host implementations, fusion.

A :class:`Kernel` pairs a host implementation (Pyccel, numba, NumPy or plain
Python, wrapped in a :class:`PyccelKernel`) with optional CUDA versions, in
CUDA C (:class:`CudaKernel`, or :class:`CudaKernelTemplate` for a function
template instantiated per argument dtype) or in Python (:class:`CupyJitKernel` with
``cupyx.jit``, :class:`NumbaCudaKernel` with numba-cuda), and runs the one
matching the arrays it is given; a :class:`KernelCatalog` loads every kernel of
a package::

    push = xp.kernels.Kernel.from_folder("my_code.kernels.push")
    push(positions, velocities, dt)

Which host implementation runs is set with :func:`set_host_kernel_implementation`
or :func:`use_host_kernel_implementation` (one of ``HOST_IMPLEMENTATIONS``);
which device implementation runs (``DEVICE_IMPLEMENTATIONS``: ``"cuda"`` for any,
``"cuda_c"``, ``"cupy_jit"``, ``"numba_cuda"``) with
:func:`set_device_kernel_implementation` or :func:`use_device_kernel_implementation`.
:func:`as_kernel_array` and :func:`kernel_output` (several outputs at once:
:func:`kernel_outputs`) bring the arguments of a kernel to the side of its
main array. For calls in a tight loop, :meth:`Kernel.resolve` returns the
function a call runs, and :meth:`CudaKernel.bind` a :class:`BoundLaunch` that
checks its arguments once. :func:`fuse` turns an elementwise
function into one CuPy kernel. See :doc:`/kernels/overview`.

A :class:`PyccelCache` compiles Pyccel kernel modules on first use and keeps
the builds on disk, keyed on their source, for later processes: pass it as
``compile_host`` (see :doc:`/kernels/dispatch`). A :class:`KernelPackage` holds
the cache and the launch options shared by the kernel folders of one package;
:func:`source_roots` finds the headers of other packages for ``include_dirs``.

A :class:`MetalKernel` runs a Metal Shading Language kernel on the GPU of an
Apple silicon Mac through MLX (``pip install 'cunumpy[metal]'``), on NumPy
float32 arrays.

Argument objects for CUDA kernels (:class:`~cunumpy.arguments.CudaStruct`, ...)
are in :mod:`cunumpy.arguments`, the device runtime (streams, devices, debug
mode) in :mod:`cunumpy.cuda`, and the pytest helpers for kernel pairs in
:mod:`cunumpy.kernel_testing`.
"""

from cunumpy._c_kernels import CCache
from cunumpy._compile import (
    ENTRY_POINT_GROUP,
    add_compile_arguments,
    compile_packages,
    registered_kernel_packages,
    run_compile,
)
from cunumpy._cuda_kernel import BoundLaunch, CudaKernel, CudaKernelVariants
from cunumpy._cuda_template import CudaKernelTemplate
from cunumpy._dispatch import Kernel, KernelCatalog
from cunumpy._fusion import fuse
from cunumpy._kernel import (
    COMPILED_HOST_IMPLEMENTATIONS,
    DEVICE_IMPLEMENTATIONS,
    DEVICE_KERNEL_ORDER,
    HOST_IMPLEMENTATIONS,
    CompiledHostKernel,
    HostImplementations,
    PyccelKernel,
    StridedArrayError,
    as_kernel_array,
    get_device_kernel_implementation,
    get_host_kernel_implementation,
    kernel_output,
    kernel_outputs,
    outputs_from_annotations,
    set_device_kernel_implementation,
    set_host_kernel_implementation,
    set_layout_check,
    use_device_kernel_implementation,
    use_host_kernel_implementation,
    use_layout_check,
)
from cunumpy._kernel_package import KernelPackage, source_roots
from cunumpy._metal_kernel import MetalKernel, metal_available, metal_in_use, use_metal
from cunumpy._pyccel_cache import PyccelCache
from cunumpy._pyccel_options import PyccelOptions
from cunumpy._python_kernels import CupyJitKernel, NumbaCudaKernel

__all__ = [
    "COMPILED_HOST_IMPLEMENTATIONS",
    "DEVICE_IMPLEMENTATIONS",
    "DEVICE_KERNEL_ORDER",
    "ENTRY_POINT_GROUP",
    "HOST_IMPLEMENTATIONS",
    "BoundLaunch",
    "CCache",
    "CompiledHostKernel",
    "CudaKernel",
    "CudaKernelTemplate",
    "CudaKernelVariants",
    "CupyJitKernel",
    "HostImplementations",
    "Kernel",
    "KernelCatalog",
    "KernelPackage",
    "MetalKernel",
    "NumbaCudaKernel",
    "PyccelCache",
    "PyccelKernel",
    "PyccelOptions",
    "StridedArrayError",
    "add_compile_arguments",
    "as_kernel_array",
    "compile_packages",
    "fuse",
    "get_device_kernel_implementation",
    "get_host_kernel_implementation",
    "kernel_output",
    "kernel_outputs",
    "metal_available",
    "metal_in_use",
    "outputs_from_annotations",
    "registered_kernel_packages",
    "run_compile",
    "set_device_kernel_implementation",
    "set_host_kernel_implementation",
    "set_layout_check",
    "source_roots",
    "use_device_kernel_implementation",
    "use_host_kernel_implementation",
    "use_layout_check",
    "use_metal",
]
