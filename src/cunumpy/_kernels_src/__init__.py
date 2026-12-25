"""Internal compiled kernels of cunumpy (not part of the public API)."""

from cunumpy._kernel_package import KernelPackage

#: Build cache and options of the internal kernels (``CUNUMPY_KERNEL_CACHE``).
KERNEL_PACKAGE = KernelPackage("cunumpy")
