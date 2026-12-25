"""The radix_argsort kernel: a C++ host version with a NumPy fallback.

``kernel(keys, order)`` writes the stable argsort of 1D ``int64`` keys to ``order``;
the C++ version (``radix_argsort_cpp.cpp``) is compiled on first use, and the
NumPy version (``radix_argsort_numpy.py``) runs when no C++ compiler is available.
"""

from cunumpy._kernels_src import KERNEL_PACKAGE

kernel = KERNEL_PACKAGE.from_folder(__name__, host_suffix="_numpy", compile_host=None)
