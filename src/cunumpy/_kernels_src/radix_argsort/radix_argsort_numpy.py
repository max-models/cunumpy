"""The NumPy fallback of the ``radix_argsort`` kernel (see radix_argsort_cpp.cpp)."""

import numpy as np


def radix_argsort(keys: "int[:]", order: "int[:]") -> None:
    """Write the stable argsort of ``keys`` to ``order``, by 16-bit LSD digits.

    Parameters
    ----------
    keys : array of int
        The sort keys.
    order : array of int
        Output permutation, same shape as ``keys``.
    """
    n = keys.shape[0]
    if n == 0:
        return
    low = keys.min()
    span = int(keys.max()) - int(low)
    shifted = keys.view(np.uint64) - np.uint64(np.int64(low).view(np.uint64))
    previous = None
    shift = 0
    while True:
        digits = shifted if previous is None else shifted[previous]
        digits = (digits >> np.uint64(shift)).astype(np.uint16)
        step = np.argsort(digits, kind="stable")
        previous = step if previous is None else previous[step]
        shift += 16
        if span >> shift == 0:
            break
    order[:] = previous
