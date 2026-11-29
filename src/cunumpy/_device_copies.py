"""Device copies of host arrays that rarely change, made once per host array."""

from __future__ import annotations

from typing import Any

import numpy as np


def _to_device(host: Any) -> Any:
    """Return CuPy copies of a NumPy array or of the NumPy arrays in nested tuples."""
    from cunumpy.xp import to_cupy

    if isinstance(host, tuple):
        return tuple(_to_device(item) for item in host)
    if isinstance(host, np.ndarray):
        return to_cupy(host)
    return host  # a number, a slice, an object of the owner


class DeviceCopies:
    """Device copies of host arrays, each made once and kept while its host array lives.

    For data built on the host and read by kernels on the device: lookup tables, index
    maps, the geometry of a mesh. ``copies.get(key, host)`` returns the copy of
    ``host`` kept under ``key``, and copies again only when ``host`` is not the
    object the copy was made from, i.e. when the owner rebuilt it. ``host`` is a NumPy
    array or a tuple of them, nested as deep as needed; other items of a tuple
    (numbers, slices, objects) are kept as they are. The copies are counted by
    :func:`~cunumpy.profiling.count_transfers`.

    Unlike :class:`DeviceMirror` nothing is copied back: the host arrays are the
    source and must not be changed in place once copied (rebuild them instead).

    Examples
    --------
    >>> copies = xp.memory.DeviceCopies()
    >>> table = np.arange(4)
    >>> on_gpu = copies.get("table", table)  # doctest: +SKIP
    >>> copies.get("table", table) is on_gpu  # the same copy  # doctest: +SKIP
    True
    """

    def __init__(self) -> None:
        self._copies: dict[Any, tuple[Any, Any]] = {}

    def get(self, key: Any, host: Any) -> Any:
        """Return the device copy of ``host`` kept under ``key``, made if there is none for it.

        Parameters
        ----------
        key : hashable
            Name of the copy.
        host : numpy.ndarray or tuple
            The host arrays, a tuple of them nested as deep as needed.

        Returns
        -------
        cupy.ndarray or tuple
            The CuPy copies, in the structure of ``host``.

        Raises
        ------
        ImportError
            Without CuPy (as :func:`cunumpy.to_cupy`).
        """
        entry = self._copies.get(key)
        if entry is None or entry[0] is not host:
            entry = (host, _to_device(host))
            self._copies[key] = entry
        return entry[1]

    def clear(self) -> None:
        """Drop every copy."""
        self._copies.clear()

    def __len__(self) -> int:
        """Return the number of copies kept.

        Returns
        -------
        int
            The number of keys.
        """
        return len(self._copies)
