"""Moving data between host and device without stalling, on either backend.

:class:`HostStaging` copies device arrays to the host in the background (for
output), :class:`DeviceMirror` pairs a host buffer owned by another
library with a device copy, and :class:`DeviceCopies` keeps device copies of host
arrays that rarely change (lookup tables, mesh geometry)::

    staging = xp.memory.HostStaging(rho.shape, rho.dtype)
    copy = staging.copy(rho)          # returns at once
    ...
    h5file["rho"] = copy.result()     # a NumPy array

On the NumPy backend both work on host arrays only, so the code is the same on
both backends. Page-locked host memory (:func:`cunumpy.cuda.pin_memory`) is in
:mod:`cunumpy.cuda`. See :doc:`/guides/data-movement`.
"""

from cunumpy._device_copies import DeviceCopies
from cunumpy._mirror import DeviceMirror
from cunumpy._staging import HostCopy, HostStaging, StagedCopy

__all__ = ["DeviceCopies", "DeviceMirror", "HostCopy", "HostStaging", "StagedCopy"]
