"""Tests for `cunumpy.memory.DeviceCopies` and `get_array_module` with several arrays.

The copies need a device backend: they run on the fake CuPy in a child process.
"""

from pathlib import Path

import numpy as np

import cunumpy as xp
from cunumpy.kernel_testing import run_in_fake_cupy_subprocess

SRC = str(Path(__file__).resolve().parents[2] / "src")


def test_get_array_module_of_host_values_is_numpy():
    assert xp.get_array_module(np.zeros(3)).__name__ == "array_api_compat.numpy"
    assert xp.get_array_module(np.zeros(3), 2.0, None).__name__ == (
        "array_api_compat.numpy"
    )
    assert xp.get_array_module().__name__ == "array_api_compat.numpy"


def test_device_copies_start_empty():
    copies = xp.memory.DeviceCopies()
    assert len(copies) == 0
    copies.clear()
    assert len(copies) == 0


CHECK = """
import numpy as np
import cunumpy as xp

xp.set_backend("cupy")
device = xp.zeros(3)
assert xp.get_array_module(np.zeros(2), device).__name__ == "array_api_compat.cupy"
assert xp.get_array_module(None, device, 1.0).__name__ == "array_api_compat.cupy"

copies = xp.memory.DeviceCopies()
table = np.arange(4)
nested = (table, (np.ones(2), 3, slice(1, 2)), "name")
with xp.profiling.count_transfers() as first:
    one = copies.get("table", table)
    tree = copies.get("nested", nested)
assert xp.is_gpu(one) and np.array_equal(xp.to_numpy(one), table)
assert xp.is_gpu(tree[0]) and xp.is_gpu(tree[1][0])
assert tree[1][1] == 3 and tree[1][2] == slice(1, 2) and tree[2] == "name"
assert first.to_device == 3, first.report()

# the same host objects: the kept copies, nothing copied
with xp.profiling.count_transfers() as again:
    assert copies.get("table", table) is one
    assert copies.get("nested", nested) is tree
assert again.to_device == 0, again.report()

# a rebuilt host array (equal values, another object): copied again
rebuilt = table.copy()
assert copies.get("table", rebuilt) is not one
assert len(copies) == 2
copies.clear()
assert len(copies) == 0
"""


def test_device_copies_are_made_once_per_host_array():
    run_in_fake_cupy_subprocess(CHECK, env={"PYTHONPATH": SRC}, timeout=300)
