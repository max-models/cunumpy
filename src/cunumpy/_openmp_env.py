"""How long OpenMP worker threads wait for work: set before any OpenMP runtime loads.

GCC's libgomp, which runs the compiled kernels, lets its threads spin for about 300 000
iterations after a parallel region (well under a millisecond) and then puts them to
sleep. A simulation step runs a few parallel kernels with Python in between (0.3 to 1 ms),
so every kernel started by waking threads on cores that had dropped into deep idle states
and lower clocks. On a 20-thread laptop (Core Ultra 7 255HX) this made a 3D PIC step
(picnic's slab_3d, float32) take 5.8 ms on 8 threads and 7.9 ms on 20; with the threads
spinning for 10^7 iterations, 3.65 and 3.5 ms (the push and the deposit 1.6-3x faster,
E = -grad(phi) on 34k nodes 14x). The threads still sleep after tens of milliseconds
without work.

libgomp reads ``GOMP_SPINCOUNT`` once, when it loads (with the first kernel), so this
module sets it on import of cunumpy, unless ``OMP_WAIT_POLICY`` or ``GOMP_SPINCOUNT`` is
already set. LLVM's libomp spins for 200 ms by default (``KMP_BLOCKTIME``) and is left
alone.
"""

import os

#: The spin iterations of an idle libgomp thread before it sleeps (tens of milliseconds).
SPINCOUNT = "10000000"


def set_default_spin() -> bool:
    """Set ``GOMP_SPINCOUNT`` unless the wait of the threads is already configured.

    Returns
    -------
    bool
        Whether it was set.
    """
    if "OMP_WAIT_POLICY" in os.environ or "GOMP_SPINCOUNT" in os.environ:
        return False
    os.environ["GOMP_SPINCOUNT"] = SPINCOUNT
    return True


set_default_spin()
