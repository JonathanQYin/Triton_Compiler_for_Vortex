"""A global store must be complete before another thread's later read or write.

The cooperative lowering gives element i of every tensor to thread i mod 16.
A later operation with a different element-to-thread mapping can therefore read
(or overwrite) an address that another warp has not yet written unless the
store is followed by a barrier.
"""
from pathlib import Path
import sys
import unittest

import numpy as np
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_end_to_end as baseline


@triton.jit
def store_then_wider_load(x, y, z):
    narrow = tl.arange(0, 8)
    value = tl.load(x+narrow)
    # Threads 0-7 spend three divisions per element here; threads 8-15 own no
    # element of this store and reach the next load immediately.
    tl.store(y+narrow, value/3.0/5.0/7.0)
    wide = tl.arange(0, 16)
    observed = tl.load(y+wide % 8)
    tl.store(z+wide, observed)


@triton.jit
def store_then_overlapping_store(x, y):
    narrow = tl.arange(0, 8)
    wide = tl.arange(0, 16)
    value = tl.load(x+narrow)
    filler = tl.load(x+wide)
    tl.store(y+narrow, value/3.0/5.0/7.0)
    # Each address is written once per store. y[0:8] belongs to threads 0-7 in the
    # first store and to threads 15-8 in the second, which must win.
    tl.store(y+(15-wide), filler+100.0)


@triton.jit
def store_in_loop_then_load(x, y, z, STEPS: tl.constexpr):
    narrow = tl.arange(0, 8)
    wide = tl.arange(0, 16)
    total = tl.full((16,), 0, tl.float32)
    for step in range(STEPS):
        value = tl.load(x+narrow)
        tl.store(y+narrow, (value+step)/3.0/5.0/7.0)
        total += tl.load(y+wide % 8)
    tl.store(z+wide, total)


class StoreSync(baseline.EndToEnd):
    phase = 'L2_CHECK'
    implementation = 'triton_t1'
    options = dict(enable_wgmma=True, reuse_local_buffers=True, promote_launch_args=True)

    def test_load_observes_other_threads_store(self):
        x = (np.arange(8, dtype=np.float32)+1)*105
        y = np.full(8, -7, np.float32)
        z = np.full(16, -9, np.float32)
        stored = x/np.float32(3)/np.float32(5)/np.float32(7)
        self.compile_and_run(store_then_wider_load, dict(x='*fp32', y='*fp32', z='*fp32'), {},
                             (1,), [x, y, z], np.tile(stored, 2), z,
                             expected_probes=dict(tcu_retired_uops=0, dxa_transfers=0))
        np.testing.assert_array_equal(y, stored)

    def test_second_store_wins(self):
        x = (np.arange(16, dtype=np.float32)+1)*105
        y = np.full(16, -7, np.float32)
        expected = x[::-1]+100
        self.compile_and_run(store_then_overlapping_store, dict(x='*fp32', y='*fp32'), {},
                             (1,), [x, y], expected, y,
                             expected_probes=dict(tcu_retired_uops=0, dxa_transfers=0))

    def test_store_inside_loop(self):
        x = (np.arange(8, dtype=np.float32)+1)*105
        y = np.full(8, -7, np.float32)
        z = np.full(16, -9, np.float32)
        steps = 3
        total = np.zeros(8, np.float32)
        for step in range(steps):
            total += (x+np.float32(step))/np.float32(3)/np.float32(5)/np.float32(7)
        self.compile_and_run(store_in_loop_then_load,
                             dict(x='*fp32', y='*fp32', z='*fp32', STEPS='constexpr'), dict(STEPS=steps),
                             (1,), [x, y, z], np.tile(total, 2), z,
                             expected_probes=dict(tcu_retired_uops=0, dxa_transfers=0))


class StoreSyncSimt(StoreSync):
    implementation = 'triton_t0'
    options = {}


class StoreSyncDxa(StoreSync):
    implementation = 'triton_t2'
    options = dict(StoreSync.options, enable_dxa=True)


if __name__ == '__main__':
    unittest.main()
