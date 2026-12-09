from pathlib import Path
import sys
import unittest

import numpy as np
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_launch_args as launch
from baselines.cpu.reference import gemm_reference


@triton.jit
def write_between_load_and_dot(a, alias, b, output, M, N, K, steps,
                               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    rows = tl.arange(0, BM)
    cols = tl.arange(0, BN)
    inner = tl.arange(0, BK)
    mask_a = (rows[:, None] < M) & (inner[None, :] < K)
    accumulator = tl.full((BM, BN), 0, tl.float32)
    for iteration in range(steps):
        original = tl.load(a+rows[:, None]*K+inner[None, :], mask_a, other=0)
        tl.store(alias+rows[:, None]*K+inner[None, :],
                 tl.full((BM, BK), 3, tl.float16), mask_a)
        bv = tl.load(b+inner[:, None]*N+cols[None, :],
                     (inner[:, None] < K) & (cols[None, :] < N), other=0)
        accumulator = tl.dot(original, bv, accumulator, input_precision='ieee')
    tl.store(output+rows[:, None]*N+cols[None, :], accumulator,
             (rows[:, None] < M) & (cols[None, :] < N))


class DirectA(launch.LaunchArgs):
    phase = 'R7_CHECK'
    options = dict(launch.LaunchArgs.options, direct_dot_a=True)

    def test_direct_masked_loop(self):
        record = self.run_gemm(19, 11, 31, 64)
        self.assertEqual(record['metadata']['direct_a_sites'], 1)

    def test_direct_aligned_tail_loop(self):
        record = self.run_gemm(19, 11, 32, 64)
        self.assertEqual(record['metadata']['direct_a_sites'], 1)
        self.assertEqual(record['metadata']['direct_a_full_sites'], 1)

    def test_intervening_write_fallback(self):
        rng = np.random.default_rng(47)
        a = rng.uniform(-0.5, 0.5, (16, 16)).astype(np.float16)
        b = rng.uniform(-0.5, 0.5, (16, 8)).astype(np.float16)
        output = np.full((16, 8), np.nan, np.float32)
        expected = gemm_reference(a.copy(), b)
        record = self.compile_and_run(write_between_load_and_dot,
            dict(a='*fp16', alias='*fp16', b='*fp16', output='*fp32', M='i32',
                 N='i32', K='i32', steps='i32', BM='constexpr', BN='constexpr', BK='constexpr'),
            dict(BM=16, BN=8, BK=16), (1,), [a, a, b, output, 16, 8, 16, 1],
            expected, output, seed=47, expected_probes=dict(tcu_retired_uops=128, dxa_transfers=0))
        self.assertEqual(record['metadata']['direct_a_sites'], 0)
        np.testing.assert_array_equal(a, np.full_like(a, 3))


class DirectAPipeline(launch.LaunchArgsPipeline):
    phase = 'R7_CHECK'
    options = dict(launch.LaunchArgsPipeline.options, direct_dot_a=True)


if __name__ == '__main__':
    unittest.main()
