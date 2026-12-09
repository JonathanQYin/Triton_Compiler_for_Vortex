from pathlib import Path
import os
import sys
import unittest
import numpy as np
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_end_to_end as baseline
from baselines.cpu.reference import gemm_reference


@triton.jit
def bounded_gemm(a, b, c, M, N, K, steps, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    rows = tl.program_id(0)*BM+tl.arange(0, BM)
    cols = tl.program_id(1)*BN+tl.arange(0, BN)
    inner = tl.arange(0, BK)
    accumulator = tl.full((BM, BN), 0, tl.float32)
    for block in range(tl.minimum(tl.cdiv(K, BK), steps)):
        kk = block*BK+inner
        av = tl.load(a+rows[:, None]*K+kk[None, :],
                     (rows[:, None] < M) & (kk[None, :] < K), other=0)
        bv = tl.load(b+kk[:, None]*N+cols[None, :],
                     (kk[:, None] < K) & (cols[None, :] < N), other=0)
        accumulator = tl.dot(av, bv, accumulator, input_precision='ieee')
    tl.store(c+rows[:, None]*N+cols[None, :], accumulator,
             (rows[:, None] < M) & (cols[None, :] < N))


class Pipeline(unittest.TestCase):
    phase = os.environ.get('TRITON_OPT_PHASE', 'R3')
    implementation = 'triton_t3'
    options = dict(enable_wgmma=True, enable_dxa=True, reuse_local_buffers=True, num_stages=2,
                   direct_b_views=os.environ.get('TRITON_OPT_RELAX') == '1',
                   relax_readonly_sync=os.environ.get('TRITON_OPT_RELAX') == '1')
    compile_and_run = baseline.EndToEnd.compile_and_run

    def run_shape(self, m, n, k, steps=100):
        rng = np.random.default_rng(23)
        a = rng.uniform(-0.5, 0.5, (m, k)).astype(np.float16)
        b = rng.uniform(-0.5, 0.5, (k, n)).astype(np.float16)
        output = np.full((m, n), np.nan, np.float32)
        iterations = min((k+63)//64, steps)
        end = min(k, max(0, steps)*64)
        expected = gemm_reference(a[:, :end], b[:end])
        tiles = ((m+15)//16)*((n+7)//8)*max(0, iterations)
        probes = dict(tcu_retired_uops=tiles*8*4*16, dxa_transfers=tiles*2)
        record = self.compile_and_run(bounded_gemm,
            dict(a='*fp16', b='*fp16', c='*fp32', M='i32', N='i32', K='i32', steps='i32',
                 BM='constexpr', BN='constexpr', BK='constexpr'), dict(BM=16, BN=8, BK=64),
            ((m+15)//16, (n+7)//8), [a, b, output, m, n, k, steps],
            expected, output, seed=23, expected_probes=probes)
        self.assertEqual(len(record['metadata']['pipelined_loops']), 1)
        return record

    def test_one_iteration(self): self.run_shape(16, 8, 64)
    def test_even_iterations(self): self.run_shape(32, 16, 256)
    def test_odd_iterations(self): self.run_shape(32, 16, 192)
    def test_masked_tail(self): self.run_shape(37, 53, 129)
    def test_empty_loop(self): self.run_shape(16, 8, 128, 0)
    def test_negative_bound(self): self.run_shape(16, 8, 128, -1)
    def test_bounded_loop(self): self.run_shape(16, 8, 192, 2)


if __name__ == '__main__':
    unittest.main()
