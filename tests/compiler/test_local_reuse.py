from pathlib import Path
import sys
import unittest
import numpy as np
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_end_to_end as baseline
from baselines.cpu.reference import gemm_reference


@triton.jit
def observed_carry(a, b, output, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    rows = tl.program_id(0)*BM+tl.arange(0, BM)
    cols = tl.program_id(1)*BN+tl.arange(0, BN)
    inner = tl.arange(0, BK)
    accumulator = tl.full((BM, BN), 0, tl.float32)
    for step in range(tl.cdiv(K, BK)):
        kk = step*BK+inner
        av = tl.load(a+rows[:, None]*K+kk[None, :],
                     (rows[:, None] < M) & (kk[None, :] < K), other=0)
        bv = tl.load(b+kk[:, None]*N+cols[None, :],
                     (kk[:, None] < K) & (cols[None, :] < N), other=0)
        previous = accumulator
        accumulator = tl.dot(av, bv, accumulator, input_precision='ieee')
        # This observer must see the old carry even though the dot has finished.
        tl.store(output+(step+1)*M*N+rows[:, None]*N+cols[None, :], previous,
                 (rows[:, None] < M) & (cols[None, :] < N))
    tl.store(output+rows[:, None]*N+cols[None, :], accumulator,
             (rows[:, None] < M) & (cols[None, :] < N))


class Reuse(unittest.TestCase):
    phase = 'P6'
    implementation = 'triton_t2_reuse'
    options = dict(enable_wgmma=True, enable_dxa=True, reuse_local_buffers=True)
    compile_and_run = baseline.EndToEnd.compile_and_run

    def test_carried_value_observed_after_dot(self):
        rng = np.random.default_rng(19)
        a = rng.uniform(-0.5, 0.5, (19, 31)).astype(np.float16)
        b = rng.uniform(-0.5, 0.5, (31, 11)).astype(np.float16)
        result = np.full((3, 19, 11), np.nan, dtype=np.float32)
        expected = np.stack([gemm_reference(a, b), np.zeros((19, 11)),
                             gemm_reference(a[:, :16], b[:16])])
        self.compile_and_run(observed_carry,
            dict(a='*fp16', b='*fp16', output='*fp32', M='i32', N='i32', K='i32',
                 BM='constexpr', BN='constexpr', BK='constexpr'), dict(BM=16, BN=8, BK=16),
            (2, 2), [a, b, result, 19, 11, 31], expected, result, seed=19, expected_tcu=64)


if __name__ == '__main__':
    unittest.main()
