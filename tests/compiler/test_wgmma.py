from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_end_to_end as p2
from kernels.gemm import gemm
from baselines.cpu.reference import gemm_reference


class Wgmma(p2.EndToEnd):
    phase = 'P3'
    implementation = 'triton_t1'
    options = {'enable_wgmma': True}

    def run_gemm(self, m, n, k, expected_tcu):
        rng = np.random.default_rng(23)
        a = rng.uniform(-0.5, 0.5, (m, k)).astype(np.float16)
        b = rng.uniform(-0.5, 0.5, (k, n)).astype(np.float16)
        c = np.full((m, n), np.nan, dtype=np.float32)
        signature = dict(a='*fp16', b='*fp16', c='*fp32', M='i32', N='i32', K='i32',
                         BM='constexpr', BN='constexpr', BK='constexpr')
        return self.compile_and_run(gemm, signature, dict(BM=16, BN=8, BK=16),
            ((m+15)//16, (n+7)//8), [a, b, c, m, n, k], gemm_reference(a, b), c,
            seed=23, expected_tcu=expected_tcu)

    def test_08_loop_simt(self):
        self.options = {'enable_wgmma': False}
        self.implementation = 'triton_t0'
        self.run_gemm(19, 11, 31, 0)

    def test_09_loop_wgmma(self):
        self.run_gemm(19, 11, 31, 64)

    def test_10_full_64(self):
        self.run_gemm(64, 64, 64, 1024)


if __name__ == '__main__':
    unittest.main()
