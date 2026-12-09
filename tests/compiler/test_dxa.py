from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_wgmma as p3
from kernels.copy import copy_even_columns


class Dxa(p3.Wgmma):
    phase = 'P4'
    implementation = 'triton_t2'
    options = {'enable_wgmma': True, 'enable_dxa': True}
    required_dxa_descriptors = 2

    def test_08_loop_simt(self):
        self.required_dxa_descriptors = None
        super().test_08_loop_simt()

    def test_11_matched_t1(self):
        self.options = {'enable_wgmma': True, 'enable_dxa': False}
        self.implementation = 'triton_t1'
        self.required_dxa_descriptors = None
        self.run_gemm(64, 64, 64, 1024)

    def test_12_nonrectangular_fallback(self):
        x = np.arange(19*13, dtype=np.float16).reshape(19, 13)
        y = np.full_like(x, np.nan)
        expected = x.copy()
        expected[:, 1::2] = 0
        record = self.compile_and_run(copy_even_columns,
            dict(x='*fp16', y='*fp16', M='i32', N='i32', BM='constexpr', BN='constexpr'),
            dict(BM=16, BN=8), (2, 2), [x, y, 19, 13], expected, y)
        self.assertEqual(record['metadata']['dxa_descriptors'], [])
        self.assertTrue(any(not choice['eligible'] for choice in record['metadata']['dxa_decisions']))


if __name__ == '__main__':
    unittest.main()
