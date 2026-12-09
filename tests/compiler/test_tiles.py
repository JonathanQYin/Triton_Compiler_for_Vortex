from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_end_to_end as baseline
from kernels.gemm import gemm
from baselines.cpu.reference import make_inputs, gemm_reference


class Tiles(unittest.TestCase):
    phase = 'P6'
    implementation = 'triton_t2_tile'
    options = dict(enable_wgmma=True, enable_dxa=True)
    compile_and_run = baseline.EndToEnd.compile_and_run

    def run_tile(self, depth):
        inputs = make_inputs('gemm', dict(M=64, N=64, K=64), 0, 'random')
        a, b = inputs['a'], inputs['b']
        c = np.full((64, 64), np.nan, dtype=np.float32)
        self.compile_and_run(gemm,
            dict(a='*fp16', b='*fp16', c='*fp32', M='i32', N='i32', K='i32',
                 BM='constexpr', BN='constexpr', BK='constexpr'), dict(BM=16, BN=8, BK=depth),
            (4, 8), [a, b, c, 64, 64, 64], gemm_reference(a, b), c, seed=0, expected_tcu=1024)

    def test_bk8(self): self.run_tile(8)
    def test_bk16(self): self.run_tile(16)
    def test_bk32(self): self.run_tile(32)
    def test_bk64(self): self.run_tile(64)

    def test_bk64_reuse(self):
        self.options = dict(enable_wgmma=True, enable_dxa=True, reuse_local_buffers=True)
        self.implementation = 'triton_t2_tile_reuse'
        self.run_tile(64)


if __name__ == '__main__':
    unittest.main()
