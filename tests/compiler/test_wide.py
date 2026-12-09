from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_end_to_end as baseline
from kernels.gemm import gemm_one_k_tile
from baselines.cpu.reference import gemm_reference


class Wide(unittest.TestCase):
    phase = 'R5'
    implementation = 'triton_t1_wide'
    options = dict(enable_wgmma=True, reuse_local_buffers=True, wgmma_nrc=16)
    compile_and_run = baseline.EndToEnd.compile_and_run

    def test_masked_ordinary_loads(self):
        rng = np.random.default_rng(29)
        a = rng.uniform(-0.5, 0.5, (19, 13)).astype(np.float16)
        b = rng.uniform(-0.5, 0.5, (13, 21)).astype(np.float16)
        output = np.full((19, 21), np.nan, np.float32)
        record = self.compile_and_run(gemm_one_k_tile,
            dict(a='*fp16', b='*fp16', c='*fp32', M='i32', N='i32', K='i32',
                 BM='constexpr', BN='constexpr', BK='constexpr'), dict(BM=16, BN=16, BK=16),
            (2, 2), [a, b, output, 19, 21, 13], gemm_reference(a, b), output, seed=29,
            expected_probes=dict(tcu_retired_uops=1024, dxa_transfers=0))
        self.assertEqual({word['flags'] & 6 for word in record['wgmma_encoding']}, {2})


if __name__ == '__main__':
    unittest.main()
