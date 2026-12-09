from pathlib import Path
import os
import sys
import unittest
import numpy as np

project = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project/'tests/compiler'))
import test_end_to_end as baseline
from kernels.attention import attention_transposed
from baselines.cpu.reference import make_inputs, attention_reference


class Layout(unittest.TestCase):
    phase = os.environ.get('TRITON_OPT_PHASE', 'R4')
    stages = int(os.environ.get('OPT_STAGES', '1'))
    implementation = 'triton_t3' if stages == 2 else 'triton_t2'
    options = dict(enable_wgmma=True, enable_dxa=True, reuse_local_buffers=True,
                   enable_fast_math=True, direct_b_views=True, relax_readonly_sync=True,
                   num_stages=stages, wgmma_nrc=int(os.environ.get('OPT_NRC', '8')))
    compile_and_run = baseline.EndToEnd.compile_and_run

    def run_attention(self, dimension, pattern='random', seed=0):
        sequence, heads, width = 17, 2, int(os.environ.get('OPT_BN', '8'))
        output_width = 64 if self.stages == 2 and dimension == 128 else dimension
        output_width = int(os.environ.get('OPT_BO', output_width))
        values = make_inputs('attention', dict(B=1, H=heads, S=sequence, D=dimension), seed, pattern)
        q, k, v = [values[name] for name in ['q', 'k', 'v']]
        output = np.full(q.shape, np.nan, np.float32)
        output_tiles = dimension//output_width
        query_tiles = (sequence+15)//16
        key_tiles = sum((min((i+1)*16, sequence)+width-1)//width for i in range(query_tiles))
        probes = dict(tcu_retired_uops=64*(width//8)*(dimension//8+output_width//8)*heads*output_tiles*key_tiles,
                      dxa_transfers=heads*output_tiles*(query_tiles+2*key_tiles))
        record = self.compile_and_run(attention_transposed,
            dict(q='*fp16', k='*fp16', v='*fp16', output='*fp32', S='constexpr', D='constexpr',
                 HEADS='constexpr', BM='constexpr', BN='constexpr', BO='constexpr'),
            dict(S=sequence, D=dimension, HEADS=heads, BM=16, BN=width, BO=output_width),
            (query_tiles, heads, output_tiles), [q, k, v, output], attention_reference(q, k, v),
            output, seed=seed, expected_probes=probes)
        if self.options['wgmma_nrc'] == 16:
            self.assertIn(2, {word['flags'] & 6 for word in record['wgmma_encoding']})

    def test_d64(self): self.run_attention(64)
    def test_d128(self): self.run_attention(128)
    def test_causal_average(self): self.run_attention(128, 'structured')
    def test_zeros(self): self.run_attention(64, 'zeros')
    def test_second_seed(self): self.run_attention(128, seed=1)


if __name__ == '__main__':
    unittest.main()
