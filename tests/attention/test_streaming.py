from pathlib import Path
import sys
import unittest
import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT/'tests/compiler'))
import test_end_to_end as baseline
from kernels.attention import attention
from baselines.cpu.reference import make_inputs, attention_reference


class Streaming(unittest.TestCase):
    phase = 'P5'
    implementation = 'triton_t2'
    options = dict(enable_wgmma=True, enable_dxa=True)
    full_output_tile = False
    compile_and_run = baseline.EndToEnd.compile_and_run

    def run_attention(self, sequence, dimension, heads, pattern='random'):
        shape = dict(B=1, H=heads, S=sequence, D=dimension)
        inputs = make_inputs('attention', shape, 0, pattern)
        q, k, v = (inputs[name] for name in ['q', 'k', 'v'])
        output = np.full(q.shape, np.nan, dtype=np.float32)
        signature = dict(q='*fp16', k='*fp16', v='*fp16', output='*fp32',
                         S='constexpr', D='constexpr', HEADS='constexpr',
                         BM='constexpr', BN='constexpr', BO='constexpr')
        output_width = dimension if self.full_output_tile else 32
        constants = dict(S=sequence, D=dimension, HEADS=heads, BM=16, BN=8, BO=output_width)
        query_tiles, output_tiles = (sequence+15)//16, (dimension+output_width-1)//output_width
        key_tiles = sum((min((i+1)*16, sequence)+7)//8 for i in range(query_tiles))
        tensor = 64*(dimension//8+output_width//8)*heads*output_tiles*key_tiles
        dma = heads*output_tiles*(query_tiles+key_tiles)
        probes = dict(tcu_retired_uops=tensor if self.options['enable_wgmma'] else 0,
                      dxa_transfers=dma if self.options.get('enable_dxa') else 0)
        self.compile_and_run(attention, signature, constants,
            (query_tiles, heads, output_tiles), [q, k, v, output],
            attention_reference(q, k, v), output, seed=0, expected_probes=probes)

    def test_01_simt_causal_tail(self):
        self.options = dict(enable_wgmma=False, enable_dxa=False)
        self.implementation = 'triton_t0'
        self.run_attention(9, 16, 1)

    def test_02_tensor_causal_tail(self):
        self.run_attention(9, 16, 1)

    def test_03_multihead_d64(self):
        self.run_attention(17, 64, 2)

    def test_04_multihead_d128(self):
        self.run_attention(17, 128, 2)

    def test_05_structured(self):
        self.run_attention(17, 64, 2, 'structured')

    def test_06_full_output_d128(self):
        self.options = dict(enable_wgmma=True, enable_dxa=True, reuse_local_buffers=True)
        self.full_output_tile = True
        self.run_attention(17, 128, 2)

    def test_07_full_output_d64(self):
        self.options = dict(enable_wgmma=True, enable_dxa=True, reuse_local_buffers=True)
        self.full_output_tile = True
        self.run_attention(17, 64, 2)

    def test_08_full_output_simt(self):
        self.options = dict(enable_wgmma=False, reuse_local_buffers=True)
        self.full_output_tile = True
        self.implementation = 'triton_t0'
        self.run_attention(9, 16, 1)

    def test_09_fast_math_d64(self):
        self.options = dict(enable_wgmma=True, enable_dxa=True, reuse_local_buffers=True, enable_fast_math=True)
        self.full_output_tile = True
        self.run_attention(17, 64, 2)

    def test_10_fast_math_d128(self):
        self.options = dict(enable_wgmma=True, enable_dxa=True, reuse_local_buffers=True, enable_fast_math=True)
        self.full_output_tile = True
        self.run_attention(17, 128, 2)

    def test_11_zero_scores_and_values(self):
        self.options = dict(enable_wgmma=True, enable_dxa=True, reuse_local_buffers=True, enable_fast_math=True)
        self.full_output_tile = True
        self.run_attention(17, 128, 2, 'zeros')

    def test_12_uniform_causal_average(self):
        self.options = dict(enable_wgmma=True, enable_dxa=True, reuse_local_buffers=True, enable_fast_math=True)
        self.full_output_tile = True
        self.run_attention(17, 128, 2, 'constant')


if __name__ == '__main__':
    unittest.main()
