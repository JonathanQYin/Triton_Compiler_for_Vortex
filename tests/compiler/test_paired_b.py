from pathlib import Path
import math
import sys
import unittest

import numpy as np
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_direct_a as direct
import test_outer_a as outer
from test_outer_a import OuterA, FirstLoadPipeline, FullAttention
from baselines.cpu.reference import gemm_reference, attention_reference
from kernels.attention import attention_transposed


@triton.jit
def offset_b_dot(a, b, output, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    rows, cols, inner = tl.arange(0, BM), tl.arange(0, BN), tl.arange(0, BK)
    av = tl.load(a+rows[:, None]*K+inner[None, :],
                 (rows[:, None] < M) & (inner[None, :] < K), other=0)
    bv = tl.load(b+inner[:, None]*N+cols[None, :]+1,
                 (inner[:, None] < K) & (cols[None, :]+1 < N), other=0)
    result = tl.dot(av, bv, input_precision='ieee')
    tl.store(output+rows[:, None]*BN+cols[None, :], result, rows[:, None] < M)


@triton.jit
def wide_b_dot(a, b, output, observed, M, N, K, BN: tl.constexpr, OBSERVE: tl.constexpr):
    rows, cols, inner = tl.arange(0, 16), tl.arange(0, BN), tl.arange(0, 16)
    av = tl.load(a+rows[:, None]*K+inner[None, :],
                 (rows[:, None] < M) & (inner[None, :] < K), other=0)
    bv = tl.load(b+inner[:, None]*N+cols[None, :],
                 (inner[:, None] < K) & (cols[None, :] < N), other=0)
    result = tl.dot(av, bv, input_precision='ieee')
    tl.store(output+rows[:, None]*N+cols[None, :], result,
             (rows[:, None] < M) & (cols[None, :] < N))
    if OBSERVE:
        tl.store(observed+inner[:, None]*N+cols[None, :], bv.to(tl.float32),
                 (inner[:, None] < K) & (cols[None, :] < N))


@triton.jit
def half_tile_copy(source, output, H, W, OFFSET: tl.constexpr):
    rows = tl.program_id(0)*16+tl.arange(0, 16)
    cols = tl.arange(0, 32)
    value = tl.load(source+rows[:, None]*W+cols[None, :]+OFFSET,
                    (rows[:, None] < H) & (cols[None, :]+OFFSET < W), other=0)
    tl.store(output+rows[:, None]*32+cols[None, :], value, rows[:, None] < H)


class PairedCopy(unittest.TestCase):
    phase = 'R10_CHECK'
    implementation = 'triton_t0'
    options = dict(promote_launch_args=True, paired_fp16_loads=True)
    compile_and_run = outer.OuterA.compile_and_run

    def run_copy(self, data, offset=0):
        height, width = data.shape
        output = np.zeros((height, 32), np.float16)
        expected = np.zeros_like(output)
        copied = min(32, width-offset)
        expected[:, :copied] = data[:, offset:offset+copied]
        def validator(actual, reference):
            mismatches = int(np.count_nonzero(actual.view(np.uint16) != reference.view(np.uint16)))
            return dict(passed=mismatches == 0, compared_elements=actual.size, bit_mismatches=mismatches)
        record = self.compile_and_run(half_tile_copy,
            dict(source='*fp16', output='*fp16', H='i32', W='i32', OFFSET='constexpr'), dict(OFFSET=offset),
            (math.ceil(height/16),), [data, output, height, width], expected, output,
            expected_probes=dict(tcu_retired_uops=0, dxa_transfers=0), validator=validator)
        self.assertEqual(record['metadata']['paired_fp16_sites'], 1)

    def test_all_half_bit_patterns(self):
        self.run_copy(np.arange(65536, dtype=np.uint16).reshape(2048, 32).view(np.float16))

    def test_odd_width_tail(self):
        self.run_copy(np.random.default_rng(1029).integers(0, 65536, (13, 29), np.uint16).view(np.float16))

    def test_unaligned_column(self):
        self.run_copy(np.random.default_rng(1031).integers(0, 65536, (16, 34), np.uint16).view(np.float16), offset=1)


class DirectB(unittest.TestCase):
    phase = 'R10_CHECK'
    implementation = 'triton_t1'
    options = dict(outer.OuterA.options, direct_b_loads=True, wgmma_nrc=16, paired_fp16_loads=True)
    compile_and_run = outer.OuterA.compile_and_run

    def run_wide(self, n, tile, k=16, observe=False):
        rng = np.random.default_rng(1027)
        a = rng.uniform(-0.5, 0.5, (13, k)).astype(np.float16)
        b = rng.uniform(-0.5, 0.5, (k, n)).astype(np.float16)
        output, observed = np.full((13, n), np.nan, np.float32), np.full((k, n), np.nan, np.float32)
        record = self.compile_and_run(wide_b_dot,
            dict(a='*fp16', b='*fp16', output='*fp32', observed='*fp32', M='i32', N='i32', K='i32',
                 BN='constexpr', OBSERVE='constexpr'), dict(BN=tile, OBSERVE=observe),
            (1,), [a, b, output, observed, 13, n, k], gemm_reference(a, b), output, seed=1027,
            expected_probes=dict(tcu_retired_uops=16*tile, dxa_transfers=0))
        self.assertEqual(record['metadata']['direct_b_load_sites'], 0 if observe else 1)
        if observe:
            np.testing.assert_array_equal(observed, b.astype(np.float32))

    def test_direct_n16(self): self.run_wide(16, 16)
    def test_direct_n128(self): self.run_wide(128, 128)
    def test_direct_masked_tail(self): self.run_wide(29, 32, k=13)
    def test_direct_live_observer(self): self.run_wide(32, 32, observe=True)


class PairedB(direct.DirectA):
    phase = 'R10_CHECK'
    options = dict(direct.DirectA.options, pack_dot_b=True, paired_b_loads=True,
                   reuse_pointwise_state=True, inline_fp16_casts=True, specialize_exp_range=True)

    def test_paired_full_tile(self):
        record = self.run_gemm(16, 8, 64, 32)
        self.assertEqual(record['metadata']['paired_b_sites'], 1)

    def test_paired_even_stride_tail(self):
        record = self.run_gemm(19, 10, 31, 64)
        self.assertEqual(record['metadata']['paired_b_sites'], 1)

    def test_paired_unaligned_column(self):
        rng = np.random.default_rng(1021)
        a = rng.uniform(-0.5, 0.5, (16, 32)).astype(np.float16)
        b = rng.uniform(-0.5, 0.5, (32, 10)).astype(np.float16)
        output = np.full((16, 8), np.nan, np.float32)
        record = self.compile_and_run(offset_b_dot,
            dict(a='*fp16', b='*fp16', output='*fp32', M='i32', N='i32', K='i32',
                 BM='constexpr', BN='constexpr', BK='constexpr'), dict(BM=16, BN=8, BK=32),
            (1,), [a, b, output, 16, 10, 32], gemm_reference(a, b[:, 1:9]), output,
            seed=1021, expected_probes=dict(tcu_retired_uops=256, dxa_transfers=0))
        self.assertEqual(record['metadata']['paired_b_sites'], 1)

    def test_paired_read_after_alias_write(self):
        rng = np.random.default_rng(1023)
        a = rng.uniform(-0.5, 0.5, (16, 16)).astype(np.float16)
        original = a.copy()
        output = np.full((16, 8), np.nan, np.float32)
        expected = gemm_reference(original, np.full((16, 8), 3, np.float16))
        record = self.compile_and_run(direct.write_between_load_and_dot,
            dict(a='*fp16', alias='*fp16', b='*fp16', output='*fp32', M='i32', N='i32', K='i32',
                 steps='i32', BM='constexpr', BN='constexpr', BK='constexpr'), dict(BM=16, BN=8, BK=16),
            (1,), [a, a, a, output, 16, 8, 16, 1], expected, output,
            seed=1023, expected_probes=dict(tcu_retired_uops=128, dxa_transfers=0))
        self.assertEqual(record['metadata']['paired_b_sites'], 1)
        self.assertEqual(record['metadata']['direct_a_sites'], 0)
        np.testing.assert_array_equal(a, np.full_like(a, 3))


class T1Attention(unittest.TestCase):
    phase = 'R10_CHECK'
    implementation = 'triton_t1'
    options = dict(outer.OuterA.options, enable_fast_math=True, wgmma_nrc=16, direct_b_loads=True,
                   paired_fp16_loads=True)
    compile_and_run = outer.OuterA.compile_and_run

    def run_attention(self, s, d, bn):
        rng = np.random.default_rng(1025)
        q, k, v = [rng.uniform(-0.5, 0.5, (1, 2, s, d)).astype(np.float16) for _ in range(3)]
        output = np.full(q.shape, np.nan, np.float32)
        key_tiles = sum(math.ceil(min((i+1)*16, s)/bn) for i in range(math.ceil(s/16)))
        tcu = 64*((bn//8)*(d//8)*2)*2*key_tiles
        record = self.compile_and_run(attention_transposed,
            dict(q='*fp16', k='*fp16', v='*fp16', output='*fp32', S='constexpr', D='constexpr',
                 HEADS='constexpr', BM='constexpr', BN='constexpr', BO='constexpr'),
            dict(S=s, D=d, HEADS=2, BM=16, BN=bn, BO=d), (math.ceil(s/16), 2, 1),
            [q, k, v, output], attention_reference(q, k, v), output, seed=1025,
            expected_probes=dict(tcu_retired_uops=tcu, dxa_transfers=0))
        self.assertEqual(record['metadata']['streamed_outer_a_sites'], 1)
        self.assertEqual(record['metadata']['dxa_descriptors'], [])
        self.assertLessEqual(record['metadata']['shared'], 16384)
        self.assertEqual(record['metadata']['direct_b_load_sites'], 1)
        self.assertEqual(record['metadata']['paired_fp16_sites'], 2)

    def test_bn16_full_output_tail(self): self.run_attention(23, 128, 16)
    def test_bn32_d64(self): self.run_attention(64, 64, 32)


if __name__ == '__main__':
    unittest.main()
