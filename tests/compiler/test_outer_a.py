from pathlib import Path
import sys
import unittest

import numpy as np
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_direct_a as direct
import test_pipeline as pipeline
from baselines.cpu.reference import gemm_reference, attention_reference
from kernels.attention import attention_transposed


@triton.jit
def outer_a_loop(a, b, output, observed, M, N, K, steps,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                 OBSERVE: tl.constexpr, WRITE_BEFORE: tl.constexpr, WRITE_AFTER: tl.constexpr):
    rows, cols, inner = tl.arange(0, BM), tl.arange(0, BN), tl.arange(0, BK)
    mask_a = (rows[:, None] < M) & (inner[None, :] < K)
    av = tl.load(a+rows[:, None]*K+inner[None, :], mask_a, other=0)
    if WRITE_BEFORE:
        tl.store(a+rows[:, None]*K+inner[None, :], 2.0, mask_a)
    accumulator = tl.full((BM, BN), 0, tl.float32)
    for iteration in range(steps):
        bv = tl.load(b+iteration*K*N+inner[:, None]*N+cols[None, :],
                     (inner[:, None] < K) & (cols[None, :] < N), other=0)
        accumulator = tl.dot(av, bv, accumulator, input_precision='ieee')
        if WRITE_AFTER:
            # A write after dot must not change the outer load's later uses.
            tl.store(a+rows[:, None]*K+inner[None, :], 2.0, mask_a)
    if OBSERVE:
        tl.store(observed+rows[:, None]*K+inner[None, :], av.to(tl.float32), mask_a)
    tl.store(output+rows[:, None]*N+cols[None, :], accumulator,
             (rows[:, None] < M) & (cols[None, :] < N))


class OuterA(unittest.TestCase):
    phase = 'R9_CHECK'
    implementation = 'triton_t1'
    options = dict(direct.DirectA.options, stream_outer_a=True,
                   reuse_pointwise_state=True, inline_fp16_casts=True, specialize_exp_range=True)
    compile_and_run = direct.DirectA.compile_and_run

    def run_outer(self, m=16, n=8, k=32, steps=2, observe=False,
                  write_before=False, write_after=False, alias_output=False):
        rng = np.random.default_rng(917)
        a = rng.uniform(-0.5, 0.5, (m, k)).astype(np.float16)
        b = rng.uniform(-0.5, 0.5, (max(1, steps), k, n)).astype(np.float16)
        original = a.copy()
        output = (a.view(np.float32).ravel()[:m*n].reshape(m, n) if alias_output else
                  np.full((m, n), np.nan, np.float32))
        observed = np.full((m, k), np.nan, np.float32)
        expected = sum((gemm_reference(original, b[i]) for i in range(max(0, steps))),
                       np.zeros((m, n), np.float64))
        constants = dict(BM=16, BN=8, BK=32, OBSERVE=observe,
                         WRITE_BEFORE=write_before, WRITE_AFTER=write_after)
        record = self.compile_and_run(outer_a_loop,
            dict(a='*fp16', b='*fp16', output='*fp32', observed='*fp32', M='i32', N='i32',
                 K='i32', steps='i32', **{key: 'constexpr' for key in constants}), constants,
            (1,), [a, b, output, observed, m, n, k, steps], expected, output, seed=917,
            expected_probes=dict(tcu_retired_uops=max(0, steps)*4*4*16, dxa_transfers=0))
        eligible = not (observe or write_before or write_after)
        self.assertEqual(record['metadata']['streamed_outer_a_sites'], int(eligible))
        self.assertEqual(record['metadata']['direct_a_sites'], int(eligible))
        if observe:
            np.testing.assert_array_equal(observed, original.astype(np.float32))
        if write_before or write_after:
            np.testing.assert_array_equal(a, np.full_like(a, 2))
        return record

    def test_full_tile(self): self.run_outer()
    def test_masked_odd_stride(self): self.run_outer(m=13, n=7, k=31)
    def test_zero_trip(self): self.run_outer(steps=0)
    def test_negative_trip(self): self.run_outer(steps=-1)
    def test_live_observer_fallback(self): self.run_outer(observe=True)
    def test_write_before_loop_fallback(self): self.run_outer(write_before=True)
    def test_write_after_dot_in_loop_fallback(self): self.run_outer(write_after=True)
    def test_output_alias(self): self.run_outer(k=16, alias_output=True)


class Common(direct.DirectA):
    phase = 'R9_CHECK'
    options = OuterA.options


class FirstLoadPipeline(direct.DirectAPipeline):
    phase = 'R9_CHECK'
    options = dict(direct.DirectAPipeline.options, stream_outer_a=True, pipeline_first_load_only=True,
                   reuse_pointwise_state=True, inline_fp16_casts=True, specialize_exp_range=True)

    def run_shape(self, *args, **kwargs):
        record = pipeline.Pipeline.run_shape(self, *args, **kwargs)
        loop, = record['metadata']['pipelined_loops']
        self.assertEqual(loop['slots'], [0])
        self.assertEqual((loop['prefetch_barrier'], loop['serial_barrier']), (1, 2))
        source = Path(record['artifacts']['vxcpp']).read_text()
        self.assertIn('vortex::barrier ready(2);', source)


class FullAttention(unittest.TestCase):
    phase = 'R9_CHECK'
    implementation = 'triton_t3'
    options = dict(FirstLoadPipeline.options, enable_fast_math=True, wgmma_nrc=16)
    compile_and_run = direct.DirectA.compile_and_run

    def test_full_output_tail(self):
        rng = np.random.default_rng(919)
        q, k, v = [rng.uniform(-0.5, 0.5, (1, 2, 23, 128)).astype(np.float16) for _ in range(3)]
        output = np.full(q.shape, np.nan, np.float32)
        record = self.compile_and_run(attention_transposed,
            dict(q='*fp16', k='*fp16', v='*fp16', output='*fp32', S='constexpr', D='constexpr',
                 HEADS='constexpr', BM='constexpr', BN='constexpr', BO='constexpr'),
            dict(S=23, D=128, HEADS=2, BM=16, BN=8, BO=128), (2, 2, 1),
            [q, k, v, output], attention_reference(q, k, v), output, seed=919,
            expected_probes=dict(tcu_retired_uops=20480, dxa_transfers=20))
        self.assertEqual(record['metadata']['streamed_outer_a_sites'], 1)
        self.assertEqual(len(record['metadata']['dxa_descriptors']), 2)
        self.assertLessEqual(record['metadata']['shared'], 16384)
        loop, = record['metadata']['pipelined_loops']
        self.assertEqual(loop['slots'], [0])


if __name__ == '__main__':
    unittest.main()
