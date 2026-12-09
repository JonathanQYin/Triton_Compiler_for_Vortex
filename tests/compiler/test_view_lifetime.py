from pathlib import Path
import sys
import unittest
import numpy as np
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_end_to_end as baseline
from baselines.cpu.reference import gemm_reference
from kernels.copy import copy_kernel


@triton.jit
def observed_transpose(a, b, replacement, output):
    rr = tl.arange(0, 8)
    kk = tl.arange(0, 16)
    mm = tl.arange(0, 16)
    original = tl.load(b+rr[:, None]*16+kk[None, :])
    av = tl.load(a+mm[:, None]*16+kk[None, :])
    product = tl.dot(av, tl.trans(original), input_precision='ieee')
    # This load can recycle dead dot inputs, but original is still observable.
    later = tl.load(replacement+rr[:, None]*16+kk[None, :])
    tl.store(output+mm[:, None]*8+rr[None, :], product)
    tl.store(output+256+rr[:, None]*16+kk[None, :], later.to(tl.float32))
    tl.store(output+128+rr[:, None]*16+kk[None, :], original.to(tl.float32))


class ViewLifetime(unittest.TestCase):
    phase = 'R5'
    implementation = 'triton_t1_view_observer'
    options = dict(enable_wgmma=True, reuse_local_buffers=True, direct_b_views=True)
    compile_and_run = baseline.EndToEnd.compile_and_run

    def test_pack_option_on_copy(self):
        self.options = dict(self.options, pack_dot_b=True)
        values = np.arange(37, dtype=np.float32)
        output = np.full_like(values, np.nan)
        self.compile_and_run(copy_kernel,
            dict(x='*fp32', y='*fp32', count='i32', BLOCK='constexpr'), dict(BLOCK=32),
            (2,), [values, output, 37], values, output,
            expected_probes=dict(tcu_retired_uops=0, dxa_transfers=0))

    def test_source_observed_after_dot(self):
        rng = np.random.default_rng(31)
        a = rng.uniform(-0.5, 0.5, (16, 16)).astype(np.float16)
        b = rng.uniform(-0.5, 0.5, (8, 16)).astype(np.float16)
        replacement = np.full_like(b, 3)
        output = np.full(384, np.nan, np.float32)
        expected = np.concatenate([gemm_reference(a, b.T).ravel(),
                                   b.astype(np.float64).ravel(), replacement.ravel()])
        self.compile_and_run(observed_transpose,
            dict(a='*fp16', b='*fp16', replacement='*fp16', output='*fp32'), {}, (1,),
            [a, b, replacement, output], expected, output, seed=31,
            expected_probes=dict(tcu_retired_uops=128, dxa_transfers=0))


if __name__ == '__main__':
    unittest.main()
