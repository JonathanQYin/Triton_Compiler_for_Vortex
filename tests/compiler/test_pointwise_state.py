from pathlib import Path
import os
import sys
import unittest

import numpy as np
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_direct_a as direct
from baselines.cpu.reference import gemm_reference


@triton.jit
def shared_max(a, b, output, scaled, observed, BLOCK: tl.constexpr, OBSERVE: tl.constexpr):
    index = tl.arange(0, BLOCK)
    av, bv = tl.load(a+index), tl.load(b+index)
    maximum = tl.maximum(av, bv)
    tl.store(output+index, maximum)
    tl.store(scaled+index, maximum*2)
    if OBSERVE:
        tl.store(observed+index, av)
        tl.store(observed+BLOCK+index, bv)


@triton.jit
def swap_carries(a, b, output_a, output_b, steps, BLOCK: tl.constexpr):
    index = tl.arange(0, BLOCK)
    left, right = tl.load(a+index), tl.load(b+index)
    for iteration in range(steps):
        old_left = left
        left, right = right, old_left
    tl.store(output_a+index, left)
    tl.store(output_b+index, right)


@triton.jit
def temporary_yield(a, b, output_a, output_b, steps, BLOCK: tl.constexpr):
    index = tl.arange(0, BLOCK)
    left, right = tl.load(a+index), tl.load(b+index)
    for iteration in range(steps):
        next_left = tl.exp(right)
        next_right = left+0.25
        left, right = next_left, next_right
    tl.store(output_a+index, left)
    tl.store(output_b+index, right)


@triton.jit
def transposed_dot(a, b, output, observed, BK: tl.constexpr, OBSERVE: tl.constexpr):
    rows, cols, inner = tl.arange(0, 16), tl.arange(0, 8), tl.arange(0, BK)
    av = tl.load(a+rows[:, None]*BK+inner[None, :])
    bv = tl.load(b+cols[:, None]*BK+inner[None, :])
    product = tl.dot(av, tl.trans(bv), input_precision='ieee')
    tl.store(output+rows[:, None]*8+cols[None, :], product)
    if OBSERVE:
        tl.store(observed+cols[:, None]*BK+inner[None, :], bv.to(tl.float32))


@triton.jit
def round_half(x, output, count, BLOCK: tl.constexpr):
    index = tl.program_id(0)*BLOCK+tl.arange(0, BLOCK)
    value = tl.load(x+index, index < count, other=0)
    tl.store(output+index, value.to(tl.float16), index < count)


@triton.jit
def pointwise_exp(x, output, count, BLOCK: tl.constexpr):
    index = tl.program_id(0)*BLOCK+tl.arange(0, BLOCK)
    value = tl.load(x+index, index < count, other=0)
    tl.store(output+index, tl.exp(value), index < count)


def compare_half_bits(actual, expected, allow_nan=False):
    equal = actual.view(np.uint16) == expected.view(np.uint16)
    if allow_nan:
        equal |= np.isnan(actual) & np.isnan(expected) & (np.signbit(actual) == np.signbit(expected))
    mismatches = int(np.count_nonzero(~equal))
    return dict(passed=mismatches == 0, compared_elements=actual.size, bit_mismatches=mismatches,
                nan_policy='class_and_sign' if allow_nan else 'bit_exact')


def half_special_patterns():
    edges = np.array([0, 1, 0x007fffff, 0x32ffffff, 0x33000000, 0x33000001,
                      0x33800000, 0x33bfffff, 0x33c00000, 0x33c00001,
                      0x387fc000, 0x387fefff, 0x387ff000, 0x387ff001,
                      0x38800000, 0x477fe000, 0x477fefff, 0x477ff000,
                      0x477ff001, 0x47800000, 0x7f800000, 0x7fc12345,
                      0x7f800001], dtype=np.uint32)
    payloads = np.uint32(0x7f800001) | (np.arange(1024, dtype=np.uint32)<<13)
    positive = np.concatenate([edges, payloads])
    return np.concatenate([positive, positive|np.uint32(0x80000000)])


def half_reference_path():
    project = Path(__file__).resolve().parents[2]
    evidence = Path(os.environ.get('TRITON_VORTEX_EVIDENCE', project/'experiments'))
    directory = evidence/'runs/R8_CHECK'/f"suite-{os.environ.get('SLURM_JOB_ID', 'local')}"
    directory.mkdir(parents=True, exist_ok=True)
    return directory/'half_special_reference.npy'


class HalfReference(unittest.TestCase):
    phase = 'R8_CHECK'
    implementation = 'triton_t1'
    options = dict(direct.DirectA.options, reuse_pointwise_state=True, inline_fp16_casts=False)
    compile_and_run = direct.DirectA.compile_and_run

    def test_original_device_special_values(self):
        values = half_special_patterns().view(np.float32)
        with np.errstate(over='ignore', under='ignore', invalid='ignore'):
            expected = values.astype(np.float16)
        output = np.zeros(values.size, np.float16)
        record = self.compile_and_run(round_half,
            dict(x='*fp32', output='*fp16', count='i32', BLOCK='constexpr'), dict(BLOCK=128),
            ((values.size+127)//128,), [values, output, values.size], expected, output,
            expected_probes=dict(tcu_retired_uops=0, dxa_transfers=0),
            validator=lambda actual, reference: compare_half_bits(actual, reference, allow_nan=True))
        self.assertEqual(record['metadata']['inline_fp16_sites'], 0)
        np.save(half_reference_path(), output.view(np.uint16))


class ExpReference(unittest.TestCase):
    phase = 'R8_CHECK'
    implementation = 'triton_t1'
    options = dict(HalfReference.options, enable_fast_math=True, specialize_exp_range=False)
    compile_and_run = direct.DirectA.compile_and_run

    def test_exp_range_and_fallback(self):
        dense = np.linspace(-87, 0, 32769, dtype=np.float32)
        boundary = np.array([-110, -103.97208404541015625, -87, -0.0, 0.0, 1,
                             88.72283935546875, 90], np.float32)
        boundaries = np.concatenate([boundary, np.nextafter(boundary, np.float32('-inf')),
                                     np.nextafter(boundary, np.float32('inf'))])
        random = np.random.default_rng(811).uniform(-110, 90, 2048).astype(np.float32)
        special = np.array([0x7f800000, 0xff800000, 0x7fc12345, 0xff812345], np.uint32).view(np.float32)
        values = np.concatenate([dense, boundaries, random, special])
        reference_path = half_reference_path().with_name('exp_original_reference.npy')
        enabled = self.options['specialize_exp_range']
        if enabled:
            expected = np.load(reference_path).view(np.float32)
            def validator(actual, reference):
                mismatches = int(np.count_nonzero(actual.view(np.uint32) != reference.view(np.uint32)))
                return dict(passed=mismatches == 0, bit_mismatches=mismatches,
                            compared_elements=actual.size, nan_policy='bit_exact')
        else:
            with np.errstate(over='ignore', under='ignore', invalid='ignore'):
                expected = np.exp(values.astype(np.float64)).astype(np.float32)
            def validator(actual, reference):
                passed = np.all(np.isclose(actual, reference, rtol=0.00002, atol=1e-44, equal_nan=True))
                return dict(passed=bool(passed), compared_elements=actual.size,
                            reference='CPU exp; special-value classes checked')
        output = np.zeros_like(values)
        record = self.compile_and_run(pointwise_exp,
            dict(x='*fp32', output='*fp32', count='i32', BLOCK='constexpr'), dict(BLOCK=128),
            ((values.size+127)//128,), [values, output, values.size], expected, output,
            expected_probes=dict(tcu_retired_uops=0, dxa_transfers=0), validator=validator)
        self.assertEqual(record['metadata']['specialized_exp_sites'], int(enabled))
        if not enabled:
            np.save(reference_path, output.view(np.uint32))


class ExpSpecialized(ExpReference):
    options = dict(ExpReference.options, specialize_exp_range=True)


class PointwiseState(direct.DirectA):
    phase = 'R8_CHECK'
    options = dict(direct.DirectA.options, reuse_pointwise_state=True, inline_fp16_casts=True,
                   specialize_exp_range=True)

    def check_shared_max(self, observe):
        a = np.linspace(-1, 1, 64, dtype=np.float32)
        b = a[::-1].copy()
        expected = np.maximum(a, b)
        original = np.concatenate([a, b])
        output, scaled = np.full_like(a, np.nan), np.full_like(a, np.nan)
        observed = np.full(128, np.nan, np.float32)
        record = self.compile_and_run(shared_max,
            dict(a='*fp32', b='*fp32', output='*fp32', scaled='*fp32', observed='*fp32',
                 BLOCK='constexpr', OBSERVE='constexpr'), dict(BLOCK=64, OBSERVE=observe),
            (1,), [a, b, output, scaled, observed], expected, output,
            expected_probes=dict(tcu_retired_uops=0, dxa_transfers=0))
        np.testing.assert_array_equal(scaled, expected*2)
        self.assertEqual(record['metadata']['cached_pointwise_values'], 1)
        self.assertEqual(record['metadata']['reused_pointwise_buffers'], 0 if observe else 1)
        if observe:
            np.testing.assert_array_equal(observed, original)

    def test_shared_max_dead_input(self): self.check_shared_max(False)
    def test_shared_max_live_observers(self): self.check_shared_max(True)

    def check_swap(self, steps):
        a, b = np.arange(64, dtype=np.float32), np.arange(64, dtype=np.float32)+100
        output_a, output_b = np.full_like(a, np.nan), np.full_like(b, np.nan)
        expected_a, expected_b = (b, a) if steps % 2 else (a, b)
        record = self.compile_and_run(swap_carries,
            dict(a='*fp32', b='*fp32', output_a='*fp32', output_b='*fp32', steps='i32', BLOCK='constexpr'),
            dict(BLOCK=64), (1,), [a, b, output_a, output_b, steps], expected_a, output_a,
            expected_probes=dict(tcu_retired_uops=0, dxa_transfers=0))
        np.testing.assert_array_equal(output_b, expected_b)
        self.assertEqual(record['metadata']['elided_loop_yields'], 0)

    def test_swap_zero(self): self.check_swap(0)
    def test_swap_one(self): self.check_swap(1)
    def test_swap_even(self): self.check_swap(2)
    def test_swap_odd(self): self.check_swap(3)

    def test_temporary_yield(self):
        a, b = np.linspace(-0.2, 0.2, 64, dtype=np.float32), np.linspace(0.1, -0.1, 64, dtype=np.float32)
        left, right = a.copy(), b.copy()
        for _ in range(3):
            left, right = np.exp(right).astype(np.float32), left+np.float32(0.25)
        output_a, output_b = np.full_like(a, np.nan), np.full_like(b, np.nan)
        record = self.compile_and_run(temporary_yield,
            dict(a='*fp32', b='*fp32', output_a='*fp32', output_b='*fp32', steps='i32', BLOCK='constexpr'),
            dict(BLOCK=64), (1,), [a, b, output_a, output_b, 3], left, output_a,
            expected_probes=dict(tcu_retired_uops=0, dxa_transfers=0))
        np.testing.assert_allclose(output_b, right, atol=0.0001, rtol=0.0001)
        self.assertGreater(record['metadata']['elided_loop_yields'], 0)

    def check_repack(self, k, observe):
        self.options = dict(self.options, relax_readonly_sync=True, repack_kmajor_b=True)
        rng = np.random.default_rng(67)
        a = rng.uniform(-0.5, 0.5, (16, k)).astype(np.float16)
        b = rng.uniform(-0.5, 0.5, (8, k)).astype(np.float16)
        output, observed = np.full((16, 8), np.nan, np.float32), np.full((8, k), np.nan, np.float32)
        original = b.astype(np.float32)
        record = self.compile_and_run(transposed_dot,
            dict(a='*fp16', b='*fp16', output='*fp32', observed='*fp32', BK='constexpr', OBSERVE='constexpr'),
            dict(BK=k, OBSERVE=observe), (1,), [a, b, output, observed], gemm_reference(a, b.T), output,
            seed=67, expected_probes=dict(tcu_retired_uops=(k//8)*4*16, dxa_transfers=0))
        self.assertEqual(record['metadata']['repacked_b_tiles'], 0 if observe else 1)
        if observe:
            np.testing.assert_array_equal(observed, original)

    def test_repack_kmajor_32(self): self.check_repack(32, False)
    def test_repack_kmajor_8(self): self.check_repack(8, False)
    def test_repack_kmajor_16(self): self.check_repack(16, False)
    def test_repack_kmajor_64(self): self.check_repack(64, False)
    def test_repack_kmajor_128(self): self.check_repack(128, False)
    def test_repack_live_observer(self): self.check_repack(32, True)

    def check_half_round(self, patterns, expected_bits=None):
        values = np.asarray(patterns, dtype=np.uint32).view(np.float32)
        with np.errstate(over='ignore', under='ignore', invalid='ignore'):
            expected = values.astype(np.float16)
        if expected_bits is not None:
            expected = expected_bits.view(np.float16)
        output = np.zeros(values.size, np.float16)
        record = self.compile_and_run(round_half,
            dict(x='*fp32', output='*fp16', count='i32', BLOCK='constexpr'), dict(BLOCK=128),
            ((values.size+127)//128,), [values, output, values.size], expected, output,
            expected_probes=dict(tcu_retired_uops=0, dxa_transfers=0),
            validator=compare_half_bits)
        self.assertEqual(record['metadata']['inline_fp16_sites'], 1)

    def test_half_normal_rounding_boundaries(self):
        halves = np.arange(0x0400, 0x7c00, dtype=np.uint16).view(np.float16)
        bases = halves.astype(np.float32).view(np.uint32)
        # Both signs, every normal half bin, and values immediately around its midpoint.
        positive = np.stack([bases, bases+0xfff, bases+0x1000, bases+0x1001], axis=1).ravel()
        self.check_half_round(np.concatenate([positive, positive|np.uint32(0x80000000)]))

    def test_half_special_and_underflow_boundaries(self):
        self.check_half_round(half_special_patterns(), expected_bits=np.load(half_reference_path()))

    def test_half_subnormal_rounding_boundaries(self):
        bases = np.arange(1024, dtype=np.uint16).view(np.float16).astype(np.float32)
        following = np.arange(1, 1025, dtype=np.uint16).view(np.float16).astype(np.float32)
        midpoint = ((bases+following)*np.float32(0.5)).view(np.uint32)
        positive = np.stack([bases.view(np.uint32), midpoint-1, midpoint, midpoint+1], axis=1).ravel()
        self.check_half_round(np.concatenate([positive, positive|np.uint32(0x80000000)]))


class PointwiseStatePipeline(direct.DirectAPipeline):
    phase = 'R8_CHECK'
    options = dict(direct.DirectAPipeline.options, reuse_pointwise_state=True, inline_fp16_casts=True,
                   specialize_exp_range=True)


if __name__ == '__main__':
    unittest.main()
