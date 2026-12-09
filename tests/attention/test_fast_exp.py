from pathlib import Path
import sys
import unittest
import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT/'tests/compiler'))
import test_end_to_end as baseline
from kernels.vector_add import exponential


class FastExp(unittest.TestCase):
    phase = 'P5'
    implementation = 'triton_fast_exp'
    options = dict(enable_fast_math=True)
    compile_and_run = baseline.EndToEnd.compile_and_run

    def test_range_and_special_values(self):
        rng = np.random.default_rng(17)
        x = np.concatenate([np.linspace(-110, 88.72, 10001), rng.uniform(-100, 88, 10001),
                            [np.nan, np.inf, -np.inf, -0.0, 0.0, 88.72283935546875,
                             -103.97208404541015625]]).astype(np.float32)
        output = np.full_like(x, np.nan)
        with np.errstate(over='ignore', under='ignore', invalid='ignore'):
            expected = np.exp(x.astype(np.float64)).astype(np.float32)

        def validate(actual, reference):
            finite = np.isfinite(reference)
            ulp = np.abs(actual[finite].view(np.uint32).astype(np.int64)-
                         reference[finite].view(np.uint32).astype(np.int64))
            special = bool(np.array_equal(np.isnan(actual), np.isnan(reference)) and
                           np.array_equal(np.isinf(actual), np.isinf(reference)))
            maximum = int(ulp.max(initial=0))
            return dict(passed=special and maximum <= 3, max_ulp_error=maximum,
                        special_values_match=special, samples=x.size,
                        max_abs_error=None, max_rel_error=None, nrmse=None)

        self.compile_and_run(exponential,
            dict(x='*fp32', y='*fp32', count='i32', BLOCK='constexpr'), dict(BLOCK=32),
            ((x.size+31)//32,), [x, output, x.size], expected, output, seed=17, validator=validate)


if __name__ == '__main__':
    unittest.main()
