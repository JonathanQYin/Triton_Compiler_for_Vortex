import unittest
import numpy as np

from baselines.cpu.reference import gemm_reference, attention_reference, make_inputs
from baselines.cpu.correctness import compare


class References(unittest.TestCase):
    def test_rectangular_identity(self):
        a = np.eye(3, 5, dtype=np.float16)
        b = np.arange(20, dtype=np.float16).reshape(5, 4)
        np.testing.assert_array_equal(gemm_reference(a, b), b[:3])

    def test_uniform_causal_average(self):
        q = np.zeros((1, 2, 7, 4), dtype=np.float16)
        v = np.arange(q.size, dtype=np.float16).reshape(q.shape)
        expected = np.cumsum(v.astype(np.float64), axis=-2)/np.arange(1, 8)[None, None, :, None]
        np.testing.assert_allclose(attention_reference(q, q, v), expected, rtol=1e-12)

    def test_causal_prefix(self):
        shape = dict(B=1, H=2, S=9, D=4)
        inputs = make_inputs('attention', shape, 13)
        full = attention_reference(**inputs)
        prefix = attention_reference(*(inputs[k][..., :5, :] for k in ['q', 'k', 'v']))
        np.testing.assert_allclose(full[..., :5, :], prefix, rtol=1e-12, atol=1e-12)

    def test_metrics_reject_nonfinite(self):
        self.assertFalse(compare(np.array([np.nan]), np.array([0]))['passed'])
        self.assertEqual(compare(np.zeros(3), np.zeros(3))['nrmse'], 0)

    def test_seed_and_quantization(self):
        shape = dict(M=7, N=9, K=5)
        a = make_inputs('gemm', shape, 17)
        b = make_inputs('gemm', shape, 17)
        self.assertEqual(a['a'].dtype, np.float16)
        np.testing.assert_array_equal(a['a'], b['a'])


if __name__ == '__main__':
    unittest.main()
