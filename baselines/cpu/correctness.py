import numpy as np


# The original 0.003 bounds were 8-16% of a typical attention output (median
# magnitude about 0.03 with the default inputs). Across every recorded run,
# including wide-range inputs, the worst error is 8.2e-5 for compiler-generated
# kernels and 4.1e-4 for the hand-written pipeline, so 0.001 keeps margin for
# FP16 probability rounding while rejecting errors the old bound let through.
def compare(actual, reference, atol=0.001, rtol=0.001):
    actual = np.asarray(actual, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    if actual.shape != reference.shape:
        raise ValueError(f'shape mismatch: {actual.shape} vs {reference.shape}')
    if not np.isfinite(actual).all() or not np.isfinite(reference).all():
        return {'passed': False, 'max_abs_error': None, 'max_rel_error': None,
                'nrmse': None, 'reason': 'nonfinite output or reference'}
    error = np.abs(actual-reference)
    scale = np.maximum(np.abs(reference), 1e-8)
    rms = np.sqrt(np.mean(reference*reference))
    return {'passed': bool(np.all(error <= atol+rtol*np.abs(reference))),
            'max_abs_error': float(error.max(initial=0)),
            'max_rel_error': float((error/scale).max(initial=0)),
            'nrmse': float(np.sqrt(np.mean(error*error))/max(float(rms), 1e-12)),
            'atol': atol, 'rtol': rtol}
