"""CPU references evaluate the already-quantized inputs in float64."""

import math
import numpy as np


def gemm_reference(a, b):
    return a.astype(np.float64) @ b.astype(np.float64)


def attention_reference(q, k, v):
    scores = (q.astype(np.float64) @ k.astype(np.float64).swapaxes(-1, -2))
    scores /= math.sqrt(q.shape[-1])
    s = q.shape[-2]
    scores[..., np.triu_indices(s, 1)[0], np.triu_indices(s, 1)[1]] = -np.inf
    scores -= scores.max(axis=-1, keepdims=True)
    probabilities = np.exp(scores)
    probabilities /= probabilities.sum(axis=-1, keepdims=True)
    return probabilities @ v.astype(np.float64)


def make_inputs(workload, shape, seed=0, pattern='random'):
    rng = np.random.default_rng(seed)
    if workload == 'gemm':
        shapes = [(shape['M'], shape['K']), (shape['K'], shape['N'])]
        names = ['a', 'b']
    else:
        shapes = [(shape['B'], shape['H'], shape['S'], shape['D'])]*3
        names = ['q', 'k', 'v']
    arrays = {}
    for name, dims in zip(names, shapes):
        if pattern == 'random':
            values = rng.uniform(-0.5, 0.5, size=dims)
        elif pattern == 'zeros':
            values = np.zeros(dims)
        elif pattern == 'structured':
            values = np.zeros(dims)
            if workload == 'gemm':
                np.fill_diagonal(values, 1)
            elif name == 'v':
                values[...] = np.arange(dims[-1]) / dims[-1]
        elif pattern == 'constant':
            values = np.full(dims, 0.25)
        elif pattern in {'wide', 'peaked', 'extreme'}:
            # Uniform(-0.5, 0.5) inputs give attention scores within about +-0.4, so
            # softmax weights stay close to uniform and exp() sees a narrow range.
            # These patterns widen it: with D=64, 'peaked' scores have a standard
            # deviation near 5 (a few keys dominate each row) and 'extreme' near 48
            # (most exponent arguments fall below the FP32 underflow threshold).
            # V keeps its original scale; GEMM uses the wide range for A and B.
            scale = 12.0 if pattern == 'extreme' else 4.0
            if workload == 'attention' and name == 'v': scale = 0.5
            values = rng.uniform(-scale, scale, size=dims)
        else:
            raise ValueError(f'unknown input pattern: {pattern}')
        arrays[name] = np.asarray(values, dtype='<f2')
    return arrays
