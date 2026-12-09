"""The PyTorch functions tried on Vortex, with small input shapes.

Each case is an ordinary PyTorch function of tensors. inductor/generate.py has
TorchInductor compile it, run.py executes the result with the kernels on Vortex.
`inputs` is a list of (shape, kind): 'normal' is standard normal times `scale`,
'positive' is uniform in [0.1, 2.1) for functions defined on positive values.
"""
from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F


@dataclass
class Case:
    name: str
    function: object
    inputs: list
    xblock: int = 8       # x elements per program; Inductor's tuner would choose this
    scale: float = 1.0
    seed: int = 0


def normal(*shape):
    return (shape, 'normal')


def positive(*shape):
    return (shape, 'positive')


def tiny_attention(q, k, v):
    scores = q @ k.transpose(0, 1) / math.sqrt(q.shape[-1])
    return torch.softmax(scores, dim=-1) @ v


CASES = [
    # softmax, as in the first experiment
    Case('softmax_8x16', lambda x: torch.softmax(x, -1), [normal(8, 16)]),
    Case('softmax_8x16_xblock1', lambda x: torch.softmax(x, -1), [normal(8, 16)], xblock=1),
    Case('softmax_5x7', lambda x: torch.softmax(x, -1), [normal(5, 7)], seed=3),
    Case('softmax_3x100', lambda x: torch.softmax(x, -1), [normal(3, 100)], xblock=4, seed=4),
    Case('softmax_32x64', lambda x: torch.softmax(x, -1), [normal(32, 64)], seed=5),
    Case('softmax_8x16_wide', lambda x: torch.softmax(x, -1), [normal(8, 16)], scale=10.0, seed=6),
    Case('log_softmax_8x16', lambda x: torch.log_softmax(x, -1), [normal(8, 16)]),
    # activations
    Case('relu_8x16', torch.relu, [normal(8, 16)]),
    Case('leaky_relu_8x16', lambda x: F.leaky_relu(x, 0.01), [normal(8, 16)]),
    Case('sigmoid_8x16', torch.sigmoid, [normal(8, 16)]),
    Case('tanh_8x16', torch.tanh, [normal(8, 16)]),
    Case('gelu_8x16', F.gelu, [normal(8, 16)]),
    Case('silu_8x16', lambda x: F.silu(x), [normal(8, 16)]),
    # elementwise arithmetic and math
    Case('residual_add_8x16', lambda x, y: x+0.5*y, [normal(8, 16), normal(8, 16)]),
    Case('clamp_8x16', lambda x: torch.clamp(x, -0.5, 0.5), [normal(8, 16)]),
    Case('abs_8x16', torch.abs, [normal(8, 16)]),
    Case('exp_8x16', torch.exp, [normal(8, 16)]),
    Case('log_8x16', torch.log, [positive(8, 16)]),
    Case('sqrt_8x16', torch.sqrt, [positive(8, 16)]),
    Case('rsqrt_8x16', torch.rsqrt, [positive(8, 16)]),
    # reductions
    Case('sum_rows_8x16', lambda x: x.sum(-1), [normal(8, 16)]),
    Case('mean_rows_8x16', lambda x: x.mean(-1), [normal(8, 16)]),
    Case('max_rows_8x16', lambda x: x.amax(-1), [normal(8, 16)]),
    Case('mse_8x16', lambda x, y: ((x-y)**2).mean(), [normal(8, 16), normal(8, 16)]),
    # normalization
    Case('layer_norm_8x16', lambda x, w, b: F.layer_norm(x, (16,), w, b),
         [normal(8, 16), normal(16), normal(16)]),
    # matrix products: Inductor calls a library for these by default
    Case('linear_8x16_to_4', lambda x, w, b: F.linear(x, w, b), [normal(8, 16), normal(4, 16), normal(4)]),
    Case('attention_8x16', tiny_attention, [normal(8, 16), normal(8, 16), normal(8, 16)]),
]
BY_NAME = {case.name: case for case in CASES}


def make_inputs(case, dtype=torch.float32):
    generator = torch.Generator().manual_seed(case.seed)
    values = []
    for shape, kind in case.inputs:
        if kind == 'normal':
            values.append(torch.randn(*shape, generator=generator)*case.scale)
        else:
            values.append(torch.rand(*shape, generator=generator)*2+0.1)
    return [value.to(dtype) for value in values]
