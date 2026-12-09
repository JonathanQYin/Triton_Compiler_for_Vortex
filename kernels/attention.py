import triton
import triton.language as tl


@triton.jit
def attention(q, k, v, output, S: tl.constexpr, D: tl.constexpr,
              HEADS: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BO: tl.constexpr):
    head = tl.program_id(1)
    rows = tl.program_id(0)*BM+tl.arange(0, BM)
    dims = tl.arange(0, D)
    out_dims = tl.program_id(2)*BO+tl.arange(0, BO)
    global_rows = head*S+rows
    qt = tl.load(q+global_rows[:, None]*D+dims[None, :],
                 (global_rows[:, None] < HEADS*S) & (dims[None, :] < D), other=0)
    maximum = tl.full((BM,), -float('inf'), tl.float32)
    denominator = tl.full((BM,), 0, tl.float32)
    accumulator = tl.full((BM, BO), 0, tl.float32)
    # Split the output columns to keep D=128 within the 16 KB local store.
    end = tl.minimum((tl.program_id(0)+1)*BM, S)
    for start in range(0, end, BN):
        keys = start+tl.arange(0, BN)
        kt = tl.load(k+(head*S+keys[None, :])*D+dims[:, None],
                     (keys[None, :] < S) & (dims[:, None] < D), other=0)
        scores = tl.dot(qt, kt, input_precision='ieee')*(D**-0.5)
        scores = tl.where((keys[None, :] <= rows[:, None]) & (keys[None, :] < S),
                          scores, -float('inf'))
        next_maximum = tl.maximum(maximum, tl.max(scores, axis=1))
        alpha = tl.exp(maximum-next_maximum)
        probabilities = tl.exp(scores-next_maximum[:, None])
        next_denominator = alpha*denominator+tl.sum(probabilities, axis=1)
        vt = tl.load(v+(head*S+keys[:, None])*D+out_dims[None, :],
                     (head*S+keys[:, None] < HEADS*S) & (out_dims[None, :] < D), other=0)
        accumulator = tl.dot(probabilities.to(tl.float16), vt,
                             accumulator*alpha[:, None], input_precision='ieee')
        maximum = next_maximum
        denominator = next_denominator
    result = accumulator/denominator[:, None]
    tl.store(output+global_rows[:, None]*D+out_dims[None, :], result,
             (rows[:, None] < S) & (out_dims[None, :] < D))


# Keep the original variant as a control for memory-layout experiments.
@triton.jit
def attention_transposed(q, k, v, output, S: tl.constexpr, D: tl.constexpr,
              HEADS: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BO: tl.constexpr):
    head = tl.program_id(1)
    rows = tl.program_id(0)*BM+tl.arange(0, BM)
    dims = tl.arange(0, D)
    out_dims = tl.program_id(2)*BO+tl.arange(0, BO)
    global_rows = head*S+rows
    qt = tl.load(q+global_rows[:, None]*D+dims[None, :],
                 (global_rows[:, None] < HEADS*S) & (dims[None, :] < D), other=0)
    maximum = tl.full((BM,), -float('inf'), tl.float32)
    denominator = tl.full((BM,), 0, tl.float32)
    accumulator = tl.full((BM, BO), 0, tl.float32)
    # Split the output columns to keep D=128 within the 16 KB local store.
    end = tl.minimum((tl.program_id(0)+1)*BM, S)
    for start in range(0, end, BN):
        keys = start+tl.arange(0, BN)
        kr = tl.load(k+(head*S+keys[:, None])*D+dims[None, :],
                     (head*S+keys[:, None] < HEADS*S) & (dims[None, :] < D), other=0)
        kt = tl.trans(kr)
        scores = tl.dot(qt, kt, input_precision='ieee')*(D**-0.5)
        scores = tl.where((keys[None, :] <= rows[:, None]) & (keys[None, :] < S),
                          scores, -float('inf'))
        next_maximum = tl.maximum(maximum, tl.max(scores, axis=1))
        alpha = tl.exp(maximum-next_maximum)
        probabilities = tl.exp(scores-next_maximum[:, None])
        next_denominator = alpha*denominator+tl.sum(probabilities, axis=1)
        vt = tl.load(v+(head*S+keys[:, None])*D+out_dims[None, :],
                     (head*S+keys[:, None] < HEADS*S) & (out_dims[None, :] < D), other=0)
        accumulator = tl.dot(probabilities.to(tl.float16), vt,
                             accumulator*alpha[:, None], input_precision='ieee')
        maximum = next_maximum
        denominator = next_denominator
    result = accumulator/denominator[:, None]
    tl.store(output+global_rows[:, None]*D+out_dims[None, :], result,
             (rows[:, None] < S) & (out_dims[None, :] < D))
