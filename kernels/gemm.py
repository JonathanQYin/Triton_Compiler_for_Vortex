import triton
import triton.language as tl


@triton.jit
def gemm_one_k_tile(a, b, c, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    rows = tl.program_id(0)*BM+tl.arange(0, BM)
    cols = tl.program_id(1)*BN+tl.arange(0, BN)
    inner = tl.arange(0, BK)
    av = tl.load(a+rows[:, None]*K+inner[None, :],
                 (rows[:, None] < M) & (inner[None, :] < K), other=0)
    bv = tl.load(b+inner[:, None]*N+cols[None, :],
                 (inner[:, None] < K) & (cols[None, :] < N), other=0)
    result = tl.dot(av, bv, input_precision='ieee')
    tl.store(c+rows[:, None]*N+cols[None, :], result,
             (rows[:, None] < M) & (cols[None, :] < N))


@triton.jit
def gemm(a, b, c, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    rows = tl.program_id(0)*BM+tl.arange(0, BM)
    cols = tl.program_id(1)*BN+tl.arange(0, BN)
    inner = tl.arange(0, BK)
    accumulator = tl.full((BM, BN), 0, tl.float32)
    for block_k in range(tl.cdiv(K, BK)):
        kk = block_k*BK+inner
        av = tl.load(a+rows[:, None]*K+kk[None, :],
                     (rows[:, None] < M) & (kk[None, :] < K), other=0)
        bv = tl.load(b+kk[:, None]*N+cols[None, :],
                     (kk[:, None] < K) & (cols[None, :] < N), other=0)
        accumulator = tl.dot(av, bv, accumulator, input_precision='ieee')
    tl.store(c+rows[:, None]*N+cols[None, :], accumulator,
             (rows[:, None] < M) & (cols[None, :] < N))
