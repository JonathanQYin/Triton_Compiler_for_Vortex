import triton
import triton.language as tl


@triton.jit
def copy_kernel(x, y, count, BLOCK: tl.constexpr):
    offsets = tl.program_id(0)*BLOCK+tl.arange(0, BLOCK)
    values = tl.load(x+offsets, offsets < count, other=0)
    tl.store(y+offsets, values, offsets < count)


@triton.jit
def copy_grid(x, y, count, BLOCK: tl.constexpr):
    program = tl.program_id(0)+tl.num_programs(0)*(tl.program_id(1)+tl.num_programs(1)*tl.program_id(2))
    offsets = program*BLOCK+tl.arange(0, BLOCK)
    tl.store(y+offsets, tl.load(x+offsets, offsets < count, other=0), offsets < count)


@triton.jit
def copy_even_columns(x, y, M, N, BM: tl.constexpr, BN: tl.constexpr):
    rows = tl.program_id(0)*BM+tl.arange(0, BM)
    cols = tl.program_id(1)*BN+tl.arange(0, BN)
    bounds = (rows[:, None] < M) & (cols[None, :] < N)
    values = tl.load(x+rows[:, None]*N+cols[None, :],
                     bounds & (cols[None, :] % 2 == 0), other=0)
    tl.store(y+rows[:, None]*N+cols[None, :], values, bounds)
