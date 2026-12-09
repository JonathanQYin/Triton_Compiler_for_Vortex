import triton
import triton.language as tl


@triton.jit
def exponential(x, y, count, BLOCK: tl.constexpr):
    offsets = tl.program_id(0)*BLOCK+tl.arange(0, BLOCK)
    value = tl.load(x+offsets, offsets < count, other=0)
    tl.store(y+offsets, tl.exp(value), offsets < count)


@triton.jit
def vector_add(x, y, output, count, BLOCK: tl.constexpr):
    offsets = tl.program_id(0)*BLOCK+tl.arange(0, BLOCK)
    mask = offsets < count
    a = tl.load(x+offsets, mask, other=0)
    b = tl.load(y+offsets, mask, other=0)
    tl.store(output+offsets, a+b, mask)


@triton.jit
def affine(x, output, count, BLOCK: tl.constexpr):
    offsets = tl.program_id(0)*BLOCK+tl.arange(0, BLOCK)
    values = tl.load(x+offsets, offsets < count, other=0)
    tl.store(output+offsets, values*1.5+2.0, offsets < count)


@triton.jit
def integer_add(x, y, output, count, BLOCK: tl.constexpr):
    offsets = tl.program_id(0)*BLOCK+tl.arange(0, BLOCK)
    a = tl.load(x+offsets, offsets < count, other=0)
    b = tl.load(y+offsets, offsets < count, other=0)
    tl.store(output+offsets, a+b, offsets < count)
