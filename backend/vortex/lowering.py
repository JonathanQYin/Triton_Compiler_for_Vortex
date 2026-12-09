"""Lower the pinned TTIR text to cooperative SIMT C++, then use Vortex LLVM."""

from dataclasses import dataclass
import math
import re
from backend.vortex.affine import Poly, Address, Less, All, rectangular


@dataclass(frozen=True)
class Type:
    element: str
    shape: tuple = ()

    @staticmethod
    def parse(text):
        text = text.strip()
        if text.startswith('tensor<'):
            match = re.fullmatch(r'tensor<((?:\d+x)*)(.+)>', text)
            if not match:
                raise NotImplementedError(f'unsupported tensor type: {text}')
            dims = tuple(int(d) for d in match[1].split('x') if d)
            return Type(match[2], dims)
        return Type(text)

    @property
    def pointer(self):
        return self.element.startswith('!tt.ptr<')

    @property
    def pointee(self):
        if not self.pointer:
            raise TypeError(self.element)
        return self.element[len('!tt.ptr<'):-1].split(',')[0].strip()

    @property
    def ctype(self):
        if self.pointer:
            return Type(self.pointee).ctype+'*'
        mapping = dict(f16='_Float16', f32='float', i1='uint8_t', i8='int8_t',
                       i16='int16_t', i32='int32_t', i64='int64_t', index='int32_t')
        if self.element not in mapping:
            raise NotImplementedError(f'unsupported element type: {self.element}')
        return mapping[self.element]

    @property
    def size(self):
        return 4 if self.pointer else dict(f16=2, f32=4, i1=1, i8=1, i16=2, i32=4, i64=8, index=4)[self.element]


@dataclass
class LocalBuffer:
    offset: int
    type: Type
    depth: int
    free: bool = False
    carry: bool = False


@dataclass
class Value:
    type: Type
    expression: object
    typed: bool = False
    pattern: object = None
    layout: str = 'row_major'
    buffer: object = None
    pointwise: object = None
    global_load: object = None

    def at(self, indices):
        expression = self.expression(tuple(indices))
        if not self.typed and self.type.element.startswith('i') and not self.type.pointer:
            return f'static_cast<{self.type.ctype}>({expression})'
        return expression


def split_top(text, delimiter=','):
    result, start, depth = [], 0, 0
    for i, character in enumerate(text):
        if character in '<([{': depth += 1
        if character in '>)]}': depth -= 1
        if character == delimiter and depth == 0:
            result.append(text[start:i].strip()); start = i+1
    result.append(text[start:].strip())
    return result


class Lowerer:
    def __init__(self, text, num_warps=4, enable_wgmma=False, enable_dxa=False,
                 reuse_local_buffers=False, enable_fast_math=False, pack_dot_b=False,
                 num_stages=1, direct_b_views=False, relax_readonly_sync=False, wgmma_nrc=8,
                 promote_launch_args=False, direct_dot_a=False, reuse_pointwise_state=False,
                 repack_kmajor_b=False, inline_fp16_casts=False, specialize_exp_range=False,
                 stream_outer_a=False, pipeline_first_load_only=False, paired_b_loads=False,
                 direct_b_loads=False, paired_fp16_loads=False):
        self.text = text
        self.num_warps = num_warps
        self.values = {}
        self.lines = []
        self.local_bytes = 0
        self.metadata = {}
        self.enable_wgmma = enable_wgmma
        self.tensor_call_sites = 0
        self.enable_dxa = enable_dxa
        self.dxa_descriptors = []
        self.dxa_decisions = []
        self.uniform_symbols = {f'p{axis}': f'blockIdx.{axis}' for axis in 'xyz'}
        self.nonnegative_symbols = set(self.uniform_symbols)
        self.uses = {}
        self.reuse_local_buffers = reuse_local_buffers
        self.buffers = []
        self.loop_depth = 0
        self.enable_fast_math = enable_fast_math
        self.pack_dot_b = pack_dot_b
        self.num_stages = num_stages
        self.pipeline = None
        self.pipelined_loops = []
        self.direct_b_views = direct_b_views
        self.relax_readonly_sync = relax_readonly_sync
        self.wgmma_nrc = wgmma_nrc
        self.wgmma_formats = []
        self.promote_launch_args = promote_launch_args
        self.launch_ids = {}
        self.direct_dot_a = direct_dot_a
        self.direct_a_sites = 0
        self.direct_a_full_sites = 0
        self.readonly_loops = []
        self.reuse_pointwise_state = reuse_pointwise_state
        self.cached_pointwise_values = 0
        self.reused_pointwise_buffers = 0
        self.elided_loop_yields = 0
        self.repacked_b_tiles = 0
        self.enable_b_repack = repack_kmajor_b
        self.inline_fp16_casts = inline_fp16_casts
        self.inline_fp16_sites = 0
        self.specialize_exp_range = specialize_exp_range
        self.specialized_exp_sites = 0
        self.stream_outer_a = stream_outer_a
        self.pipeline_first_load_only = pipeline_first_load_only
        self.outer_a_region_safe = False
        self.streamed_outer_a_sites = 0
        self.paired_b_loads = paired_b_loads
        self.paired_b_sites = 0
        self.direct_b_loads = direct_b_loads
        self.direct_b_load_sites = 0
        self.paired_fp16_loads = paired_fp16_loads
        self.paired_fp16_sites = 0
        self.memory_ops_left = 0
        self.store_barriers = 0

    @staticmethod
    def symbol(name):
        return 'v_'+name.lstrip('%').replace('#', '_').replace(':', '_')

    def emit(self, line):
        self.lines.append('  '+line)

    @staticmethod
    def flat_index(indices, shape):
        if not shape: return '0'
        terms = [f'({index})*{math.prod(shape[i+1:])}' for i, index in enumerate(indices)]
        return '('+'+'.join(terms)+')'

    @staticmethod
    def coordinates(index, shape):
        return tuple(f'(({index})/{math.prod(shape[i+1:])}%{extent})' for i, extent in enumerate(shape))

    def allocate(self, name, ty):
        size = math.prod(ty.shape)*ty.size
        buffer = next((block for block in self.buffers
                       if self.reuse_local_buffers and block.free
                       and math.prod(block.type.shape)*block.type.size == size), None)
        if buffer is None:
            self.local_bytes = (self.local_bytes+15)//16*16
            buffer = LocalBuffer(self.local_bytes, ty, self.loop_depth)
            self.buffers.append(buffer)
            self.local_bytes += size
        else:
            buffer.type, buffer.depth, buffer.free = ty, self.loop_depth, False
        if self.local_bytes > 16384:
            raise NotImplementedError(f'tile needs {self.local_bytes} bytes of local memory')
        symbol = self.symbol(name)
        self.emit(f'auto {symbol} = reinterpret_cast<{ty.ctype}*>(smem+{buffer.offset});')
        return Value(ty, lambda indices: f'{symbol}[{self.flat_index(indices, ty.shape)}]',
                     typed=True, buffer=buffer)

    def release_dot_inputs(self, names, values):
        # Only dot-only inputs created inside this loop can be recycled. An
        # outer Q tile is still needed on the next iteration, even at last use.
        if not self.reuse_local_buffers: return
        for name, value in zip(names, values):
            block = value.buffer
            uses = self.uses.get(name, [])
            if (block is not None and not block.carry and block.depth == self.loop_depth
                    and len(uses) == 1 and uses[0][0] == 'tt.dot'):
                block.free = True

    def dot_result(self, name, c):
        block = c.pointwise
        if (self.reuse_local_buffers and block is not None and block.carry
                and block.type == c.type):
            symbol = self.symbol(name)
            self.emit(f'auto {symbol} = reinterpret_cast<{c.type.ctype}*>(smem+{block.offset});')
            return Value(c.type, lambda indices: f'{symbol}[{self.flat_index(indices,c.type.shape)}]',
                         typed=True, buffer=block)
        return self.allocate(name, c.type)

    def materialize(self, name, ty, expression, unroll_copy=False):
        if not ty.shape:
            symbol = self.symbol(name)
            self.emit(f'{ty.ctype} {symbol} = {expression(())};')
            return Value(ty, lambda indices: symbol, typed=True)
        value = self.allocate(name, ty)
        coords = self.coordinates('i', ty.shape)
        if self.promote_launch_args and unroll_copy and math.prod(ty.shape) >= 16*self.num_warps:
            self.emit('#pragma clang loop unroll_count(4)')
        self.emit(f'for (uint32_t i=tid; i<{math.prod(ty.shape)}; i+=nt) {{')
        self.emit(f'  {value.at(coords)} = {expression(coords)};')
        self.emit('}')
        self.emit('__syncthreads();')
        return value

    def paired_load(self, name, ty, args, expression, layout='row_major'):
        if (not self.paired_fp16_loads or ty.element != 'f16' or len(ty.shape) != 2
                or ty.shape[1] % 2):
            return None
        guard = self.global_a_full_predicate(Value(ty, expression, global_load=tuple(args)))
        if guard is None:
            return None
        value = self.allocate(name, ty)
        symbol = self.symbol(name)
        if layout == 'k_major':
            value.expression = lambda indices: f'{symbol}[{self.flat_index(indices[::-1], ty.shape[::-1])}]'
            value.layout = layout
        first = self.coordinates('2*i', ty.shape)
        second = first[:-1]+(f'({first[-1]}+1)',)
        self.emit(f'if ({guard}) {{')
        self.emit('#pragma clang loop unroll_count(4)')
        self.emit(f'for (uint32_t i=tid; i<{math.prod(ty.shape)//2}; i+=nt) {{')
        self.emit('  uint32_t bits;')
        self.emit(f'  __builtin_memcpy(&bits,__builtin_assume_aligned({args[0].at(first)},4),4);')
        if layout == 'row_major':
            self.emit(f'  __builtin_memcpy(__builtin_assume_aligned(&{symbol}[2*i],4),&bits,4);')
        else:
            self.emit('  uint16_t lo=uint16_t(bits), hi=uint16_t(bits>>16);')
            self.emit(f'  __builtin_memcpy(&{value.at(first)},&lo,2);')
            self.emit(f'  __builtin_memcpy(&{value.at(second)},&hi,2);')
        self.emit('}')
        self.emit('} else {')
        if self.promote_launch_args:
            self.emit('#pragma clang loop unroll_count(4)')
        self.emit(f'for (uint32_t i=tid; i<{math.prod(ty.shape)}; i+=nt) {{')
        indices = self.coordinates('i', ty.shape)
        self.emit(f'  {value.at(indices)} = {expression(indices)};')
        self.emit('}')
        self.emit('}')
        self.emit('__syncthreads();')
        self.paired_fp16_sites += 1
        return value

    @staticmethod
    def constant(text, ty):
        match = re.search(r'\barith.constant (.+?) : ', text)
        if not match: raise ValueError(text)
        value = match[1]
        if value.startswith('dense<'):
            value = value[len('dense<'):-1]
        if value in {'true', 'false'}: return '1' if value == 'true' else '0'
        if value.startswith('['):
            raise NotImplementedError('non-splat dense constant')
        if ty.element == 'f32' and value.startswith('0x'):
            return f'float_bits({value}u)'
        if ty.element == 'f16' and value.startswith('0xH'):
            return f'half_bits(0x{value[3:]}u)'
        return value+'f' if ty.element == 'f32' and ('.' in value or 'e' in value.lower()) else value

    def cache_row_value(self, name, value, operands, args):
        ty = value.type
        if (not self.reuse_pointwise_state or ty.element != 'f32' or len(ty.shape) != 1
                or len(self.uses.get(name, [])) < 2):
            return value
        destination = None
        if self.reuse_local_buffers:
            for operand, arg in zip(operands, args):
                block = arg.buffer
                if (arg.typed and arg.type == ty and block is not None
                        and block.type == ty and not block.carry and not block.free
                        and block.depth == self.loop_depth and len(self.uses.get(operand, [])) == 1):
                    destination = arg
                    self.reused_pointwise_buffers += 1
                    break
        if destination is None:
            size = math.prod(ty.shape)*ty.size
            reusable = self.reuse_local_buffers and any(
                block.free and math.prod(block.type.shape)*block.type.size == size for block in self.buffers)
            if not reusable and (self.local_bytes+15)//16*16+size > 16384:
                return value
            destination = self.allocate(name, ty)
        coords = self.coordinates('i', ty.shape)
        self.emit(f'for (uint32_t i=tid; i<{math.prod(ty.shape)}; i+=nt) {{')
        self.emit(f'  {destination.at(coords)} = {value.at(coords)};')
        self.emit('}')
        self.emit('__syncthreads();')
        self.cached_pointwise_values += 1
        return destination

    def operation(self, text):
        name = None
        if text.startswith('%'):
            name, text = text.split(' = ', 1)
        opcode = text.split(' ', 1)[0]
        if opcode in {'tt.load', 'tt.store', 'tt.dot'}:
            self.memory_ops_left -= 1
        operands = re.findall(r'%[A-Za-z0-9_]+(?:#\d+)?', text)
        args = [self.values[operand] for operand in operands]
        result = None
        if opcode == 'arith.constant':
            ty = Type.parse(text.rsplit(' : ', 1)[1])
            constant = self.constant(text, ty)
            result = Value(ty, lambda indices, c=constant: c)
        elif opcode in {'tt.get_program_id', 'tt.get_num_programs'}:
            axis = re.search(r'tt.get_(?:program_id|num_programs) ([xyz])', text)[1]
            source = 'blockIdx' if opcode == 'tt.get_program_id' else 'gridDim'
            expression = self.launch_ids.get((source, axis), f'uint32_t({source}.{axis})')
            result = Value(Type('i32'), lambda indices, e=expression: e)
        elif opcode == 'tt.make_range':
            start = int(re.search(r'start = (-?\d+)', text)[1])
            ty = Type.parse(text.rsplit(' : ', 1)[1])
            result = Value(ty, lambda indices, s=start: f'({indices[0]}+{s})')
        elif opcode in {'tt.splat', 'tt.broadcast', 'tt.expand_dims', 'tt.trans'}:
            ty = Type.parse(text.rsplit(' -> ', 1)[1])
            source = args[0]
            if opcode == 'tt.splat':
                result = Value(ty, lambda indices: source.at(()))
            elif opcode == 'tt.expand_dims':
                axis = int(re.search(r'axis = (\d+)', text)[1])
                result = Value(ty, lambda indices: source.at(indices[:axis]+indices[axis+1:]))
            elif opcode == 'tt.broadcast':
                result = Value(ty, lambda indices: source.at(tuple('0' if d == 1 else i for d, i in zip(source.type.shape, indices))))
            else:
                order = tuple(map(int, re.search(r'order = array<i32: ([^>]+)>', text)[1].split(',')))
                result = Value(ty, lambda indices: source.at(tuple(indices[order.index(i)] for i in range(len(order)))))
                if (self.direct_b_views and order == (1, 0) and source.typed
                        and source.layout == 'row_major'
                        and self.uses.get(operands[0]) == [('tt.trans', 0)]):
                    # Releasing the view after dot must not free a source that
                    # still has another observer. Such views keep the copy path.
                    result.typed, result.buffer, result.layout = True, source.buffer, 'k_major'
        elif opcode == 'tt.addptr':
            result = Value(args[0].type, lambda indices: f'({args[0].at(indices)}+{args[1].at(indices)})')
        elif opcode == 'tt.load':
            pointer = args[0]
            ty = Type(pointer.type.pointee, pointer.type.shape)
            outer_a = (self.stream_outer_a and self.outer_a_region_safe and self.loop_depth == 0
                       and self.enable_wgmma and ty.element == 'f16' and len(ty.shape) == 2
                       and self.uses.get(name) == [('tt.dot', 0)])
            expression = lambda indices: (
                f'({args[1].at(indices)} ? *({pointer.at(indices)}) : {args[2].at(indices) if len(args)>2 else "0"})'
                if len(args)>1 else f'*({pointer.at(indices)})')
            if outer_a:
                result = Value(ty, expression, global_load=tuple(args))
                self.streamed_outer_a_sites += 1
            else:
                result = self.dxa_load(name, ty, args) if self.enable_dxa else None
            if result is None:
                if (self.direct_dot_a and self.enable_wgmma and not self.enable_dxa
                        and ty.element == 'f16' and len(ty.shape) == 2
                        and self.readonly_loops and self.readonly_loops[-1]
                        and self.uses.get(name) == [('tt.dot', 0)]):
                    result = Value(ty, expression, global_load=tuple(args))
                elif (self.direct_b_loads and self.enable_wgmma and ty.element == 'f16'
                      and len(ty.shape) == 2 and ty.shape[1] > 8 and ty.shape[1] % 8 == 0
                      and self.uses.get(name) == [('tt.dot', 1)]):
                    result = self.paired_load(name, ty, args, expression, layout='k_major')
                    if result is None:
                        result = self.allocate(name, ty)
                        symbol = self.symbol(name)
                        result.expression = lambda indices: f'{symbol}[{self.flat_index(indices[::-1], ty.shape[::-1])}]'
                        result.layout = 'k_major'
                        if self.promote_launch_args:
                            self.emit('#pragma clang loop unroll_count(4)')
                        self.emit(f'for (uint32_t i=tid; i<{math.prod(ty.shape)}; i+=nt) {{')
                        indices = self.coordinates('i', ty.shape)
                        self.emit(f'  {result.at(indices)} = {expression(indices)};')
                        self.emit('}')
                        self.emit('__syncthreads();')
                    self.direct_b_load_sites += 1
                elif (self.pack_dot_b and self.enable_wgmma and ty.element == 'f16'
                        and len(ty.shape) == 2 and ty.shape[1] == 8
                        and self.uses.get(name) == [('tt.dot', 1)]):
                    result = self.allocate(name, ty)
                    symbol = self.symbol(name)
                    pair_guard = (self.global_a_full_predicate(Value(ty, expression, global_load=tuple(args)))
                                  if self.paired_b_loads else None)
                    if pair_guard:
                        self.paired_b_sites += 1
                        self.emit(f'if ({pair_guard}) {{')
                        self.emit('#pragma clang loop unroll_count(4)')
                        self.emit(f'for (uint32_t i=tid; i<{math.prod(ty.shape)//2}; i+=nt) {{')
                        address = pointer.at(('(i/4)', '(2*(i%4))'))
                        # memcpy gives the integer read no incompatible pointer alias type.
                        self.emit('  uint32_t bits;')
                        self.emit(f'  __builtin_memcpy(&bits,__builtin_assume_aligned({address},4),4);')
                        self.emit(f'  auto raw = reinterpret_cast<uint16_t*>({symbol});')
                        self.emit('  raw[PackedTcu::b_blockmajor_idx(i/4,2*(i%4))] = uint16_t(bits);')
                        self.emit('  raw[PackedTcu::b_blockmajor_idx(i/4,2*(i%4)+1)] = uint16_t(bits>>16);')
                        self.emit('}')
                        self.emit('} else {')
                    if self.promote_launch_args and math.prod(ty.shape) >= 16*self.num_warps:
                        self.emit('#pragma clang loop unroll_count(4)')
                    self.emit(f'for (uint32_t i=tid; i<{math.prod(ty.shape)}; i+=nt) {{')
                    self.emit(f'  {symbol}[PackedTcu::b_blockmajor_idx(i/8,i%8)] = {expression(self.coordinates("i",ty.shape))};')
                    self.emit('}')
                    if pair_guard:
                        self.emit('}')
                    self.emit('__syncthreads();')
                    result.layout = 'block_major'
                else:
                    result = self.paired_load(name, ty, args, expression)
                    if result is None:
                        result = self.materialize(name, ty, expression, unroll_copy=True)
        elif opcode == 'tt.store':
            pointer, data = args[:2]
            coords = self.coordinates('i', pointer.type.shape)
            count = math.prod(pointer.type.shape)
            self.emit(f'for (uint32_t i=tid; i<{count}; i+=nt) {{')
            predicate = args[2].at(coords) if len(args)>2 else 'true'
            self.emit(f'  if ({predicate}) *({pointer.at(coords)}) = {data.at(coords)};')
            self.emit('}')
            # Element i belongs to thread i%nt, so a later load, dot or store with a
            # different element mapping may touch an address owned here by another
            # warp. Only the last global access of the kernel can skip the barrier.
            if self.loop_depth or self.memory_ops_left:
                self.emit('__syncthreads();')
                self.store_barriers += 1
        elif opcode in {'arith.addi', 'arith.subi', 'arith.muli', 'arith.addf', 'arith.subf', 'arith.mulf', 'arith.divf', 'arith.andi', 'arith.ori', 'arith.xori', 'arith.divsi', 'arith.remsi'}:
            symbol = {'addi': '+', 'subi': '-', 'muli': '*', 'addf': '+', 'subf': '-', 'mulf': '*', 'divf': '/',
                      'andi': '&', 'ori': '|', 'xori': '^', 'divsi': '/', 'remsi': '%'}[opcode.split('.')[1]]
            ty = args[0].type
            if opcode in {'arith.addi', 'arith.subi', 'arith.muli'}:
                unsigned = 'uint64_t' if ty.size == 8 else 'uint32_t'
                result = Value(ty, lambda indices: f'({unsigned}({args[0].at(indices)}) {symbol} {unsigned}({args[1].at(indices)}))')
            else:
                result = Value(ty, lambda indices: f'({args[0].at(indices)} {symbol} {args[1].at(indices)})')
        elif opcode in {'arith.cmpi', 'arith.cmpf'}:
            predicate = text.split(' ', 2)[1].rstrip(',')
            symbol = {'slt': '<', 'sle': '<=', 'sgt': '>', 'sge': '>=', 'eq': '==', 'ne': '!=',
                      'olt': '<', 'ole': '<=', 'ogt': '>', 'oge': '>=', 'oeq': '==', 'one': '!='}.get(predicate)
            if symbol is None: raise NotImplementedError(predicate)
            if opcode == 'arith.cmpf' and predicate == 'one':
                result = Value(Type('i1', args[0].type.shape), lambda indices:
                    f'(!__builtin_isnan({args[0].at(indices)}) && !__builtin_isnan({args[1].at(indices)}) && ({args[0].at(indices)} != {args[1].at(indices)}))')
            else:
                result = Value(Type('i1', args[0].type.shape), lambda indices: f'({args[0].at(indices)} {symbol} {args[1].at(indices)})')
        elif opcode in {'arith.extsi', 'arith.extui', 'arith.trunci', 'arith.sitofp', 'arith.uitofp', 'arith.fptosi', 'arith.extf', 'arith.truncf', 'arith.index_cast'}:
            ty = Type.parse(text.rsplit(' to ', 1)[1])
            if self.inline_fp16_casts and opcode == 'arith.truncf' and ty.element == 'f16' and args[0].type.element == 'f32':
                result = Value(ty, lambda indices: f'vortex_half_rne({args[0].at(indices)})')
                self.inline_fp16_sites += 1
            elif opcode in {'arith.extui', 'arith.uitofp'}:
                unsigned = f'uint{args[0].type.size*8}_t'
                result = Value(ty, lambda indices: f'static_cast<{ty.ctype}>({unsigned}({args[0].at(indices)}))')
            else:
                result = Value(ty, lambda indices: f'static_cast<{ty.ctype}>({args[0].at(indices)})')
        elif opcode == 'arith.select':
            result = Value(args[1].type, lambda indices: f'({args[0].at(indices)} ? {args[1].at(indices)} : {args[2].at(indices)})')
        elif opcode in {'arith.maxnumf', 'arith.minnumf'}:
            function = 'fmaxf' if opcode == 'arith.maxnumf' else 'fminf'
            result = Value(args[0].type, lambda indices:
                           f'{function}({args[0].at(indices)},{args[1].at(indices)})')
            if opcode == 'arith.maxnumf':
                result = self.cache_row_value(name, result, operands, args)
        elif opcode in {'arith.minsi', 'arith.maxsi'}:
            relation = '<' if opcode == 'arith.minsi' else '>'
            result = Value(args[0].type, lambda indices:
                f'({args[0].at(indices)} {relation} {args[1].at(indices)} ? {args[0].at(indices)} : {args[1].at(indices)})')
        elif opcode in {'math.exp', 'math.exp2'}:
            function = 'expf' if opcode == 'math.exp' else 'exp2f'
            if opcode == 'math.exp' and self.enable_fast_math: function = 'vortex_exp'
            if opcode == 'math.exp' and self.enable_fast_math and self.specialize_exp_range:
                function = 'vortex_exp_nonpositive'
                self.specialized_exp_sites += 1
            # libm is expensive on RV32; consumers must share each exponential.
            result = self.materialize(name, args[0].type,
                                      lambda indices: f'{function}({args[0].at(indices)})')
        elif opcode == 'tt.dot':
            a, b, c = args[:3]
            m, k = a.type.shape
            k2, n = b.type.shape
            if k != k2: raise ValueError('dot K dimensions disagree')
            if self.enable_wgmma:
                result = self.tensor_dot(name, a, b, c, self.uses.get(operands[1]) == [('tt.dot', 1)])
            else:
                result = self.dot_result(name, c)
                self.emit(f'for (uint32_t i=tid; i<{m*n}; i+=nt) {{')
                indices = (f'(i/{n})', f'(i%{n})')
                self.emit(f'  float acc = {c.at(indices)};')
                self.emit(f'  for (uint32_t k=0; k<{k2}; ++k)')
                self.emit(f'    acc += float({a.at((indices[0], "k"))}) * float({b.at(("k", indices[1]))});')
                self.emit(f'  {result.at(indices)} = acc;')
                self.emit('}')
                self.emit('__syncthreads();')
            self.release_dot_inputs(operands[:2], [a, b])
        elif opcode == 'tt.return':
            self.emit('return;')
        else:
            raise NotImplementedError(f'unsupported TTIR operation: {text}')
        if result is not None:
            if (self.reuse_local_buffers and opcode in {'arith.addf', 'arith.subf', 'arith.mulf', 'arith.divf'}
                    and len(self.uses.get(name, [])) == 1):
                candidates = [arg.pointwise for arg in args
                              if arg.type == result.type and arg.pointwise is not None]
                if len(candidates) == 1: result.pointwise = candidates[0]
            self.attach_pattern(opcode, text, args, result)
            self.values[name] = result

    def attach_pattern(self, opcode, text, args, result):
        if opcode == 'arith.constant':
            raw = result.expression(()).rstrip('f')
            if re.fullmatch(r'-?\d+', raw):
                result.pattern = lambda indices, n=int(raw): Poly.constant(n)
            elif re.fullmatch(r'[-+0-9.eE]+', raw) and float(raw) == 0:
                result.pattern = lambda indices: Poly.constant(0)
        elif opcode == 'tt.get_program_id':
            axis = re.search(r'tt.get_program_id ([xyz])', text)[1]
            result.pattern = lambda indices, a=axis: Poly.variable('p'+a)
        elif opcode == 'tt.make_range':
            start = int(re.search(r'start = (-?\d+)', text)[1])
            result.pattern = lambda indices, s=start: indices[0]+s
        elif args and all(arg.pattern is not None for arg in args):
            source = args[0]
            if opcode == 'tt.splat':
                result.pattern = lambda indices: source.pattern(())
            elif opcode == 'tt.expand_dims':
                axis = int(re.search(r'axis = (\d+)', text)[1])
                result.pattern = lambda indices: source.pattern(indices[:axis]+indices[axis+1:])
            elif opcode == 'tt.broadcast':
                result.pattern = lambda indices: source.pattern(tuple(Poly.constant(0) if d == 1 else i for d, i in zip(source.type.shape, indices)))
            elif opcode == 'tt.addptr':
                def pointer_pattern(indices):
                    base, offset = args[0].pattern(indices), args[1].pattern(indices)
                    return Address(base.argument, base.offset+offset)
                result.pattern = pointer_pattern
            elif opcode in {'arith.addi', 'arith.subi', 'arith.muli'}:
                def arithmetic(indices):
                    left, right = args[0].pattern(indices), args[1].pattern(indices)
                    return left+right if opcode == 'arith.addi' else left-right if opcode == 'arith.subi' else left*right
                result.pattern = arithmetic
            elif opcode == 'arith.cmpi' and text.startswith('arith.cmpi slt,'):
                result.pattern = lambda indices: Less(args[0].pattern(indices), args[1].pattern(indices))
            elif opcode == 'arith.andi':
                result.pattern = lambda indices: All(args[0].pattern(indices), args[1].pattern(indices))
            elif opcode in {'arith.extsi', 'arith.trunci', 'arith.index_cast'}:
                result.pattern = source.pattern

    def dxa_load(self, name, ty, args):
        decision = dict(result=name, eligible=False)
        self.dxa_decisions.append(decision)
        try:
            if ty.element != 'f16' or len(ty.shape) != 2 or len(args) != 3:
                raise ValueError('requires a masked rank-two FP16 load with zero fill')
            if any(arg.pattern is None for arg in args): raise ValueError('address/mask/fill has no affine proof')
            coordinates = (Poly.variable('r'), Poly.variable('c'))
            if args[2].pattern(coordinates) != Poly.constant(0): raise ValueError('nonzero padding')
            proof = rectangular(args[0].pattern(coordinates), args[1].pattern(coordinates))
            row, column = proof.pop('row_origin'), proof.pop('column_origin')
            if any(atom not in self.nonnegative_symbols
                   for poly in [row, column] for term in poly.terms for atom in term):
                raise ValueError('tile origin is not proven nonnegative')
            row_cpp, column_cpp = row.cpp(self.uniform_symbols), column.cpp(self.uniform_symbols)
        except (ValueError, TypeError, KeyError, AttributeError) as error:
            decision['reason'] = str(error)
            return None
        slot = len(self.dxa_descriptors)
        if slot >= 16: raise NotImplementedError('DXA descriptor slots exhausted')
        block_major = self.uses.get(name) == [('tt.dot', 1)] and ty.shape[1] == 8
        k_major = (self.direct_b_views and self.uses.get(name) == [('tt.dot', 1)]
                   and ty.shape[1] > 8 and ty.shape[1] % 8 == 0)
        descriptor = dict(slot=slot, **proof, tile=list(ty.shape), element_bytes=2,
                          layout='k_major' if k_major else ('block_major' if block_major else 'row_major'),
                          row_coordinate=row_cpp, column_coordinate=column_cpp)
        self.dxa_descriptors.append(descriptor)
        decision.update(eligible=True, slot=slot, layout=descriptor['layout'])
        def local_index(indices):
            if k_major:
                return self.flat_index(indices[::-1], ty.shape[::-1])
            return self.flat_index(indices, ty.shape)
        if self.pipeline is not None and (not self.pipeline_first_load_only or not self.pipeline['loads']):
            # A pending next-iteration DMA must never share storage with current
            # intermediates, even when the current dot was its final SSA use.
            backing = self.allocate(name, Type(ty.element, (2, *ty.shape)))
            backing.buffer.carry = True
            symbol = self.symbol(name)
            context = self.pipeline
            bank = f'((({context["index"]}-{context["lower"]})/{context["step"]})&1)'
            value = Value(ty, lambda indices: f'{symbol}[{bank}*{math.prod(ty.shape)}+{local_index(indices)}]',
                          typed=True, buffer=backing.buffer)
            context['loads'].append(dict(slot=slot, offset=backing.buffer.offset,
                                         elements=math.prod(ty.shape), row=row_cpp,
                                         column=column_cpp, buffer=backing.buffer))
            value.layout = descriptor['layout']
            return value
        value = self.allocate(name, ty)
        if k_major:
            symbol = self.symbol(name)
            value.expression = lambda indices: f'{symbol}[{local_index(indices)}]'
        value.layout = descriptor['layout']
        self.emit('{')
        barrier_id = 2 if self.pipeline is not None and self.pipeline_first_load_only else 1
        self.emit(f'vortex::barrier ready({barrier_id});')
        self.emit('if (get_sub_group_id()==0) {')
        self.emit('  ready.expect_tx(1);')
        self.emit(f'  vx_dxa_issue_2d_wg({slot},ready.id(),&{value.at(("0", "0"))},{column_cpp},{row_cpp});')
        self.emit('}')
        self.emit('ready.arrive_and_wait();')
        self.emit('}')
        return value

    def global_a_full_predicate(self, a):
        pointer, *rest = a.global_load
        if not rest or pointer.pattern is None or rest[0].pattern is None:
            return None
        try:
            coords = Poly.variable('r'), Poly.variable('c')
            proof = rectangular(pointer.pattern(coords), rest[0].pattern(coords))
            origins = [proof['row_origin'], proof['column_origin']]
            # Widen only linear nonnegative origins; keep wrapped indices on the fallback.
            for origin in origins:
                if (sum(origin.terms.values()) > 0x7fffffff
                        or any(v < 0 or len(term) > 1
                               or any(atom not in self.nonnegative_symbols for atom in term)
                               for term, v in origin.terms.items())):
                    return None
            def wide(poly):
                terms = ['*'.join([f'{v}ull']+[f'uint64_t({self.uniform_symbols[a]})' for a in term])
                         for term, v in sorted(poly.terms.items())]
                return '('+('+'.join(terms) or '0ull')+')'
            def extent(spec):
                return str(spec['constant']) if 'constant' in spec else self.uniform_symbols[f'a{spec["argument"]}']
            height, width = extent(proof['height']), extent(proof['width'])
            m, k = a.type.shape
            base = pointer.at(('0', '0'))
            return (f'(int64_t({height})>=0 && int64_t({width})>=0 && '
                    f'{wide(origins[0])}+{m}ull<=2147483647ull && '
                    f'{wide(origins[1])}+{k}ull<=2147483647ull && '
                    f'{wide(origins[0])}+{m}ull<=uint64_t({height}) && '
                    f'{wide(origins[1])}+{k}ull<=uint64_t({width}) && '
                    f'(uint64_t({width})&1ull)==0 && (uintptr_t({base})&3u)==0)')
        except (ValueError, TypeError, KeyError, AttributeError):
            return None

    def global_a_fragment(self, a, unmasked=False):
        pointer, *rest = a.global_load
        mask = rest[0] if rest else None
        contiguous = False
        try:
            address = pointer.pattern((Poly.variable('r'), Poly.variable('c')))
            contiguous = isinstance(address, Address) and address.offset.coefficient('c') == Poly.constant(1)
        except (ValueError, TypeError, KeyError, AttributeError):
            pass
        row = '(mi+warp*4+(r/Tcu::a_reg_k_steps)*Tcu::tcM+lane/Tcu::tcK)'
        col = '(ki+(r%Tcu::a_reg_k_steps)*Tcu::tcK*Tcu::i_ratio+(lane%Tcu::tcK)*Tcu::i_ratio)'
        first, second = (row, col), (row, f'({col}+1)')
        packed = f'float_bits(uint32_t(half_word({a.at(first)})) | (uint32_t(half_word({a.at(second)}))<<16))'
        self.emit('static_assert(Tcu::i_ratio==2, "direct A requires FP16 packing");')
        self.emit('#pragma unroll')
        self.emit('for (uint32_t r=0; r<Tcu::fragment_a::NR; ++r) {')
        if unmasked:
            self.emit(f'  fragment.data[r] = *reinterpret_cast<const float*>({pointer.at(first)});')
        elif contiguous:
            predicate = f'({mask.at(first)}) && ({mask.at(second)})' if mask else 'true'
            address = pointer.at(first)
            # Short-circuit the masks before forming a possibly invalid pointer.
            self.emit(f'  if ({predicate} && ((uintptr_t({address})&3u)==0))')
            self.emit(f'    fragment.data[r] = *reinterpret_cast<const float*>({address});')
            self.emit(f'  else fragment.data[r] = {packed};')
        else:
            self.emit(f'  fragment.data[r] = {packed};')
        self.emit('}')

    def tensor_k_loop(self, a, b, k, nrc, direct_b, unmasked_a=False):
        self.emit(f'for (uint32_t ki=0; ki<{k}; ki+=8) {{')
        if not direct_b:
            self.emit(f'for (uint32_t j=tid; j<{8*nrc}; j+=nt) {{')
            self.emit(f'  bp[Tcu::b_blockmajor_idx(j/{nrc},j%{nrc})] = *reinterpret_cast<const uint16_t*>(&{b.at((f"(ki+j/{nrc})", f"(ni+j%{nrc})"))});')
            self.emit('}')
            self.emit('__syncthreads();')
        self.emit('Tcu::fragment_a fragment;')
        if a.global_load is not None:
            self.global_a_fragment(a, unmasked_a)
        else:
            self.emit(f'Tcu::load_matrix_sync(fragment, &{a.at(("(mi+warp*4)", "ki"))}, {k});')
        if b.layout == 'k_major':
            self.emit(f'auto descriptor = vortex::tensor::vx_make_smem_desc(&{b.at(("ki", "ni"))},{k*2});')
        else:
            self.emit('auto descriptor = vortex::tensor::vx_make_smem_desc('+('bp+ki*8' if direct_b else 'bp')+',0);')
        self.emit('Tcu::wgmma_sync(accumulator,fragment,descriptor,accumulator);')
        # The pinned K-major refill key omits the live descriptor address.
        if not (self.relax_readonly_sync and b.layout == 'block_major' and direct_b):
            self.emit('__syncthreads();')
        self.emit('}')

    def repack_kmajor_b(self, b, k):
        base = b.at(('0', '0'))
        self.emit(f'vortex_pack_b<Tcu,{k},{self.num_warps}>(&{base},tid);')
        self.repacked_b_tiles += 1
        return Value(b.type, lambda indices: f'(&{base})[Tcu::b_blockmajor_idx({indices[0]},{indices[1]})]',
                     typed=True, layout='block_major', buffer=b.buffer)

    def tensor_dot(self, name, a, b, c, b_single_use=False):
        m, k = a.type.shape
        _, n = b.type.shape
        if (self.num_warps != 4 or m % 16 or n % 8 or k % 8
                or a.type.element != 'f16' or b.type.element != 'f16' or c.type.element != 'f32'):
            raise NotImplementedError('WGMMA requires four warps, FP16/FP32 and M%16=N%8=K%8=0')
        temporaries = []
        direct_a = a.global_load is not None
        if not a.typed and not direct_a:
            a = self.materialize(name+'_a', a.type, a.at)
            temporaries.append(a)
        if not b.typed:
            b = self.materialize(name+'_b', b.type, b.at)
            temporaries.append(b)
        result = self.dot_result(name, c)
        nrc = 16 if self.wgmma_nrc == 16 and n % 16 == 0 else 8
        direct_b = b.layout == 'k_major' or (b.layout == 'block_major' and n == 8)
        staging = b if direct_b else self.allocate(name+'_bstage', Type('f16', (8, nrc)))
        self.tensor_call_sites += 1
        self.wgmma_formats.append(dict(nrc=nrc, uops_per_warp_instruction=2*nrc))
        self.emit('{')
        self.emit(f'using Tcu = vortex::tensor::wgmma_context<4, vortex::tensor::fp16, vortex::tensor::fp32, false, {nrc}>;')
        if (self.enable_b_repack and b_single_use and b.layout == 'k_major'
                and n == 8 and 8 <= k <= 128 and k & (k-1) == 0
                and b.buffer is not None and not b.buffer.carry and not b.buffer.free
                and b.buffer.depth == self.loop_depth):
            b = self.repack_kmajor_b(b, k)
        row, col = '(mi+warp*4+lane/2+(r%2)*2)', '(ni+lane%2+(r/2)*2)'
        initial = c.at((row, col))
        full_a = self.global_a_full_predicate(a) if direct_a else None
        if direct_a:
            self.direct_a_sites += 1
        if full_a:
            self.emit(f'const bool full_a = {full_a};')
            self.direct_a_full_sites += 1
        self.emit('const uint32_t warp=tid/4;')
        if 'lane' in initial or direct_a: self.emit('const uint32_t lane=vx_thread_id();')
        if b.layout != 'k_major':
            self.emit(f'auto bp = reinterpret_cast<uint16_t*>(&{staging.at(("0", "0"))});')
        self.emit(f'for (uint32_t mi=0; mi<{m}; mi+=16) {{')
        self.emit(f'for (uint32_t ni=0; ni<{n}; ni+={nrc}) {{')
        self.emit('Tcu::fragment_acc accumulator;')
        self.emit('#pragma unroll')
        self.emit(f'for (uint32_t r=0; r<{nrc}; ++r) {{')
        self.emit(f'  accumulator.data[r] = {initial};')
        self.emit('}')
        if full_a:
            self.emit('if (full_a) {')
            self.tensor_k_loop(a, b, k, nrc, direct_b, unmasked_a=True)
            self.emit('} else {')
        self.tensor_k_loop(a, b, k, nrc, direct_b)
        if full_a:
            self.emit('}')
        self.emit(f'Tcu::store_matrix_sync(&{result.at(("(mi+warp*4)", "ni"))},accumulator,{n});')
        self.emit('}}')
        self.emit('}')
        self.emit('__syncthreads();')
        if self.reuse_local_buffers:
            for temporary in temporaries+([] if direct_b else [staging]):
                temporary.buffer.free = True
        return result

    def copy_value(self, destination, source):
        if destination.type.shape:
            shape = destination.type.shape
            indices = self.coordinates('i', shape)
            self.emit(f'for (uint32_t i=tid; i<{math.prod(shape)}; i+=nt) {{')
            self.emit(f'  {destination.at(indices)} = {source.at(indices)};')
            self.emit('}')
            self.emit('__syncthreads();')
        else:
            self.emit(f'{destination.at(())} = {source.at(())};')

    def lower_for(self, header, body):
        if self.num_stages == 2 and (any('scf.for ' in line for line in body)
                                    or any(line.startswith('tt.store ') for line in body)):
            raise NotImplementedError('staged loops cannot contain nested loops or global stores')
        result_name, loop = header.split(' = scf.for ', 1)
        match = re.match(r'(%\w+) = (%\w+) to (%\w+) step (%\w+)', loop)
        if not match: raise NotImplementedError(header)
        induction, lower, upper, step = match.groups()
        step_value = self.values[step].expression(())
        if not re.fullmatch(r'\d+', step_value) or int(step_value) <= 0:
            raise NotImplementedError('loop step must be a positive constant')
        iter_args = re.search(r'iter_args\((.*)\) ->', loop)
        pairs = [part.split(' = ') for part in split_top(iter_args[1])] if iter_args else []
        carried = []
        for i, (argument, initial) in enumerate(pairs):
            value = self.values[initial]
            carried.append(self.materialize(result_name+f'_carry{i}', value.type, value.at))
        outer = self.values.copy()
        induction_symbol = self.symbol(result_name)+'_index'
        self.values[induction] = Value(Type('i32'), lambda indices: induction_symbol, typed=True)
        atom = 'iv:'+induction_symbol
        self.values[induction].pattern = lambda indices: Poly.variable(atom)
        self.uniform_symbols[atom] = induction_symbol
        lower_literal = outer[lower].expression(())
        if re.fullmatch(r'\d+', lower_literal): self.nonnegative_symbols.add(atom)
        for (argument, _), value in zip(pairs, carried):
            self.values[argument] = value
            if value.buffer is not None:
                value.buffer.carry = True
                if len(self.uses.get(argument, [])) == 1: value.pointwise = value.buffer
        start = len(self.lines)
        previous_pipeline = self.pipeline
        if self.num_stages == 2:
            self.pipeline = dict(index=induction_symbol, lower=outer[lower].at(()),
                                 upper=outer[upper].at(()), step=step_value, loads=[])
        self.emit(f'for (int32_t {induction_symbol}={outer[lower].at(())}; {induction_symbol}<{outer[upper].at(())}; {induction_symbol}+={step_value}) {{')
        if not body[-1].startswith('scf.yield'):
            raise ValueError('expected loop yield terminator')
        self.loop_depth += 1
        self.readonly_loops.append(not any('tt.store ' in line or 'scf.for ' in line for line in body))
        self.lower_block(body[:-1])
        yielded = re.findall(r'%[A-Za-z0-9_]+(?:#\d+)?', body[-1])
        if len(yielded) != len(carried): raise ValueError('loop yield arity mismatch')
        temporaries = []
        for i, operand in enumerate(yielded):
            value = self.values[operand]
            if self.reuse_local_buffers and value.buffer is not None and value.buffer is carried[i].buffer:
                temporaries.append(value)
            elif (self.reuse_pointwise_state and value.typed and value.buffer is not None
                  and value.type == carried[i].type and not value.buffer.carry and not value.buffer.free
                  and value.buffer.depth == self.loop_depth
                  and all(value.buffer is not item.buffer for item in carried)):
                # Another carry may still be read by a later yield: keep those snapshots.
                temporaries.append(value)
                self.elided_loop_yields += 1
            else:
                temporaries.append(self.materialize(result_name+f'_yield{i}', value.type, value.at))
        for destination, source in zip(carried, temporaries):
            if destination.buffer is None or destination.buffer is not source.buffer:
                self.copy_value(destination, source)
        self.loop_depth -= 1
        self.readonly_loops.pop()
        if self.pipeline is not None and self.pipeline['loads']:
            if not self.relax_readonly_sync or self.lines[-1] != '  __syncthreads();':
                self.emit('__syncthreads();')
        self.emit('}')
        if self.pipeline is not None and self.pipeline['loads']:
            context = self.pipeline
            prologue, prefetch = self.pipeline_schedule(context)
            self.lines[start+1:start+1] = ['  '+line for line in prefetch]
            self.lines[start:start] = ['  '+line for line in prologue]
            self.pipelined_loops.append(dict(stages=2, slots=[load['slot'] for load in context['loads']],
                                             loop=induction_symbol))
            if self.pipeline_first_load_only:
                self.pipelined_loops[-1].update(prefetch_barrier=1, serial_barrier=2)
            for load in context['loads']:
                load['buffer'].carry, load['buffer'].free = False, True
        self.pipeline = previous_pipeline
        self.values = outer
        if len(carried) == 1: self.values[result_name] = carried[0]
        else:
            base = result_name.split(':')[0]
            for i, value in enumerate(carried): self.values[f'{base}#{i}'] = value

    @staticmethod
    def pipeline_schedule(context):
        index, lower, upper, step = (context[key] for key in ['index', 'lower', 'upper', 'step'])
        barrier = 'ready_'+index

        def issue(iteration, bank):
            lines = ['if (get_sub_group_id()==0) {',
                     f'  {barrier}.expect_tx({len(context["loads"])});']
            for load in context['loads']:
                row = load['row'].replace(index, f'({iteration})')
                column = load['column'].replace(index, f'({iteration})')
                destination = f'reinterpret_cast<_Float16*>(smem+{load["offset"]})+({bank})*{load["elements"]}'
                lines.append(f'  vx_dxa_issue_2d_wg({load["slot"]},{barrier}.id(),{destination},{column},{row});')
            return lines+['}']

        prologue = [f'vortex::barrier {barrier}(1);', f'if ({lower}<{upper}) {{']
        prologue += issue(lower, '0')+['}']
        prefetch = [f'{barrier}.arrive_and_wait();', f'if (int64_t({index})+{step}<{upper}) {{']
        bank = f'((({index}-{lower})/{step}+1)&1)'
        prefetch += issue(f'{index}+{step}', bank)+['}']
        return prologue, prefetch

    def lower_block(self, lines):
        i = 0
        while i < len(lines):
            line = lines[i]
            if ' = scf.for ' in line or ' = "tt.reduce"' in line:
                depth, end = 1, i+1
                while depth:
                    if end >= len(lines): raise ValueError('unterminated loop')
                    depth += lines[end].count('{')-lines[end].count('}')
                    end += 1
                if ' = scf.for ' in line:
                    self.lower_for(line, lines[i+1:end-1])
                else:
                    self.lower_reduce(lines[i:end])
                i = end
            else:
                self.operation(line)
                i += 1

    def lower_reduce(self, lines):
        name, header = lines[0].split(' = ', 1)
        operand = re.search(r'"tt.reduce"\((%\w+)\)', header)[1]
        source = self.values[operand]
        axis = int(re.search(r'axis = (\d+)', header)[1])
        ty = Type.parse(lines[-1].rsplit(' -> ', 1)[1])
        if source.type.element != 'f32' or not 0 <= axis < len(source.type.shape):
            raise NotImplementedError('reduction requires an FP32 tensor and a valid axis')
        shape = source.type.shape[:axis]+source.type.shape[axis+1:]
        if ty != Type('f32', shape) or len(lines) != 5:
            raise NotImplementedError('expected a single binary FP32 reducer')
        parameters = re.findall(r'(%\w+):', lines[1])
        combine = re.fullmatch(r'(%\w+) = arith\.(addf|maxnumf) (%\w+), (%\w+) : f32', lines[2])
        if (not combine or list(combine.groups()[2:]) != parameters
                or lines[3] != f'tt.reduce.return {combine[1]} : f32'):
            raise NotImplementedError('only sum and maxnum FP32 reducers are supported')
        result = self.allocate(name, ty)
        coords = self.coordinates('i', shape)
        initial = coords[:axis]+('0',)+coords[axis:]
        inner = coords[:axis]+('j',)+coords[axis:]
        self.emit(f'for (uint32_t i=tid; i<{math.prod(shape)}; i+=nt) {{')
        self.emit(f'  float reduced = {source.at(initial)};')
        self.emit(f'  for (uint32_t j=1; j<{source.type.shape[axis]}; ++j) {{')
        value = source.at(inner)
        expression = f'reduced+{value}' if combine[2] == 'addf' else f'fmaxf(reduced,{value})'
        self.emit(f'    reduced = {expression};')
        self.emit('  }')
        self.emit(f'  {result.at(coords)} = reduced;')
        self.emit('}')
        self.emit('__syncthreads();')
        self.values[name] = result

    @staticmethod
    def strip_locations(text):
        # Region arguments can carry nested callsite locations.
        while match := re.search(r'\bloc\(', text):
            depth, end, quoted = 1, match.end(), False
            while depth:
                char = text[end]
                if char == '"' and text[end-1] != '\\': quoted = not quoted
                if not quoted:
                    depth += (char == '(')-(char == ')')
                end += 1
            text = text[:match.start()]+text[end:]
        return text

    @staticmethod
    def terminal_store_epilogue(lines):
        depth, stores_started = 0, False
        for line in lines:
            operation = line.split(' = ', 1)[-1] if line.startswith('%') else line
            opcode = operation.split(' ', 1)[0]
            if opcode == 'tt.store':
                if depth != 0:
                    return False
                stores_started = True
            elif stores_started and opcode in {'tt.load', 'tt.dot', 'scf.for'}:
                return False
            depth += line.count('{')-line.count('}')
        # No write may occur between the original outer load and its final use.
        return depth == 0

    def lower(self):
        # The version-pinned printer emits single-line locations and operations.
        text = '\n'.join(line for line in self.text.splitlines() if not line.lstrip().startswith('#loc'))
        text = self.strip_locations(text)
        match = re.search(r'tt.func (?:public )?@([A-Za-z0-9_]+)\(([^\n]*)\).*?\{\n', text)
        if not match: raise ValueError('expected one public TTIR function')
        function, arguments = match[1], split_top(match[2])
        fields, abi, offset, alignment = [], [], 0, 1
        for i, argument in enumerate(arguments):
            if not argument: continue
            name, type_text = argument.split(':', 1)
            type_text = type_text.split(' {', 1)[0].strip()
            ty = Type.parse(type_text)
            size = 8 if ty.pointer else ty.size
            offset = (offset+size-1)//size*size
            alignment = max(alignment, size)
            field_type = 'uint64_t' if ty.pointer else ty.ctype
            fields.append(f'  {field_type} a{i};')
            expression = f'reinterpret_cast<{ty.ctype}>(uintptr_t(arg->a{i}))' if ty.pointer else f'arg->a{i}'
            if self.promote_launch_args:
                # Launch fields are private values; their pointees remain mutable.
                uniform = '__UNIFORM__ ' if ty.pointer or ty.element.startswith('i') else ''
                self.emit(f'[[maybe_unused]] const auto {uniform}launch_a{i} = {expression};')
                expression = f'launch_a{i}'
            self.values[name.strip()] = Value(ty, lambda indices, e=expression: e)
            if ty.pointer:
                self.values[name.strip()].pattern = lambda indices, n=i: Address(n, Poly.constant(0))
            elif ty.element.startswith('i'):
                self.values[name.strip()].pattern = lambda indices, n=i: Poly.variable(f'a{n}')
                self.uniform_symbols[f'a{i}'] = expression
            abi.append(dict(type=type_text, offset=offset, bytes=size, pointer=ty.pointer))
            offset += size
        if self.promote_launch_args:
            for kind, axis in sorted(set(re.findall(r'tt.get_(program_id|num_programs) ([xyz])', text[match.end():]))):
                source = 'blockIdx' if kind == 'program_id' else 'gridDim'
                symbol = f'launch_{source}_{axis}'
                self.emit(f'[[maybe_unused]] const uint32_t __UNIFORM__ {symbol} = {source}.{axis};')
                self.launch_ids[source, axis] = symbol
                if kind == 'program_id':
                    self.uniform_symbols['p'+axis] = symbol
        if self.promote_launch_args:
            # The launch ABI sets blockDim.x to this compiled thread count.
            self.emit(f'const uint32_t tid = threadIdx.x; constexpr uint32_t nt = {4*self.num_warps};')
            self.emit('__builtin_assume(tid < nt);')
        else:
            self.emit('const uint32_t tid = threadIdx.x, nt = blockDim.x;')
        self.emit('[[maybe_unused]] auto smem = reinterpret_cast<uint8_t*>(__local_mem());')
        body_lines = []
        depth = 1
        for line in text[match.end():].splitlines():
            line = line.strip()
            depth += line.count('{')-line.count('}')
            if depth == 0: break
            if line: body_lines.append(line)
        for line in body_lines:
            if line.startswith('^'): continue
            operation = line.split(' = ', 1)[1] if line.startswith('%') and ' = ' in line else line
            if operation.startswith('scf.for '): operation = re.sub(r'%\w+ = ', '', operation)
            opcode = operation.split(' ', 1)[0]
            for index, operand in enumerate(re.findall(r'%[A-Za-z0-9_]+(?:#\d+)?', operation)):
                self.uses.setdefault(operand, []).append((opcode, index))
        self.memory_ops_left = sum(
            (line.split(' = ', 1)[1] if line.startswith('%') and ' = ' in line else line).split(' ', 1)[0]
            in {'tt.load', 'tt.store', 'tt.dot'} for line in body_lines)
        if self.stream_outer_a:
            self.outer_a_region_safe = self.terminal_store_epilogue(body_lines)
        self.lower_block(body_lines)
        if not self.lines[-1].strip().startswith('return'):
            raise ValueError('unterminated TTIR function')
        total = (offset+alignment-1)//alignment*alignment
        self.metadata = dict(name=function, abi=abi, args_size=total,
                             shared=(self.local_bytes+15)//16*16,
                             block_threads=4*self.num_warps,
                             wgmma_call_sites=self.tensor_call_sites,
                             wgmma_uops_per_warp_instruction=(16 if all(f['nrc'] == 8 for f in self.wgmma_formats) else None),
                             wgmma_formats=self.wgmma_formats,
                             promote_launch_args=self.promote_launch_args,
                             direct_a_sites=self.direct_a_sites,
                             direct_a_full_sites=self.direct_a_full_sites,
                             cached_pointwise_values=self.cached_pointwise_values,
                             reused_pointwise_buffers=self.reused_pointwise_buffers,
                             elided_loop_yields=self.elided_loop_yields,
                             repacked_b_tiles=self.repacked_b_tiles,
                             inline_fp16_sites=self.inline_fp16_sites,
                             specialized_exp_sites=self.specialized_exp_sites,
                             streamed_outer_a_sites=self.streamed_outer_a_sites,
                             outer_a_region_safe=self.outer_a_region_safe,
                             paired_b_sites=self.paired_b_sites,
                             direct_b_load_sites=self.direct_b_load_sites,
                             paired_fp16_sites=self.paired_fp16_sites,
                             store_barriers=self.store_barriers,
                             pipelined_loops=self.pipelined_loops,
                             dxa_descriptors=self.dxa_descriptors, dxa_decisions=self.dxa_decisions)
        helpers = '''#include <vx_spawn2.h>
#include <stdint.h>
#include <stddef.h>
#include <math.h>
'''
        if self.tensor_call_sites: helpers += '#include <vx_tensor.h>\n'
        if self.repacked_b_tiles: helpers += '#include \"b_pack.h\"\n'
        if self.inline_fp16_sites: helpers += '#include "fp16_round.h"\n'
        if self.pack_dot_b and self.tensor_call_sites:
            helpers += 'using PackedTcu = vortex::tensor::wgmma_context<4, vortex::tensor::fp16, vortex::tensor::fp32, false, 8>;\n'
        if self.dxa_descriptors: helpers += '#include <vx_dxa.h>\n#include <vx_barrier.h>\n'
        body = '\n'.join(self.lines)
        if 'vortex_exp' in body: helpers += '#include "fp32_math.h"\n'
        if 'float_bits(' in body:
            helpers += 'static inline float float_bits(uint32_t x) { union { uint32_t u; float f; } v; v.u=x; return v.f; }\n'
        if 'half_bits(' in body:
            helpers += 'static inline _Float16 half_bits(uint16_t x) { union { uint16_t u; _Float16 f; } v; v.u=x; return v.f; }\n'
        if 'half_word(' in body:
            helpers += 'static inline uint16_t half_word(_Float16 x) { union { uint16_t u; _Float16 f; } v; v.f=x; return v.u; }\n'
        header = 'struct KernelArgs {\n'+'\n'.join(fields)+'\n};\n'
        checks = f'static_assert(sizeof(KernelArgs)=={total}, "kernel argument ABI size");\n'
        checks += ''.join(f'static_assert(offsetof(KernelArgs,a{i})=={entry["offset"]}, "argument offset");\n' for i, entry in enumerate(abi))
        return helpers+header+checks+f'__kernel void {function}(KernelArgs* __UNIFORM__ arg) {{\n'+'\n'.join(self.lines)+'\n}\n'
