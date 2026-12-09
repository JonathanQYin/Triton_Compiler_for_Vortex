"""Additions to the Vortex lowering that TorchInductor kernels need.

The compiler (backend/vortex) is used as is. This module subclasses its Lowerer
and swaps the subclass into the loaded Triton backend, so every addition for
TorchInductor is visible here and backend/vortex stays as it was measured.

Additions, each found by running a generated kernel and reading the rejection:

1. Reducers with more than one operation. The project lowers `tl.sum` and
   `tl.max` (one addf or maxnumf). Inductor's NaN-propagating maximum
   (`triton_helpers.max2`) has the reducer compare, compare, or, select.
2. The elementwise float comparison `une` (unordered or not equal), which is
   what the `a != a` of that maximum becomes.
3. Elementwise math beyond exp: log and abs as MLIR math operations, and the
   functions Triton reaches through its `libdevice` module (tanh, erf, sqrt,
   rsqrt). They are lowered to calls into the device C library.
4. `tl.debug_barrier()`, which Inductor places before a store into a buffer the
   kernel also reads. On Vortex it is the CTA barrier.
"""
import math
import re

from backend.vortex.lowering import Lowerer, Type, Value

# MLIR ordered comparisons are false on NaN, as the C operators are; `une` is
# true on NaN, as C `!=` is. Other predicates are left unsupported on purpose.
COMPARE = dict(ogt='>', oge='>=', olt='<', ole='<=', oeq='==', une='!=')
BINARY = dict(addf='+', mulf='*', ori='|', andi='&', xori='^')
CALL = dict(maxnumf='fmaxf', minnumf='fminf')
CTYPE = dict(f32='float', i1='bool')
# MLIR math operations and, below, the symbols of Triton's CUDA libdevice
# module, as C expressions over one FP32 argument. Only functions that a case
# in functions.py exercises are listed.
MATH = {'math.log': 'logf({})', 'math.absf': 'fabsf({})'}
LIBDEVICE = {'__nv_tanhf': 'tanhf({})', '__nv_erff': 'erff({})', '__nv_sqrtf': 'sqrtf({})',
             '__nv_rsqrtf': '(1.0f/sqrtf({}))'}


class InductorLowerer(Lowerer):
    def operation(self, text):
        match = re.match(r'(%\S+) = arith\.cmpf une,', text)
        if match:
            # une is the exact negation of oeq (ordered and equal), which the
            # project already lowers.
            super().operation(text.replace('arith.cmpf une,', 'arith.cmpf oeq,', 1))
            equal = self.values[match[1]]
            self.values[match[1]] = Value(equal.type, lambda indices: f'(!{equal.at(indices)})')
            return
        if text.startswith('gpu.barrier'):
            self.emit('__syncthreads();')
            return
        match = re.match(r'(%\S+) = (math\.\w+|tt\.extern_elementwise) (%\S+)', text)
        if match and (match[2] in MATH or match[2] == 'tt.extern_elementwise'):
            if match[2] in MATH:
                template = MATH[match[2]]
            else:
                symbol = re.search(r'symbol = "(\w+)"', text)[1]
                if symbol not in LIBDEVICE:
                    raise NotImplementedError(f'unsupported library function: {symbol}')
                template = LIBDEVICE[symbol]
            source = self.values[match[3]]
            if source.type.element != 'f32':
                raise NotImplementedError(f'{match[2]} is only lowered for FP32')
            # Library calls are expensive on RV32, so each result is computed once
            # into a buffer, as the project does for exp.
            self.values[match[1]] = self.materialize(
                match[1], source.type, lambda indices: template.format(source.at(indices)))
            return
        return super().operation(text)

    def lower_reduce(self, lines):
        if len(lines) == 5:
            return super().lower_reduce(lines)   # the project's sum / max path
        name, header = lines[0].split(' = ', 1)
        source = self.values[re.search(r'"tt.reduce"\((%\w+)\)', header)[1]]
        axis = int(re.search(r'axis = (\d+)', header)[1])
        ty = Type.parse(lines[-1].rsplit(' -> ', 1)[1])
        if source.type.element != 'f32' or not 0 <= axis < len(source.type.shape):
            raise NotImplementedError('reduction requires an FP32 tensor and a valid axis')
        shape = source.type.shape[:axis]+source.type.shape[axis+1:]
        if ty != Type('f32', shape):
            raise NotImplementedError('reduction result must be FP32')
        parameters = re.findall(r'(%\w+):\s*f32', lines[1])
        if len(parameters) != 2:
            raise NotImplementedError('reducer must take two FP32 values')
        # Scalar SSA names of the reducer body, as C++ locals.
        names = {parameters[0]: 'reduced', parameters[1]: 'next'}
        body = []
        for line in lines[2:-2]:
            body.append(self.reducer_statement(line.strip(), names))
        returned = re.fullmatch(r'tt\.reduce\.return (%\w+) : f32', lines[-2].strip())
        if not returned or returned[1] not in names:
            raise NotImplementedError(f'unsupported reducer terminator: {lines[-2].strip()}')

        result = self.allocate(name, ty)
        coords = self.coordinates('i', shape)
        initial = coords[:axis]+('0',)+coords[axis:]
        inner = coords[:axis]+('j',)+coords[axis:]
        self.emit(f'for (uint32_t i=tid; i<{math.prod(shape)}; i+=nt) {{')
        self.emit(f'  float reduced = {source.at(initial)};')
        self.emit(f'  for (uint32_t j=1; j<{source.type.shape[axis]}; ++j) {{')
        self.emit(f'    float next = {source.at(inner)};')
        for statement in body:
            self.emit('    '+statement)
        self.emit(f'    reduced = {names[returned[1]]};')
        self.emit('  }')
        self.emit(f'  {result.at(coords)} = reduced;')
        self.emit('}')
        # Other threads read the reduced values next.
        self.emit('__syncthreads();')
        self.values[name] = result

    @staticmethod
    def reducer_statement(line, names):
        result, expression = line.split(' = ', 1)
        local = 'r'+re.sub(r'\W', '', result)

        def operand(text):
            if text not in names:
                raise NotImplementedError(f'reducer uses a value from outside its body: {text}')
            return names[text]

        match = re.fullmatch(r'arith\.cmpf (\w+), (%\w+), (%\w+) : f32', expression)
        if match and match[1] in COMPARE:
            names[result] = local
            return f'bool {local} = {operand(match[2])} {COMPARE[match[1]]} {operand(match[3])};'
        match = re.fullmatch(r'arith\.select (%\w+), (%\w+), (%\w+) : (f32|i1)', expression)
        if match:
            names[result] = local
            return (f'{CTYPE[match[4]]} {local} = {operand(match[1])} ? '
                    f'{operand(match[2])} : {operand(match[3])};')
        match = re.fullmatch(r'arith\.(\w+) (%\w+), (%\w+) : (f32|i1)', expression)
        if match and match[1] in BINARY:
            names[result] = local
            return f'{CTYPE[match[4]]} {local} = {operand(match[2])} {BINARY[match[1]]} {operand(match[3])};'
        if match and match[1] in CALL and match[4] == 'f32':
            names[result] = local
            return f'float {local} = {CALL[match[1]]}({operand(match[2])}, {operand(match[3])});'
        raise NotImplementedError(f'unsupported operation in reducer: {expression}')


def install():
    """Make the loaded Vortex Triton backend use InductorLowerer."""
    # Triton loads backend modules from files without registering them in
    # sys.modules, so the module is reached through the backend class.
    import triton.backends
    import triton.language.extra.cuda.libdevice as cuda_libdevice
    backend = triton.backends.backends['vortex'].compiler
    backend.make_cpp.__globals__['Lowerer'] = InductorLowerer
    # Triton resolves `libdevice.tanh` and friends through the backend. Reusing
    # the CUDA module makes them extern calls named after CUDA's symbols, which
    # InductorLowerer then maps to the device C library.
    backend.get_module_map = lambda self: {'triton.language.extra.libdevice': cuda_libdevice}
