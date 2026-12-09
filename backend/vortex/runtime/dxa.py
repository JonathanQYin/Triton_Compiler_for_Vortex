"""Encode the pinned public DXA descriptor ABI for proven compiler tiles."""

import ast
from pathlib import Path
import re


class DxaEncoder:
    def __init__(self, build):
        config = (build/'config.mk').read_text()
        source = Path(re.search(r'^VORTEX_HOME \?= (.+)$', config, re.MULTILINE)[1])
        self.expressions = {}
        for path in [build/'sw/VX_types.h', source/'sw/common/dxa_meta.h']:
            for line in path.read_text().splitlines():
                match = re.match(r'#define\s+(\w+)\s+(.+)', line)
                if match:
                    self.expressions[match[1]] = match[2].split('//')[0].strip()
        self.values = {}
        header = (source/'sw/runtime/include/dxa.h').read_text()
        self.layouts = {key: int(re.search(r'\b'+name+r'\s*=\s*(\d+)', header)[1])
                        for key, name in [('row_major', 'RowMajor'), ('block_major', 'BlockMajor'),
                                          ('k_major', 'KMajor')]}

    def define(self, name):
        if name in self.values: return self.values[name]
        expression = re.sub(r'\b(0x[0-9a-fA-F]+|\d+)[uUlL]+\b', r'\1', self.expressions[name])

        def evaluate(node):
            if isinstance(node, ast.Constant) and isinstance(node.value, int): return node.value
            if isinstance(node, ast.Name): return self.define(node.id)
            if isinstance(node, ast.BinOp):
                left, right = evaluate(node.left), evaluate(node.right)
                if isinstance(node.op, ast.Add): return left+right
                if isinstance(node.op, ast.Sub): return left-right
                if isinstance(node.op, ast.LShift): return left << right
                if isinstance(node.op, ast.BitOr): return left | right
            raise ValueError(f'unsupported ABI macro expression: {name}')

        self.values[name] = evaluate(ast.parse(expression, mode='eval').body)
        return self.values[name]

    @staticmethod
    def extent(spec, arguments):
        return int(arguments[spec['argument']]) if 'argument' in spec else spec['constant']

    def writes(self, descriptor, address, arguments, buffer_bytes):
        height = self.extent(descriptor['height'], arguments)
        width = self.extent(descriptor['width'], arguments)
        element_bytes = descriptor['element_bytes']
        if height <= 0 or width <= 0 or height*width*element_bytes > buffer_bytes:
            raise ValueError('descriptor extents exceed the backing physical buffer')
        if (height+descriptor['tile'][0])*(width+descriptor['tile'][1]) >= (1 << 31):
            raise ValueError('DXA affine address proof requires nonoverflowing i32 indices')
        rows, columns = descriptor['tile']
        base = self.define('VX_DCR_DXA_DESC_BASE')+descriptor['slot']*self.define('VX_DCR_DXA_DESC_STRIDE')
        meta = (2 << self.define('DXA_DESC_META_DIM_LSB'))
        meta |= (element_bytes.bit_length()-1) << self.define('DXA_DESC_META_ELEMSZ_LSB')
        meta |= self.layouts[descriptor['layout']] << self.define('DXA_DESC_META_LAYOUT_LSB')
        fields = {'BASE_LO': address & 0xffffffff, 'BASE_HI': address >> 32,
                  'SIZE0': width, 'SIZE1': height, 'STRIDE0': width*element_bytes,
                  'META': meta, 'ESTRIDE0': 1, 'TILESIZE01': columns | (rows << 16), 'CFILL': 0}
        if descriptor['layout'] == 'block_major':
            fields['ESTRIDE2'] = (4 << 16) | 2
        return [(base+self.define('VX_DCR_DXA_DESC_'+name+'_OFF'), value)
                for name, value in fields.items()]
