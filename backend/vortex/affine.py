"""Prove the rectangular address and mask pattern accepted by DXA lowering."""

from dataclasses import dataclass


class Poly:
    def __init__(self, terms=None):
        self.terms = {key: value for key, value in (terms or {}).items() if value}

    @staticmethod
    def constant(value): return Poly({(): int(value)})

    @staticmethod
    def variable(name): return Poly({(name,): 1})

    @staticmethod
    def coerce(value): return value if isinstance(value, Poly) else Poly.constant(value)

    def __add__(self, other):
        terms = self.terms.copy()
        for key, value in self.coerce(other).terms.items(): terms[key] = terms.get(key, 0)+value
        return Poly(terms)

    __radd__ = __add__

    def __neg__(self): return Poly({key: -value for key, value in self.terms.items()})

    def __sub__(self, other): return self+-self.coerce(other)

    def __mul__(self, other):
        terms = {}
        for left, a in self.terms.items():
            for right, b in self.coerce(other).terms.items():
                key = tuple(sorted(left+right))
                terms[key] = terms.get(key, 0)+a*b
        return Poly(terms)

    __rmul__ = __mul__

    def __eq__(self, other):
        return isinstance(other, Poly) and self.terms == other.terms

    def coefficient(self, variable):
        terms = {}
        for key, value in self.terms.items():
            if key.count(variable) > 1: raise ValueError('nonlinear tile coordinate')
            if variable in key:
                terms[tuple(x for x in key if x != variable)] = value
        return Poly(terms)

    def scalar_spec(self):
        if not self.terms or set(self.terms) == {()}:
            return {'constant': self.terms.get((), 0)}
        if len(self.terms) == 1:
            (key, value), = self.terms.items()
            if len(key) == 1 and key[0].startswith('a') and key[0][1:].isdigit() and value == 1:
                return {'argument': int(key[0][1:])}
        raise ValueError('descriptor extent must be a scalar argument or constant')

    def cpp(self, symbols):
        if not self.terms: return '0'
        parts = []
        for key, coefficient in sorted(self.terms.items()):
            parts.append('*'.join([str(coefficient)]+[f'uint32_t({symbols[name]})' for name in key]))
        return '('+'+'.join(parts)+')'


@dataclass
class Address:
    argument: int
    offset: Poly


@dataclass
class Less:
    left: Poly
    right: Poly


@dataclass
class All:
    left: object
    right: object


def conditions(mask):
    if isinstance(mask, All): return conditions(mask.left)+conditions(mask.right)
    if isinstance(mask, Less): return [mask]
    raise ValueError('mask is not a conjunction of signed upper bounds')


def rectangular(pointer, mask):
    r, c, one = Poly.variable('r'), Poly.variable('c'), Poly.constant(1)
    if not isinstance(pointer, Address): raise ValueError('unknown base pointer')
    stride = pointer.offset.coefficient('r')
    if pointer.offset.coefficient('c') != one: raise ValueError('noncontiguous columns')
    row = column = None
    tests = conditions(mask)
    if len(tests) != 2: raise ValueError('mask must bound both rectangular axes')
    for test in tests:
        if test.left.coefficient('r') == one and not test.left.coefficient('c').terms:
            row = test
        if test.left.coefficient('c') == one and not test.left.coefficient('r').terms:
            column = test
    if row is None or column is None: raise ValueError('missing row or column bound')
    if column.right != stride: raise ValueError('row stride differs from column extent')
    if pointer.offset != row.left*stride+column.left:
        raise ValueError('pointer offset and mask coordinates disagree')
    row_origin, column_origin = row.left-r, column.left-c
    if any(value < 0 for poly in [row_origin, column_origin] for value in poly.terms.values()):
        raise ValueError('negative origin needs additional lower-bound analysis')
    return dict(argument=pointer.argument, height=row.right.scalar_spec(),
                width=column.right.scalar_spec(), row_origin=row_origin,
                column_origin=column_origin)
