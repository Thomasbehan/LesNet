"""Rewrite the model in steps that a phone's AI chip knows, without changing its answers.

Android's neural networks interface has no layer normalisation, no error function, no sum along a direction and nothing
with five dimensions. Left alone, those cut the model into more than forty pieces, and the photo travels between chip
and processor for each one. They are written out here in plain steps, so that the whole model can stay on the chip.
"""
import numpy as np
from onnx import helper, numpy_helper

# Abramowitz and Stegun 7.1.26: the error function for x >= 0, right to 0.00000015
P, A = 0.3275911, (0.254829592, -0.284496736, 1.421413741, -1.453152027, 1.061405429)


class _Steps:
    """Collects the plain steps that stand in for one node."""

    def __init__(self, name, constants):
        self.name, self.constants, self.nodes = name, constants, []

    def number(self, value, kind=np.float32):
        key = f'plain_{kind.__name__}_{value}'.replace(' ', '')
        self.constants.setdefault(key, numpy_helper.from_array(np.asarray(value, kind), key))
        return key

    def __call__(self, step, *inputs, to=None, **options):
        to = to or f'{self.name}_plain_{len(self.nodes)}'
        self.nodes.append(helper.make_node(step, list(inputs), [to], name=to, **options))
        return to


def _gelu(do, x, out):
    """x/2 + |x|/2 * erf(|x| / sqrt 2), which is the usual formula without needing the sign of x."""
    size = do('Abs', x)
    z = do('Mul', size, do.number(0.5 ** 0.5))
    t = do('Div', do.number([1.0]), do('Add', do('Mul', z, do.number(P)), do.number(1.0)))
    y = do('Mul', t, do.number(A[4]))
    for a in A[3::-1]:
        y = do('Mul', do('Add', y, do.number(a)), t)
    fall = do('Exp', do('Mul', do('Mul', z, z), do.number(-1.0)))
    erf = do('Sub', do.number([1.0]), do('Mul', y, fall))
    do('Mul', do('Add', x, do('Mul', size, erf)), do.number(0.5), to=out)


def _layer_norm(do, x, scale, offset, eps, out):
    last = do.number([-1], np.int64)
    gap = do('Sub', x, do('ReduceMean', x, last, keepdims=1))
    spread = do('Sqrt', do('Add', do('ReduceMean', do('Mul', gap, gap), last, keepdims=1), do.number(eps)))
    do('Add', do('Mul', do('Div', gap, spread), scale), offset, to=out)


def _split_heads(do, x, tokens, heads, width, outs):
    """Queries, keys and values cut from x one at a time, instead of through one five-dimensional table."""
    each = heads * width
    shape = do.number([-1, tokens, heads, width], np.int64)
    for i, out in enumerate(outs):
        part = do('Slice', x, do.number([i * each], np.int64), do.number([(i + 1) * each], np.int64),
                  do.number([2], np.int64))
        do('Transpose', do('Reshape', part, shape), to=out, perm=[0, 2, 1, 3])


def _turn(do, x, width, out):
    """Swap neighbours and flip the sign of each first one: how a patch's place is turned into its queries and keys."""
    swap = do.number([i ^ 1 for i in range(width)], np.int64)
    do('Mul', do('Gather', x, swap, axis=3), do.number([-1.0, 1.0] * (width // 2)), to=out)


def plain(model):
    """Replace every step the interface lacks in an ONNX model of the network, in place."""
    graph = model.graph
    maker = {name: node for node in graph.node for name in node.output}
    users = {}
    for node in graph.node:
        for name in node.input:
            users.setdefault(name, []).append(node)
    values = {w.name: w for w in graph.initializer}
    constants, instead, gone = {}, {}, set()
    for node in graph.node:
        do = _Steps(node.output[0], constants)
        if node.op_type == 'LayerNormalization':
            eps = next((a.f for a in node.attribute if a.name == 'epsilon'), 1e-5)
            _layer_norm(do, *node.input, float(eps), node.output[0])
            instead[node.output[0]] = do.nodes
        elif node.op_type == 'Erf':
            divide = maker[node.input[0]]
            chain = [node]                                             # erf, +1, then the two multiplications
            for _ in range(3):
                chain.append(*users[chain[-1].output[0]])
            if [divide.op_type, *(n.op_type for n in chain)] != ['Div', 'Erf', 'Add', 'Mul', 'Mul']:
                raise ValueError(f'{node.name} is not part of a GELU this script knows')
            _gelu(do, divide.input[0], chain[-1].output[0])
            instead[chain[-1].output[0]] = do.nodes
            gone |= {n.output[0] for n in (divide, *chain[:-1])}
        elif node.op_type == 'Transpose' and [*node.attribute[0].ints] == [2, 0, 3, 1, 4]:
            table = maker[node.input[0]]                               # batch, tokens, 3, heads, width
            _, tokens, three, heads, width = numpy_helper.to_array(values[table.input[1]]).tolist()
            cuts = users[node.output[0]]
            squeezes = [users[cut.output[0]][0] for cut in cuts]
            order = [int(numpy_helper.to_array(values[cut.input[1]])[0]) for cut in cuts]
            if order != [0, 1, 2] or {n.op_type for n in squeezes} != {'Squeeze'} or three != 3:
                raise ValueError(f'{node.name} is not an attention split this script knows')
            _split_heads(do, table.input[0], tokens, heads, width, [n.output[0] for n in squeezes])
            instead[squeezes[0].output[0]] = do.nodes
            gone |= {n.output[0] for n in (table, node, *cuts, *squeezes[1:])}
        elif node.op_type == 'Neg':
            odd, (lift,) = maker[node.input[0]], users[node.output[0]]
            (pair,) = users[lift.output[0]]
            (join,) = users[pair.output[0]]
            other = maker[pair.input[1]]
            even = maker[other.input[0]]
            kinds = [n.op_type for n in (odd, lift, pair, join, other, even)]
            if (kinds != ['Slice', 'Unsqueeze', 'Concat', 'Reshape', 'Unsqueeze', 'Slice']
                    or odd.input[0] != even.input[0]):
                raise ValueError(f'{node.name} is not a turn this script knows')
            width = int(numpy_helper.to_array(values[join.input[1]])[-1])
            _turn(do, odd.input[0], width, join.output[0])
            instead[join.output[0]] = do.nodes
            gone |= {n.output[0] for n in (odd, node, lift, pair, other, even)}
        elif node.op_type == 'ReduceSum':
            along = numpy_helper.to_array(values[node.input[1]]).tolist()
            size = {d.name: d for d in graph.output}['where'].type.tensor_type.shape.dim[1].dim_value
            if along != [1]:
                raise ValueError(f'{node.name} is not a sum over the patches')
            do('Mul', do('ReduceMean', *node.input, keepdims=1), do.number(float(size)), to=node.output[0])
            instead[node.output[0]] = do.nodes
    nodes = []
    for node in graph.node:
        if node.output[0] not in gone:
            nodes.extend(instead.get(node.output[0], [node]))
    wanted = {name for node in nodes for name in node.input}
    weights = [w for w in graph.initializer if w.name in wanted] + list(constants.values())
    del graph.node[:], graph.initializer[:]
    graph.node.extend(nodes)
    graph.initializer.extend(weights)
    return model
