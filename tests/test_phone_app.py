"""The files `commands.build_phone_app` puts inside the Android app."""
import os
import re

import numpy as np
import pytest

from commands import build_phone_app as phone


@pytest.fixture(scope='module')
def folder(tmp_path_factory):
    font = ("@font-face { font-family: 'Roboto Flex'; src: url(font.woff2) }", b'font')
    return phone.screens(str(tmp_path_factory.mktemp('out') / 'site'), font)


def read(folder, *path):
    with open(os.path.join(folder, *path), encoding='utf-8') as handle:
        return handle.read()


def test_the_page_may_load_nothing_from_outside_the_phone(folder):
    page = read(folder, 'index.html')
    rules = re.search(r'http-equiv="Content-Security-Policy" content="([^"]+)"', page).group(1)
    assert 'http' not in rules and "connect-src 'self';" in rules and "font-src 'self';" in rules
    assert not re.search(r'(?:src|href)="https?:', page)


def test_the_browser_only_parts_are_gone(folder):
    page = read(folder, 'index.html')
    assert 'data-sw' not in page and 'rel="manifest"' not in page
    assert not os.path.exists(os.path.join(folder, 'sw.js'))


def test_every_file_the_page_names_is_in_the_app(folder):
    for path in re.findall(r'(?:src|href)="/([^"?]*)', read(folder, 'index.html')):
        assert os.path.exists(os.path.join(folder, path)), path
    assert 'Roboto Flex' in read(folder, 'static', 'app', 'app.css').splitlines()[-1]


def test_large_weights_are_halved_and_small_ones_stay_exact(tmp_path, monkeypatch):
    onnx = pytest.importorskip('onnx')
    monkeypatch.setattr(phone, 'SMALL', 6)
    folder = tmp_path / 'spot-0'
    folder.mkdir()
    weights = np.linspace(-1, 1, 14, dtype='<f4')
    weights.tofile(folder / 'model.onnx.data')
    tensors = []
    for name, dims, at in (('large', [2, 4], 0), ('small', [2, 3], 8)):
        t = onnx.TensorProto(name=name, data_type=1, dims=dims, data_location=onnx.TensorProto.EXTERNAL)
        for key, value in (('location', 'model.onnx.data'), ('offset', at * 4), ('length', np.prod(dims) * 4)):
            t.external_data.add(key=key, value=str(value))
        tensors.append(t)
    where = onnx.helper.make_tensor_value_info('where', 1, [1, 4, 2])
    onnx.save(onnx.helper.make_model(onnx.helper.make_graph([], 'g', [], [where], tensors)), folder / 'model.onnx')
    (folder / 'heads.json').write_text('{}')
    out = tmp_path / 'model'
    phone.model(str(folder), str(out))
    assert (np.fromfile(out / 'weights.bin', '<f2') == weights.astype('<f2')).all()
    whole = (out / 'whole.bin').read_bytes()
    assert np.frombuffer(whole[:8], '<i4').tolist() == [8, 6]
    assert (np.frombuffer(whole[8:], '<f4') == weights[8:]).all()


def _block(helper, tensor, rng):
    """One transformer block written the way the released network is: 5 tokens, 2 heads of 4, places turned in."""
    def number(name, value, kind='i8'):
        return tensor(np.asarray(value, kind), name)
    f4 = 'f4'
    weights = [
        number('scale', rng.normal(1, .1, 8), f4), number('shift', rng.normal(0, .1, 8), f4),
        number('w3', rng.normal(0, .3, (8, 24)), f4), number('w1', rng.normal(0, .5, (8, 8)), f4),
        number('cos', rng.normal(0, 1, (5, 4)), f4), number('sin', rng.normal(0, 1, (5, 4)), f4),
        number('root', 2 ** .5, f4), number('one', 1, f4), number('half', .5, f4),
        *(number(f'n{i}', [i]) for i in range(4)), number('last', [-1]), number('end', [2 ** 63 - 1]),
        number('table_shape', [1, 5, 3, 2, 4]), number('turn_shape', [1, 2, 5, 4]), number('flat', [1, 5, 8]),
    ]
    node = helper.make_node
    steps = [
        node('LayerNormalization', ['x', 'scale', 'shift'], ['norm'], epsilon=1e-6, axis=-1),
        node('MatMul', ['norm', 'w3'], ['three']),
        node('Reshape', ['three', 'table_shape'], ['table'], allowzero=1),
        node('Transpose', ['table'], ['turned'], perm=[2, 0, 3, 1, 4]),
    ]
    for i, name in enumerate('qkv'):
        steps += [node('Slice', ['turned', f'n{i}', f'n{i + 1}', 'n0'], [name + '_']),
                  node('Squeeze', [name + '_', 'n0'], [name])]
    steps += [
        node('Mul', ['q', 'cos'], ['q1']), node('Slice', ['q', 'n1', 'end', 'n3', 'n2'], ['odd']),
        node('Neg', ['odd'], ['minus']), node('Slice', ['q', 'n0', 'end', 'n3', 'n2'], ['even']),
        node('Unsqueeze', ['minus', 'last'], ['u1']), node('Unsqueeze', ['even', 'last'], ['u2']),
        node('Concat', ['u1', 'u2'], ['pair'], axis=-1), node('Reshape', ['pair', 'turn_shape'], ['q2'], allowzero=1),
        node('Mul', ['q2', 'sin'], ['q3']), node('Add', ['q1', 'q3'], ['placed']),
        node('Transpose', ['k'], ['kt'], perm=[0, 1, 3, 2]), node('MatMul', ['placed', 'kt'], ['likeness']),
        node('Softmax', ['likeness'], ['share'], axis=-1), node('MatMul', ['share', 'v'], ['mixed']),
        node('Transpose', ['mixed'], ['back'], perm=[0, 2, 1, 3]), node('Reshape', ['back', 'flat'], ['joined']),
        node('MatMul', ['joined', 'w1'], ['a']), node('Div', ['a', 'root'], ['b']), node('Erf', ['b'], ['c']),
        node('Add', ['c', 'one'], ['d']), node('Mul', ['half', 'd'], ['e']), node('Mul', ['a', 'e'], ['where']),
        node('ReduceSum', ['where', 'n1'], ['sum'], keepdims=1), node('Sub', ['where', 'sum'], ['y']),
    ]
    ends = [[helper.make_tensor_value_info(name, 1, [1, 5, 8]) for name in names] for names in (['x'], ['y', 'where'])]
    model = helper.make_model(helper.make_graph(steps, 'block', *ends, weights),
                              opset_imports=[helper.make_opsetid('', 18)])
    model.ir_version = 10
    return model


def test_the_version_for_ai_chips_gives_the_same_answers():
    onnx = pytest.importorskip('onnx')
    ort = pytest.importorskip('onnxruntime')
    from lesnet.models.npu import plain
    rng = np.random.default_rng(0)
    model = _block(onnx.helper, onnx.numpy_helper.from_array, rng)
    x = rng.normal(0, 3, (1, 5, 8)).astype('f4')

    def run(m):
        return ort.InferenceSession(m.SerializeToString(), providers=['CPUExecutionProvider']).run(None, {'x': x})[0]
    want = run(model)
    changed = plain(model)
    onnx.checker.check_model(changed)
    steps = {n.op_type for n in changed.graph.node}
    assert not steps & {'LayerNormalization', 'Erf', 'Squeeze', 'Unsqueeze', 'Neg', 'ReduceSum'}
    assert not any(len(n.attribute[0].ints) > 4 for n in changed.graph.node if n.op_type == 'Transpose')
    assert np.abs(want).max() > 0.5 and np.abs(run(changed) - want).max() < 1e-5
