"""The website's checker: what it accepts, what it answers, and that a photo never outlives its answer."""
import json
import threading
import types

import numpy as np
import pytest
from pyramid.request import Request

import lesnet
from lesnet import serve, site, spot
from lesnet.jepa import serve as jepa

PHOTO = bytes(spot.PHOTO_BYTES)
DIM = 4


class Session:
    """Stands in for the encoder: 4 patches of 4 numbers, the last patch different from the rest."""

    def run(self, _, feed):
        assert feed['image'].shape == (1, 3, 224, 224) and feed['image'].dtype == np.float32
        tokens = np.tile(np.array([1, 0, 0, 0], 'f4'), (4, 1))
        tokens[3] = [5, 2, 0, 0]
        return [tokens[None]]


def line(w, b=0.0, **more):
    return {'w': w, 'b': b, **more}


@pytest.fixture
def heads(tmp_path, monkeypatch):
    made = {
        'gen': line([1, 0, 0, 0], -1, check=0.5, soon=3), 'mel': line([0, 1, 0, 0], 0, check=0.4, soon=2),
        'dx': line([[1, 0, 0, 0], [0, 1, 0, 0]], [0, 0], classes=['a', 'b']),
        'gate': line([[1, 0, 0, 0], [0, 0, 0, 0], [0, 1, 0, 0]], [0, 0, 0], classes=['spot', 'bare', 'screen'], t=0.5),
        'mu': [0, 0, 0, 1], 'same': 0.8, 'screen': 1.5,
    }
    config = types.SimpleNamespace(image_size=224, remove_hair=False, colour_constancy=False, normalize='unit')
    encoder = types.SimpleNamespace(session=Session(), input_name='image', config=config)
    monkeypatch.setattr(jepa, 'shared_encoder', lambda _: encoder)

    def write(**change):
        path = tmp_path / 'heads.json'
        path.write_text(json.dumps({**made, **change}))
        return str(path)
    return write


def test_the_scores_are_the_lines_applied_to_the_mean_patch(heads):
    reply = spot.Checker('anywhere', heads())(PHOTO)                 # the mean patch is [2, 0.5, 0, 0]
    assert (reply['gen'], reply['mel'], reply['dx']) == (1.0, 0.5, [2.0, 0.5])
    assert reply['kind'] == 'spot'
    assert reply['spot'] == pytest.approx(np.exp(2) / (np.exp(2) + 1 + np.exp(0.5)), abs=1e-4)
    # each patch's share of the leading score averages back to that score, so the focus layer is exact
    assert np.mean(reply['focus']) == pytest.approx(reply['gen']) and np.argmax(reply['focus']) == 3
    assert np.linalg.norm(reply['id']) == pytest.approx(1, abs=1e-3)
    json.dumps(reply)


def test_a_photo_that_is_no_spot_says_what_it_looks_like(heads):
    gate = line([[0, 0, 0, 0], [0, 0, 0, 0], [0, 9, 0, 0]], [0, 0, 0], classes=['spot', 'bare', 'screen'], t=0.5)
    assert spot.Checker('anywhere', heads(gate=gate))(PHOTO)['kind'] == 'screen'


def test_the_cut_offs_come_with_the_model_and_its_weights_do_not(heads):
    assert spot.Checker('anywhere', heads()).rules == {
        'gen': {'check': 0.5, 'soon': 3}, 'mel': {'check': 0.4, 'soon': 2}, 'dx': {'classes': ['a', 'b']},
        'same': 0.8, 'screen': 1.5}


@pytest.fixture(params=['framework', 'quick'])
def app(request, tmp_path):
    if request.param == 'framework':
        return lesnet.main({})
    return serve.Site(site.build(str(tmp_path / 'site')))


def use(monkeypatch, checker):
    desk = spot.Desk(lambda: checker)
    monkeypatch.setattr(spot, 'desk', desk)
    return desk


def ask(app, path, **kw):
    return Request.blank(path, **kw).get_response(app)


def test_both_servers_answer_alike(app, monkeypatch):
    seen = []

    def checker(photo):
        seen.append(photo)
        return {'kind': 'spot'}
    checker.rules = {'same': 0.8}
    use(monkeypatch, checker)
    assert ask(app, '/ready').json == {'same': 0.8}
    reply = ask(app, '/check', method='POST', body=PHOTO)
    assert reply.json == {'kind': 'spot'} and seen == [PHOTO]
    assert reply.headers['Cache-Control'] == 'no-store'               # no proxy or browser keeps the answer either
    for wrong in (b'', b'x', PHOTO + b'x', PHOTO[:-1]):
        assert ask(app, '/check', method='POST', body=wrong).status_int == 400
    assert ask(app, '/check').status_int == 405 and len(seen) == 1


def test_a_missing_model_is_a_503_and_is_tried_again(app, monkeypatch):
    desk = use(monkeypatch, None)

    def broken():
        raise OSError('no network')
    desk.make = broken
    assert ask(app, '/ready').status_int == 503
    reply = ask(app, '/check', method='POST', body=PHOTO)
    assert reply.status_int == 503 and 'network' not in reply.text
    desk.make = lambda: lambda photo: {'kind': 'bare'}
    assert ask(app, '/check', method='POST', body=PHOTO).json == {'kind': 'bare'}


def test_a_full_waiting_room_answers_at_once_and_empties():
    gate, busy = threading.Event(), []

    def slow(photo):
        gate.wait(10)
        return {}
    desk = spot.Desk(lambda: slow)
    threads = [threading.Thread(target=lambda: busy.append(desk.check(PHOTO))) for _ in range(spot.WAITING_ROOM)]
    for thread in threads:
        thread.start()
    while desk.waiting < spot.WAITING_ROOM:
        pass
    with pytest.raises(spot.Busy):
        desk.check(PHOTO)
    gate.set()
    for thread in threads:
        thread.join(10)
    assert len(busy) == spot.WAITING_ROOM and desk.waiting == 0 and desk.check(PHOTO) == {}


def test_the_model_is_loaded_once_even_when_everyone_asks_together():
    made = []

    def make():
        made.append(1)
        return lambda photo: {}
    desk = spot.Desk(make)
    threads = [threading.Thread(target=desk.ready) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
    assert made == [1]
