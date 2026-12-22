"""The website's checker: what it accepts, what it answers, and that a photo never outlives its answer."""
import json
import sys
import threading
import types

import numpy as np
import pytest
from pyramid.request import Request

import lesnet
from lesnet import serve, site, spot

PHOTO = bytes(spot.PHOTO_BYTES)
NAMES = ['bcc', 'scc', 'mel', 'ak', 'nevus', 'sebk', 'other']


class Session:
    """Stands in for the network: 4 patches, the last of which speaks for melanoma and counts for most."""

    say = np.zeros((4, 7), 'f4')
    say[3, 2], say[:, 4] = 5, 1
    where = np.array([[.1, .4], [.1, .4], [.1, .1], [.7, .1]], 'f4')
    feat = np.array([2, .5, 0, 0], 'f4')

    def run(self, _, feed):
        self.seen = feed['image']
        assert self.seen.shape == (1, 3, spot.SIDE, spot.SIDE) and self.seen.dtype == np.float32
        return [self.say[None], self.where[None], self.feat[None]]


@pytest.fixture
def make(tmp_path, monkeypatch):
    cuts = {'gen': {'check': 0.5, 'soon': 3}, 'mel': {'check': 0.4, 'soon': 2}}
    made = {
        **cuts, 'derm': {**cuts, 'temperature': 1.0}, 'dx': {'classes': NAMES},
        'gate': {'w': [[1, 0, 0, 0], [0, 0, 0, 0], [0, 1, 0, 0]], 'b': [0, 0, 0],
                 'classes': ['spot', 'bare', 'screen'], 't': 0.5},
        'version': 'spot-0', 'mu': [0, 0, 0, 1], 'same': 0.8, 'screen': 1.5,
    }
    session = Session()
    monkeypatch.setitem(sys.modules, 'onnxruntime', types.SimpleNamespace(
        SessionOptions=types.SimpleNamespace, InferenceSession=lambda *_, **__: session))

    def build(**change):
        (tmp_path / 'heads.json').write_text(json.dumps({**made, **change}))
        return spot.Checker(str(tmp_path))
    build.session = session
    return build


Y = np.array([0, 0, 3.5, 0, 1, 0, 0])                                  # .7 x 5 for melanoma, 1 for a mole


def test_the_answer_is_what_the_patches_say_added_up(make):
    reply = make()(PHOTO)
    assert reply['dx'] == pytest.approx(Y)
    assert reply['gen'] == pytest.approx(np.log(np.exp(Y[:4]).sum() / np.exp(Y[4:]).sum()))
    assert reply['mel'] == pytest.approx(3.5 - np.log(np.exp(np.delete(Y, 2)).sum()))
    assert reply['kind'] == 'spot'
    assert reply['spot'] == pytest.approx(np.exp(2) / (np.exp(2) + 1 + np.exp(0.5)), abs=1e-4)
    assert np.linalg.norm(reply['id']) == pytest.approx(1, abs=1e-3)
    json.dumps(reply)


def test_the_patch_that_raised_the_score_is_the_one_shown(make):
    focus = make()(PHOTO)['focus']
    assert len(focus) == 4 and np.argmax(focus) == 3 and focus[3] > 0 > focus[0]


def test_colours_reach_the_network_in_order(make):
    photo = np.zeros((spot.SIDE, spot.SIDE, 3), 'u1')
    photo[0, 1] = 255, 51, 0
    make()(photo.tobytes())
    assert make.session.seen[0, :, 0, 1] == pytest.approx([1, .2, 0])


def test_a_photo_that_is_no_spot_says_what_it_looks_like(make):
    gate = {'w': [[0, 0, 0, 0], [0, 0, 0, 0], [0, 9, 0, 0]], 'b': [0, 0, 0], 'classes': ['spot', 'bare', 'screen'],
            't': 0.5}
    checker = make(gate=gate)
    assert checker(PHOTO)['kind'] == 'screen'
    reply = spot.Predictor(checker, threading.Lock()).predict(np.zeros((9, 12, 3), 'u1'))
    assert (reply['triage'], reply['valid_image'], reply['reason']) == ('abstain', False, 'out_of_distribution')


def test_the_cut_offs_come_with_the_model_and_nothing_else_does(make):
    assert make().rules == {
        'gen': {'check': 0.5, 'soon': 3}, 'mel': {'check': 0.4, 'soon': 2},
        'dx': {'classes': NAMES[:6], 'more': NAMES[6:]}, 'version': 'spot-0', 'same': 0.8, 'screen': 1.5}


def test_a_page_from_the_last_release_is_only_told_of_conditions_it_can_describe(make):
    dx = make().rules['dx']
    assert len(dx['classes']) == 6 and dx['classes'] + dx['more'] == NAMES


@pytest.mark.parametrize('check, soon, triage', [(0.5, 3, 'refer'), (0.5, 1, 'urgent'), (8, 9, 'reassure')])
def test_predict_uses_the_same_network_with_its_own_cut_offs(make, check, soon, triage):
    cut = {'check': check, 'soon': soon}
    predictor = spot.Predictor(make(derm={'gen': cut, 'mel': cut, 'temperature': 1.0}), threading.Lock())
    reply = predictor.predict(np.zeros((300, 400, 3), 'u1'))
    assert reply['triage'] == triage and reply['valid_image']
    assert reply['p_malignant'] == pytest.approx(np.exp(Y[:3]).sum() / np.exp(Y).sum())
    assert sum(reply['probabilities'].values()) == pytest.approx(1)
    assert [f['label'] for f in reply['fine_predictions']][:2] == ['mel', 'nevus']
    assert [predictor.bucket_of[n] for n in NAMES] == ['malignant'] * 3 + ['not_sure'] + ['benign'] * 3
    json.dumps(reply)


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
