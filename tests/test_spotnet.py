"""LesNet's own network: how photos are split and scored, and what is packed for the app."""
import collections
from pathlib import Path

import numpy as np
import pytest

from lesnet.spotnet import archive, score


def photo(i, by, patient, y, kind='clinic', free=True, wide=False):
    return {'id': f'P{i}', 'by': by, 'patient': patient, 'lesion': f'L{i}', 'y': y, 'kind': kind, 'free': free,
            'wide': wide}


@pytest.mark.parametrize('dx, want', [
    (['Malignant', 'Malignant melanocytic proliferations (Melanoma)', 'Melanoma Invasive'], [2]),
    (['Malignant', 'Malignant epidermal proliferations', "Squamous cell carcinoma in situ, Bowen's disease"], [1]),
    (['Malignant', None, None], [0, 1, 2]),
    (['Malignant', 'Collision tumor', 'Basal cell carcinoma and melanoma'], [0, 1, 2]),
    (['Indeterminate', 'Indeterminate epidermal proliferations', 'Solar or actinic keratosis'], [3]),
    (['Benign', 'Benign melanocytic proliferations', 'Nevus'], [4]),
    (['Benign', 'Benign epidermal proliferations', 'Seborrheic keratosis'], [5]),
    (['Benign', 'Benign soft tissue proliferations - Vascular', 'Hemangioma'], [6]),
    (['Benign', None, None], [4, 5, 6]),
    (['Indeterminate', None, None], None),
])
def test_a_diagnosis_allows_only_the_conditions_it_names(dx, want):
    assert archive.leaves(dx) == want


def test_no_person_is_in_two_sets_and_restricted_photos_are_only_tested_on():
    rng = np.random.default_rng(0)
    places = ['Universidade Federal do Espirito Santo (UFES)', 'Another hospital', 'A third']
    rows = [photo(i, places[i % 3], f'person{rng.integers(120)}', [4], kind=('clinic', 'derm')[i % 2],
                  free=bool(rng.random() < .8)) for i in range(900)]
    rows += [photo(900 + i, 'Test hospital', f'other{i % 20}', [2], free=False) for i in range(60)]
    out = archive.split(rows)
    sets = collections.defaultdict(set)
    for r in out:
        sets[r['patient']].add(r['set'])
    assert {len(s) for s in sets.values()} == {1}
    assert {r['set'] for r in out if not r['free']} == {'test'}
    assert not any(r['set'] == 'test' for r in out if r['free'])
    assert {r['by'] for r in out if not r['free']} == {'Test hospital'}      # the rest have open photos too
    assert {r['by'] for r in out if r['set'] in ('train', 'val') and r['kind'] == 'clinic'} == {places[0]}


def test_the_page_can_describe_every_condition():
    page = (Path(__file__).parents[1] / 'lesnet/static/app/app.js').read_text(encoding='utf-8')
    assert all(f'"{name}": [' in page for name in score.NAMES)


def test_auc_counts_ties_as_half():
    assert score.auc([1, 2], [0, 0]) == 1
    assert score.auc([1, 1], [1, 1]) == .5
    assert np.isnan(score.auc([], [1]))


def test_recognising_the_hospital_earns_nothing():
    rng = np.random.default_rng(1)
    sent = [('mostly sick', .9) if i % 2 else ('mostly well', .1) for i in range(2000)]
    rows = [photo(i, by, f'p{i}', [2] if rng.random() < share else [4]) for i, (by, share) in enumerate(sent)]
    sick = score.labels(rows) == 1
    p = np.full((len(rows), 7), .1)
    p[:, 2] = [.9 if r['by'] == 'mostly sick' else .1 for r in rows]
    assert score.auc(p[sick, 2], p[~sick, 2]) > .85                  # looks good if hospitals are mixed together
    assert score.report(p, rows) == {'cancer': .5, 'melanoma': .5}


def test_a_close_up_is_never_compared_with_a_wide_shot():
    rows = [photo(i, 'one', f'p{i}', [2] if i < 30 else [4], wide=i < 30) for i in range(60)]
    assert score.hospitals(rows) == {}


@pytest.fixture(scope='module')
def model():
    torch = pytest.importorskip('torch')
    pytest.importorskip('timm')
    from lesnet.spotnet.net import SpotNet
    torch.manual_seed(0)
    return SpotNet(size=64, pretrained=False).eval()


class TestNetwork:
    def test_the_answer_is_the_sum_of_what_the_patches_say(self, model):
        import torch
        x = torch.rand(2, 3, 64, 64)
        with torch.no_grad():
            say, where, feat = model.parts(x)
            y = model(x)
        assert say.shape == (2, 16, 7) and where.shape == (2, 16, 2) and feat.shape == (2, 384)
        assert torch.allclose(where.sum(1), torch.ones(2, 2), atol=1e-5)
        assert torch.allclose((where[..., :1] * say).sum(1), y, atol=1e-5)

    def test_every_weight_learns_and_the_readout_fastest(self, model):
        from lesnet.spotnet.net import groups
        found = groups(model)
        assert sum(len(g['params']) for g in found) == len(list(model.parameters()))
        rate = {id(p): g['scale'] for g in found for p in g['params']}
        assert rate[id(model.say[0].weight)] == max(rate.values())
        assert rate[id(model.trunk.blocks[0].attn.proj.weight)] < rate[id(model.trunk.blocks[-1].attn.proj.weight)]

    def test_a_vague_label_is_happy_with_any_condition_it_allows(self):
        torch = pytest.importorskip('torch')
        pytest.importorskip('timm')
        from lesnet.spotnet.net import tree_loss
        sure = torch.tensor([[-9., -9., -9., -9., 9., -9., -9.]])
        benign = torch.tensor([[False] * 4 + [True] * 3])
        assert tree_loss(sure, benign) < 1e-3
        assert tree_loss(sure, ~benign) > 10


class TestPacking:
    @pytest.fixture(autouse=True)
    def torch(self):
        pytest.importorskip('timm')
        return pytest.importorskip('torch')

    def test_each_person_is_kept_aside_exactly_once(self):
        from lesnet.spotnet.train import aside
        rows = [{'set': s, 'patient': f'{s}{i % 40}'} for s in ('train', 'val', 'clinic2') for i in range(80)]
        folds = np.array([aside(rows, k, 3) for k in range(3)])
        assert (folds.sum(0) == [r['set'] != 'train' for r in rows]).all()
        for k in range(3):
            out, kept = ({r['patient'] for r, o in zip(rows, folds[k]) if o == side} for side in (True, False))
            assert not out & kept

    def test_cut_offs_leave_the_asked_share_of_harmless_spots_alone(self):
        from lesnet.spotnet.ship import odds, phone_cuts
        rng = np.random.default_rng(0)
        rows = [{**photo(i, 'ab'[i % 2], f'p{i}', [4]), 'set': 'val'} for i in range(4000)]
        y = rng.normal(size=(4000, 7))
        cuts = phone_cuts(y, rows)
        gen, mel = odds(y)
        assert (gen < cuts['gen']['check']).mean() == pytest.approx(.55, abs=.01)
        assert (mel < cuts['mel']['check']).mean() == pytest.approx(.625, abs=.01)
        assert cuts['gen']['soon'] > cuts['gen']['check']

    def test_a_poor_camera_is_not_a_screen(self):
        from PIL import Image

        from lesnet.spotnet.gate import screen
        smooth = Image.fromarray(np.tile(np.linspace(90, 200, 300).astype('u1')[None, :, None], (300, 1, 3)))

        def fine(image):
            a = np.asarray(image.convert('L'), 'f4')
            return np.abs(np.diff(a, axis=1)).mean()
        shown, poor = (np.mean([fine(screen(smooth, np.random.default_rng(k), grid=grid)) for k in range(6)])
                       for grid in (True, False))
        assert shown > 1.2 * poor

    def test_the_gate_limit_comes_from_hospitals_it_never_saw(self, capsys):
        from lesnet.spotnet.ship import fit_gate
        rng = np.random.default_rng(0)
        spots, other = rng.normal(2, 1, (600, 6)), rng.normal(-2, 1, (300, 6))
        home = np.array([f'h{i % 3}' for i in range(600)] + [f'thing{i}' for i in range(300)])
        gate = fit_gate(np.r_[spots, other], np.array(['spot'] * 600 + ['object'] * 300), home,
                        np.array([True] * 600 + [False] * 300))
        assert gate['classes'] == ['object', 'spot'] and 0 < gate['t'] < 1
        told = capsys.readouterr().out
        assert all(float(line.split(': ')[2].split()[0]) <= .035 for line in told.splitlines() if ': h' in line)
