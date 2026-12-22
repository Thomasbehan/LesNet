"""Turn a trained network into the files the app loads: its graph and weights, and `heads.json`.

`heads.json` holds what is measured after training: the cut-offs, the gate that turns a photo away, and how alike two
photos of one spot are.
"""
import collections
import glob
import json
import os

import numpy as np
import torch
from torch import nn

from lesnet.spotnet import score
from lesnet.spotnet.gate import pictures
from lesnet.spotnet.train import precision

SCREEN = 2.57                                                         # a screen's grid, found by engine.js


@torch.no_grad()
def look(model, batches):
    """Scores and descriptions, the way the app gets them."""
    y, feat = [], []
    for x in batches:
        with torch.autocast('cuda', precision()):
            say, where, f = model.parts(x)
        y.append((where[..., :1].float() * say.float()).sum(1).cpu())
        feat.append(f.float().cpu())
    return torch.cat(y).numpy().astype('f8'), torch.cat(feat).numpy().astype('f8')


def pile(a):
    top = a.max(-1, keepdims=True)
    return np.log(np.exp(a - top).sum(-1)) + top[..., 0]


def odds(y):
    """Log-odds of any cancer or pre-cancer, and of melanoma. The same sums as Checker.weigh in lesnet/spot.py."""
    return pile(y[:, :4]) - pile(y[:, 4:]), y[:, 2] - pile(np.delete(y, 2, 1))


def at_share(v, share, weight):
    """The value that leaves `share` of the weight below it."""
    i = np.argsort(v)
    return float(v[i][np.searchsorted(np.cumsum(weight[i]) / weight.sum(), share)])


def soften(y, rows, weight=None):
    """What to divide the scores by so that "80%" is right 80 times in 100. Counts spots with one named condition."""
    named = [i for i, r in enumerate(rows) if len(r['y']) == 1]
    t, z = np.array([rows[i]['y'][0] for i in named]), y[named]
    w = np.ones(len(named)) if weight is None else weight[named]
    grid = np.linspace(.5, 4, 176)
    miss = [np.average(pile(z / g) - z[np.arange(len(t)), t] / g, weights=w) for g in grid]
    return float(grid[np.argmin(miss)])


def each_source_equal(rows):
    _, where, count = np.unique([f"{r['by']}|{r['wide']}" for r in rows], return_inverse=True, return_counts=True)
    return 1 / count[where]


def phone_cuts(y, rows, alone=(.55, .625), rush=.95):
    """Leave a set share of harmless spots alone, on average over the sources that sent any.

    Beware: one of those sources sent over a thousand very easy photos, which flatters the average. At every other
    hospital, and in the final test, these cut-offs leave about 30% alone, not 55%. See docs/own-model.md.
    """
    harmless, key = score.labels(rows) == 0, np.array([f"{r['by']}|{r['set']}" for r in rows])
    weight = np.zeros(len(rows))
    for k in np.unique(key[harmless]):
        i = harmless & (key == k)
        if i.sum() >= 20:
            weight[i] = 1 / i.sum()
    return {k: {'check': at_share(v, a, weight), 'soon': at_share(v, rush, weight)}
            for k, v, a in zip(('gen', 'mel'), odds(y), alone)}


def dermoscope_cuts(y, rows, catch=.94, rush=(.95, .97)):
    """Each detector catches 94 in 100 on its own; together they catch more. Also evens out how sure it claims to be."""
    label, melanoma = score.labels(rows), np.array([r['y'] == [2] for r in rows])
    out = {k: {'check': float(np.quantile(v[sick], 1 - catch)), 'soon': float(np.quantile(v[label == 0], r))}
           for k, v, sick, r in zip(('gen', 'mel'), odds(y), (label == 1, melanoma), rush)}
    return {**out, 'temperature': soften(y, rows)}


class Lines:
    """Multinomial logistic regression, solved on the graphics card if there is one."""

    def __init__(self, x, y, weight, strength=.01):
        self.classes, t = np.unique(y, return_inverse=True)
        self.mean, self.scale = x.mean(0), x.std(0) + 1e-9
        on = 'cuda' if torch.cuda.is_available() else 'cpu'
        x, t, w = (torch.tensor(v, device=on) for v in ((x - self.mean) / self.scale, t, weight / weight.mean()))
        lines = torch.zeros(len(self.classes), x.shape[1] + 1, dtype=torch.float64, device=on, requires_grad=True)
        opt = torch.optim.LBFGS([lines], max_iter=500, history_size=20, tolerance_grad=1e-4,
                                line_search_fn='strong_wolfe')

        def loss():
            opt.zero_grad()
            each = nn.functional.cross_entropy(x @ lines[:, :-1].T + lines[:, -1], t, reduction='none')
            value = strength * (w * each).sum() + lines[:, :-1].pow(2).sum() / 2
            value.backward()
            return value
        opt.step(loss)
        lines = lines.detach().cpu().numpy()
        self.w = lines[:, :-1] / self.scale
        self.b = lines[:, -1] - self.w @ self.mean

    def __call__(self, x):
        z = x @ self.w.T + self.b
        z = np.exp(z - z.max(1, keepdims=True))
        return z / z.sum(1, keepdims=True)


def fit_gate(feat, label, home, phone, refuse=.03):
    """Spot, or what else? `home` is where each picture came from, and `phone` marks real phone photos of spots.

    A gate can take one hospital's look for "a real photo" and turn the others away, and a user is always from
    somewhere new. So every figure here comes from a gate that never saw that hospital, and the limit is the one at
    which the worst hospital has `refuse` of its photos refused.
    """
    places = [k for k, n in collections.Counter(home[phone]).items() if n >= 90]
    others = np.random.default_rng(0).permutation(np.setdiff1d(home, places))
    fold = {k: i % len(places) for i, k in enumerate([*places, *others])}
    fold = np.array([fold[k] for k in home])
    key = np.array([f'{a}: {b}' if p else a for a, b, p in zip(label, home, phone)])
    count = collections.Counter(key)
    weight = np.array([count[k] ** -.5 for k in key])                 # every hospital counts, however few it sent
    sure = np.zeros(len(label))
    for f in range(len(places)):
        lines = Lines(feat[fold != f], label[fold != f], weight[fold != f])
        sure[fold == f] = lines(feat[fold == f])[:, list(lines.classes).index('spot')]
    limit = min(float(np.quantile(sure[phone & (home == k)], refuse)) for k in places)
    lines = Lines(feat, label, weight)
    print(f'gate: limit {limit:.3f}')
    for k, n in count.items():
        print(f'  {k}: {(sure[key == k] < limit).mean():.3f} refused of {n}')
    return {'classes': [str(c) for c in lines.classes], 'w': rounded(lines.w), 'b': rounded(lines.b), 't': limit}


def same_spot(feat, rows, miss=5):
    """How alike two photos of one spot are, against photos of two people."""
    centre = feat.mean(0)
    z = feat - centre
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    by = collections.defaultdict(list)
    for i, r in enumerate(rows):
        by[r['lesion']].append(i)
    same = np.array([z[v[a]] @ z[v[b]] for v in by.values() for a in range(len(v)) for b in range(a)])
    pairs = np.random.default_rng(0).choice(len(rows), (20000, 2))
    other = np.array([z[a] @ z[b] for a, b in pairs if rows[a]['patient'] != rows[b]['patient']])
    limit = float(np.percentile(same, miss))
    print(f'same spot: {len(same)} pairs, AUC {score.auc(same, other):.3f}, limit {limit:.3f}, '
          f'{(other < limit).mean():.2f} of different spots caught')
    return {'mu': rounded(centre), 'same': limit}


def rounded(v):
    return [rounded(x) for x in v] if np.ndim(v) > 1 else [float(f'{x:.6g}') for x in v]


class Parts(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image):
        return self.model.parts(image)


def export(model, size, folder):
    """The graph with its weights beside it. Returns the worst difference from the network itself on a random photo."""
    import onnxruntime as ort
    model, x = Parts(model.cpu().float().eval()).eval(), torch.rand(1, 3, size, size)
    path = os.path.join(folder, 'model.onnx')
    with torch.no_grad():
        want = [v.numpy() for v in model(x)]
        torch.onnx.export(model, (x,), path, input_names=['image'], output_names=['say', 'where', 'feat'],
                          opset_version=18, dynamo=True, external_data=True, verbose=False)
    got = ort.InferenceSession(path, providers=['CPUExecutionProvider']).run(None, {'image': x.numpy()})
    return max(float(np.abs(a - b).max()) for a, b in zip(got, want))


def tell(name, y, rows, cuts):
    (gen, mel), label = odds(y), score.labels(rows)
    flag, soon = ((gen >= cuts['gen'][k]) | (mel >= cuts['mel'][k]) for k in ('check', 'soon'))
    melanoma = np.array([r['y'] == [2] for r in rows])
    for what, i in (('cancers', label == 1), ('melanomas', melanoma), ('harmless', label == 0)):
        print(f'{name}: {what} flagged {flag[i].mean():.3f}, soon {soon[i].mean():.3f} of {i.sum()}')


def some(rows, most, rng):
    """At most `most` photos, no two of one spot."""
    one = {rows[i]['lesion']: rows[i] for i in rng.permutation(len(rows))}
    return list(one.values())[:most]


def ship(model, photos, kept_aside, unseen, objects, folder, size=256):
    """`kept_aside`: {photo id: scores} from networks that never saw that person, and `unseen` from a network that never
    saw that hospital either, which is every user's case. `objects`: files of everyday photos.
    """
    os.makedirs(folder, exist_ok=True)
    clinic = [r for r in photos.pick('clinic2', 'val', kind='clinic') if r['id'] in kept_aside]
    derm = [r for r in photos.pick('val', kind='derm') if r['id'] in kept_aside]
    y, yd = (np.stack([kept_aside[r['id']] for r in rows]).astype('f8') for rows in (clinic, derm))
    cuts, derm_cuts = phone_cuts(y, clinic), dermoscope_cuts(yd, derm)
    new = [r for r in photos.pick('clinic2') if r['id'] in unseen]
    softer = soften(np.stack([unseen[r['id']] for r in new]).astype('f8'), new, each_source_equal(new))
    print(f'percentages softened by {softer:.2f}')
    tell('phone photos', y, clinic, cuts)
    tell('dermoscope photos', yd, derm, derm_cuts)

    model, rng = model.cuda(), np.random.default_rng(0)
    known = photos.pick('train', kind='clinic')
    _, own = look(model, photos.plain(known, size))
    shown = known + clinic + some(derm, 1500, rng)
    _, real = look(model, photos.plain(shown, size))
    made_from = some(known, 700, rng) + some(clinic, 1100, rng)
    label, home, x = zip(*pictures([(r['by'], photos.path(r)) for r in made_from],
                                   [(os.path.basename(p), p) for p in objects], size))
    _, made = look(model, (torch.from_numpy(np.stack(x[i:i + 128])).cuda().permute(0, 3, 1, 2).float() / 255
                           for i in range(0, len(x), 128)))
    gate = fit_gate(np.r_[real, made], np.array([*['spot'] * len(shown), *label]),
                    np.array([*(r['by'] for r in shown), *home]),
                    np.array([*(r['kind'] == 'clinic' for r in shown), *[False] * len(label)]))
    heads = {'version': os.path.basename(os.path.normpath(folder)), **cuts, 'derm': derm_cuts,
             'dx': {'classes': list(score.NAMES), 'temperature': softer}, 'gate': gate, **same_spot(own, known),
             'screen': SCREEN}
    with open(os.path.join(folder, 'heads.json'), 'w', encoding='utf-8') as handle:
        json.dump(heads, handle)
    apart = export(model, size, folder)
    if apart > .01:
        raise RuntimeError(f'the exported graph answers differently from the network, by {apart:.4f}')


def files(folder):
    return sorted(p for p in glob.glob(os.path.join(folder, '**', '*.*'), recursive=True)
                  if p.lower().endswith(('.jpg', '.jpeg', '.png')))
