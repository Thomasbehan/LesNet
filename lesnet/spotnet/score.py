"""Scores that a hospital's habits cannot inflate.

In the open photos one hospital sends almost only harmless spots and another almost only cancers. A network can then
look good by recognising the hospital, or by telling a close-up from a wider shot. So a cancer is only ever compared
with harmless spots FROM THE SAME hospital in the SAME kind of photo.
"""
import numpy as np

# net.LEAVES, in the words the app looks up. Add new ones at the end: see KNOWN in lesnet/spot.py.
NAMES = ('basal cell carcinoma', 'squamous cell carcinoma', 'melanoma', 'actinic keratosis', 'nevus',
         'seborrheic keratosis', 'other harmless spot')


def auc(a, b):
    """How often a value from `a` is above one from `b`; ties count half."""
    if not len(a) or not len(b):
        return float('nan')
    a, b = np.asarray(a), np.sort(b)
    return float((np.searchsorted(b, a, 'left') + np.searchsorted(b, a, 'right')).mean() / 2 / len(b))


def labels(rows):
    """0 harmless, 1 cancer, 2 the one that can turn into cancer, -1 can't be said."""
    return np.array([0 if min(r['y']) > 3 else 1 if max(r['y']) < 3 else 2 if r['y'] == [3] else -1 for r in rows])


def hospitals(rows, least=15):
    """Hospitals that sent at least `least` cancers and `least` harmless spots of the same kind of photo."""
    y, out = labels(rows), {}
    key = np.array([f"{r['by']}|{r.get('wide', False)}" for r in rows])
    for k in np.unique(key):
        i = key == k
        if min((y[i] == 0).sum(), (y[i] == 1).sum()) >= least:
            out[k] = i
    return out


def fair(value, positive, harmless, places):
    """AUC inside each hospital, averaged by how many of the rarer side it has."""
    found = [(auc(value[g & positive], value[g & harmless]), min((g & positive).sum(), (g & harmless).sum()))
             for g in places.values()]
    found = [f for f in found if f[1]]
    return float(sum(a * n for a, n in found) / sum(n for _, n in found)) if found else float('nan')


def report(p, rows):
    """`p`: chances per condition, one row per photo."""
    y, places = labels(rows), hospitals(rows)
    melanoma = np.array([r['y'] == [2] for r in rows])
    return {'cancer': fair(p[:, :4].sum(1), y == 1, y == 0, places),
            'melanoma': fair(p[:, 2], melanoma, y == 0, places)}
