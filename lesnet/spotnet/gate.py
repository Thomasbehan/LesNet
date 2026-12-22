"""Pictures that are and are not a spot, for the part that turns a photo away."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image, ImageFilter

from lesnet.spotnet.photos import middle


def pictures(spots, objects, size, threads=8):
    """[(what it shows, whose it is, pixels)]. Both lists hold (whose it is, file).

    Spot photos come back as photos of a screen, as photos by a poorer camera, and as plain skin cut from their corners.
    """
    jobs = [('spot', *s, k) for k, s in enumerate(spots)] + [('object', *o, k) for k, o in enumerate(objects)]
    with ThreadPoolExecutor(threads) as pool:
        return [row for rows in pool.map(lambda job: around(*job, size), jobs) for row in rows]


def around(what, name, path, k, size):
    """Everything made from one file."""
    image = Image.open(path).convert('RGB')
    out = [(what, name, np.asarray(middle(image, size)))] if what == 'object' else []
    if what == 'spot' or k % 3 == 0:
        for grid, called in ((True, 'screen'), (False, what)):
            shown = screen(image, np.random.default_rng((k, what == 'spot')), grid=grid)
            out.append((called, name, np.asarray(middle(shown, size))))
    if what == 'spot':
        w, h = image.size
        s = int(min(w, h) * .27)
        for x, y in ((0, 0), (w - s, h - s)):
            corner = image.crop((x, y, x + s, y + s))
            grey = np.asarray(corner.convert('L'))
            if grey.std() < 16 and grey.mean() > 50:                  # even and lit: skin, and not a shadow or a ruler
                out.append(('bare', name, np.asarray(middle(corner, size))))
    return out


def screen(image, rng, side=1024, grid=True):
    """The picture shown on a display and photographed again: colour stripes, tilt, a second camera's blur and noise.

    Without `grid`, everything but the display: a gate that never saw that takes any soft or tinted photo for a screen.
    """
    k = int(rng.choice([2, 3, 4]))
    a = np.asarray(middle(image, side // k), 'f4') / 255
    a = np.repeat(np.repeat(a, k, 0), k, 1)
    n = len(a)
    if grid:
        stripes = np.full((n, n, 3), .35, 'f4')
        for c in range(3):
            stripes[:, (np.arange(n) % k) * 3 // k == c, c] = 1
        if k >= 3:
            stripes[np.arange(n) % k == k - 1] *= .45
        a = a * stripes
    light = max(.25, float(np.asarray(image).mean() / 255))
    a = np.clip(a / a.mean() * light, 0, 1) ** rng.uniform(.8, 1.1)
    a = np.clip(a * np.array([rng.uniform(.88, 1), 1, rng.uniform(1, 1.15)]), 0, 1)
    shown = Image.fromarray((a * 255).astype('u1')).rotate(rng.uniform(-12, 12), Image.BICUBIC)
    c, z = int(n * .12), int(rng.uniform(380, 900))
    shown = shown.crop((c, c, n - c, n - c)).filter(ImageFilter.GaussianBlur(rng.uniform(.2, .9)))
    d = np.asarray(shown.resize((z, z), Image.BILINEAR), 'f4') + rng.normal(0, rng.uniform(1, 4), (z, z, 3))
    return Image.fromarray(np.clip(d, 0, 255).astype('u1'))
