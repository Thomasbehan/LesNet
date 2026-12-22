"""Loading: JPEG decoding on processor threads, colour changes on the graphics card."""
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from lesnet.spotnet.net import LEAVES

KINDS = {'clinic': 0, 'derm': 1, 'tile': 2}
MIX = (.42, .46, .12)                                                 # the share of each kind in what is trained on
LONGEST = 1.34                                                        # a photo is cut to at most this shape


class Photos:
    """The photos `archive.build` fetched, and threads to read them."""

    def __init__(self, folder, threads=10):
        with open(os.path.join(folder, 'photos.json'), encoding='utf-8') as handle:
            self.rows = json.load(handle)
        self.folder, self.pool = os.path.join(folder, 'photos'), ThreadPoolExecutor(threads)

    def pick(self, *sets, kind=None):
        return [r for r in self.rows if r['set'] in sets and (kind is None or r['kind'] == kind)]

    def path(self, row):
        return row.get('path') or os.path.join(self.folder, row['id'] + '.jpg')

    def read(self, row, side):
        """Decode at about the size needed, and cut a long photo to its middle."""
        image = Image.open(self.path(row))
        image.draft('RGB', (side, side))
        image = image.convert('RGB')
        w, h = image.size
        s = int(LONGEST * min(w, h))
        if max(w, h) > s:
            image = image.crop(((w - s) // 2, 0, (w + s) // 2, h) if w > h else (0, (h - s) // 2, w, (h + s) // 2))
        return image

    def square(self, row, size):
        return np.asarray(middle(self.read(row, size), size))

    def plain(self, rows, size, batch=128):
        """Batches of whole photos in order, 0 to 1, for scoring. A few batches are read ahead."""
        def start(i):
            return [self.pool.submit(self.square, r, size) for r in rows[i:i + batch]]
        ahead = [start(i) for i in range(0, min(len(rows), 4 * batch), batch)]
        for i in range(0, len(rows), batch):
            x = np.stack([job.result() for job in ahead.pop(0)])
            if i + 4 * batch < len(rows):
                ahead.append(start(i + 4 * batch))
            yield torch.from_numpy(x).cuda(non_blocking=True).permute(0, 3, 1, 2).float() / 255

    def varied(self, rows, size, batch, steps, seed=0):
        """Batches for training: (photos, the conditions each label allows)."""
        chance, masks = sampling(rows), allowed(rows)
        kinds, rng = torch.tensor([KINDS[r['kind']] for r in rows]), np.random.default_rng(seed)

        def make(ids, key):
            own = np.random.default_rng(key)
            return np.stack([vary(self.read(rows[i], int(size * 1.3)), size, own) for i in ids])

        def start(k):
            ids = rng.choice(len(rows), batch, p=chance)
            return ids, [self.pool.submit(make, part, (seed, k, j)) for j, part in enumerate(np.array_split(ids, 10))]
        ahead = [start(k) for k in range(5)]
        for k in range(steps):
            ids, jobs = ahead.pop(0)
            x = torch.from_numpy(np.concatenate([job.result() for job in jobs])).pin_memory().cuda(non_blocking=True)
            x = x.permute(0, 3, 1, 2).float() / 255
            if k + 5 < steps:
                ahead.append(start(k + 5))
            yield colour(swap_light(x, kinds[ids].cuda())), masks[ids].cuda()


def middle(image, size):
    w, h = image.size
    s = min(w, h)
    box = (w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2
    return image.crop(box).resize((size, size), Image.BICUBIC)


def allowed(rows):
    m = torch.zeros(len(rows), len(LEAVES), dtype=torch.bool)
    for i, r in enumerate(rows):
        m[i, r['y']] = True
    return m


def sampling(rows, mix=MIX, power=.6):
    """Even out kinds of photo and conditions, and stop a spot photographed ten times from counting ten times."""
    kind = np.array([KINDS[r['kind']] for r in rows])
    leaf = np.array([r['y'][0] if len(r['y']) == 1 else 7 + (r['y'][0] > 2) for r in rows])
    _, where, count = np.unique([r['lesion'] for r in rows], return_inverse=True, return_counts=True)
    w = count[where] ** -.5
    for k, share in enumerate(mix):
        m = kind == k
        for c in np.unique(leaf[m]):
            n = m & (leaf == c)
            w[n] *= w[n].sum() ** (power - 1)
        if m.any():
            w[m] *= share / w[m].sum()
    return w / w.sum()


def vary(image, size, rng, small=.35):
    """Random crop, turn, flip and stretch, in one resampling step."""
    w, h = image.size
    s = min(w, h) * math.sqrt(rng.uniform(small, 1.15))
    stretch = math.exp(rng.uniform(-.2, .2))
    turn = rng.uniform(0, 2 * math.pi) if rng.random() < .7 else 0.
    sx, sy = s * stretch / size, s / stretch / size
    slack = max(0., 1 - s / max(w, h))
    cx, cy = w / 2 + rng.uniform(-.5, .5) * w * slack * .7, h / 2 + rng.uniform(-.5, .5) * h * slack * .7
    if rng.random() < .5:
        sx = -sx
    c, d = math.cos(turn), math.sin(turn)
    m = (c * sx, -d * sy, cx - (c * sx - d * sy) * size / 2, d * sx, c * sy, cy - (d * sx + c * sy) * size / 2)
    # corners that a turn leaves empty are filled with the photo's own edge colour, not black
    edge = np.asarray(image.resize((8, 8), Image.BILINEAR))
    fill = tuple(int(v) for v in np.concatenate([edge[0], edge[-1], edge[:, 0], edge[:, -1]]).mean(0))
    return np.asarray(image.transform((size, size), Image.AFFINE, m, Image.BILINEAR, fillcolor=fill))


def colour(x, strength=.7):
    """Different phones, lamps and skin: gain per channel, brightness, contrast, saturation, gamma, blur and noise."""
    n, dev, s = len(x), x.device, x.shape[-1]

    def about_one(a, channels=1):
        return 1 + strength * a * (2 * torch.rand(n, channels, 1, 1, device=dev) - 1)
    x = x.clamp(1e-3, 1) ** about_one(.3)
    x = x * about_one(.15, 3) * about_one(.25)
    mean = x.mean((1, 2, 3), keepdim=True)
    x = (x - mean) * about_one(.3) + mean
    grey = x.mean(1, keepdim=True)
    x = (x - grey) * about_one(.4) + grey
    uneven = F.interpolate(torch.randn(n, 1, 3, 3, device=dev), (s, s), mode='bicubic', align_corners=True)
    x = x * (1 + strength * .1 * uneven * (torch.rand(n, 1, 1, 1, device=dev) < .5))
    soft = torch.rand(n, 1, 1, 1, device=dev) < .3
    if soft.any():
        less = F.interpolate(x, scale_factor=1 / int(np.random.choice([2, 3])), mode='area')
        x = torch.where(soft, F.interpolate(less, (s, s), mode='bilinear'), x)
    return (x + torch.randn_like(x) * .03 * torch.rand(n, 1, 1, 1, device=dev)).clamp(0, 1)


def swap_light(x, kind, p=.3, top=.06):
    """Give a photo the overall colour and light of another kind of photo while keeping its structure."""
    n, s = len(x), x.shape[-1]
    j = torch.randperm(n, device=x.device)
    k = (torch.rand(n, device=x.device) < p) & (kind != kind[j])
    if not k.any():
        return x
    a, b = (torch.fft.rfft2(v.float(), norm='ortho') for v in (x[k], x[j][k]))
    r = max(1, int(s * top * float(torch.rand(1)) * .25))
    much = .7 * torch.rand(len(a), 1, 1, 1, device=x.device)
    size = a.abs().clone()
    for rows in (slice(0, r), slice(-r, None)):
        size[:, :, rows, :r] = (1 - much) * size[:, :, rows, :r] + much * b.abs()[:, :, rows, :r]
    x = x.clone()
    x[k] = torch.fft.irfft2(torch.polar(size, a.angle()), s=(s, s), norm='ortho').clamp(0, 1).to(x.dtype)
    return x
