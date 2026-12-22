"""Train the network, and average several runs into one."""
import copy
import math
import os
import time
import zlib

import numpy as np
import torch

from lesnet.spotnet import score
from lesnet.spotnet.net import SpotNet, groups, tree_loss


def precision():
    return torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16


def aside(rows, fold, of):
    """Whether each photo is of a person this fold keeps out. Only val and clinic2 take turns; train always stays in."""
    return np.array([r['set'] != 'train' and zlib.crc32(r['patient'].encode()) % of == fold for r in rows])


@torch.no_grad()
def answers(model, photos, rows, size):
    """Raw scores, one row per photo."""
    model.eval()
    out = []
    for x in photos.plain(rows, size):
        with torch.autocast('cuda', precision()):
            out.append(model(x).float().cpu())
    return torch.cat(out).numpy()


def train(photos, rows, size=256, batch=64, steps=1800, rate=5e-5, smooth=.05, start=0, seed=0):
    """`start` fixes the untrained readout, `seed` the order of the photos. Runs that share a start can be averaged."""
    torch.manual_seed(start)
    model = SpotNet(size=size).cuda()
    torch.manual_seed(seed)
    np.random.seed(seed)
    steady = copy.deepcopy(model).eval().requires_grad_(False)       # a running average, which is what is kept
    opt = torch.optim.AdamW(groups(model), lr=rate, betas=(.9, .98), fused=True)
    scaler = torch.amp.GradScaler('cuda', enabled=precision() == torch.float16)
    began, average = time.time(), None
    for k, (x, ok) in enumerate(photos.varied(rows, size, batch, steps, seed)):
        warm = min(1, (k + 1) / (.08 * steps)) * (.5 + .5 * math.cos(math.pi * k / steps))
        for g in opt.param_groups:
            g['lr'] = rate * g['scale'] * warm
        model.train()
        with torch.autocast('cuda', precision()):
            y = model(x).float()
        loss = (1 - smooth) * tree_loss(y, ok) - smooth * y.log_softmax(-1).mean()
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            keep = min(.998, (k + 1) / (k + 20))
            torch._foreach_lerp_(list(steady.state_dict().values()), list(model.state_dict().values()), 1 - keep)
        average = loss.item() if average is None else .98 * average + .02 * loss.item()
        if (k + 1) % 300 == 0:
            print(f'{k + 1:5d}  loss {average:.3f}  {(k + 1) * batch / (time.time() - began):.0f} photos/s', flush=True)
    return steady


def save(model, path, **about):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    torch.save({'model': {k: v.half() for k, v in model.state_dict().items()}, **about}, path)


def load(path):
    saved = torch.load(path, map_location='cpu', weights_only=False)
    model = SpotNet(size=saved['size'], pretrained=False)
    model.load_state_dict({k: v.float() for k, v in saved['model'].items()})
    return model.eval(), saved


def mean_of(paths):
    """One network whose weights are the mean of several runs' weights."""
    model, saved = zip(*(load(p) for p in paths))
    if len({s['start'] for s in saved}) > 1 or len({s['fold'] for s in saved}) > 1:
        raise ValueError('only runs with the same start, trained on the same people, can be averaged')
    states = [m.state_dict() for m in model]
    model[0].load_state_dict({k: torch.stack([s[k] for s in states]).mean(0) for k in states[0]})
    return model[0], saved[0]


def run(photos, out, name, fold='', final=False, start=0, seeds=(0,), **options):
    """Train on `train` (and with `fold` or `final`, on more), average over `seeds`, score, and save."""
    rows = photos.pick('train', *(('val', 'clinic2') if fold or final else ()))
    left = []
    if fold:
        i, of = map(int, fold.split('/'))
        out_of_it = aside(rows, i, of)
        left = [r for r, o in zip(rows, out_of_it) if o and r['kind'] != 'tile']
        rows = [r for r, o in zip(rows, out_of_it) if not o]
    elif not final:
        left = photos.pick('clinic2')
    print(name, 'learns from', len(rows), 'photos', flush=True)
    size, paths = options.get('size', 256), []
    for seed in seeds:
        paths.append(os.path.join(out, f'{name}-{seed}.pt'))
        save(train(photos, rows, start=start, seed=seed, **options), paths[-1], size=size, start=start, fold=fold)
    model, _ = mean_of(paths)
    save(model, os.path.join(out, f'{name}.pt'), size=size, start=start, fold=fold)
    if left:
        y = answers(model.cuda(), photos, left, size)
        np.savez(os.path.join(out, f'{name}-aside.npz'), id=[r['id'] for r in left], y=y)
        print(name, 'on people it never saw', score.report(torch.tensor(y).softmax(-1).numpy(), left), flush=True)
