"""Checks one photo of a spot for the website.

A photo arrives as bare pixels, lives in memory while it is scored, and is never written anywhere or logged.
"""
import json
import os
import threading
import time

SIDE = 256                                     # the app sends SIDE x SIDE pixels, three bytes each, and nothing else
PHOTO_BYTES = SIDE * SIDE * 3
WAITING_ROOM = 8                               # more than this and a caller is told to come back, not left hanging


class Busy(Exception):
    """Too many photos are waiting."""


class Checker:
    def __init__(self, encoder_dir, heads_file):
        import numpy as np

        from lesnet.jepa.serve import shared_encoder
        with open(heads_file, encoding='utf-8') as handle:
            heads = json.load(handle)
        self.encoder = shared_encoder(encoder_dir)
        self.lines = {k: (np.asarray(heads[k]['w'], 'f8'), np.asarray(heads[k]['b'], 'f8'))
                      for k in ('gen', 'mel', 'dx', 'gate')}
        self.check = {k: heads[k]['check'] for k in ('gen', 'mel')}
        self.gate, self.centre = heads['gate'], np.asarray(heads['mu'], 'f8')
        # The cut-offs belong to this model, so they go to the app from here and can never be out of step with it.
        self.rules = {'gen': _cuts(heads['gen']), 'mel': _cuts(heads['mel']), 'dx': {'classes': heads['dx']['classes']},
                      'same': heads['same'], 'screen': heads['screen']}
        self.np = np

    def __call__(self, photo):
        from PIL import Image

        from lesnet.jepa.serve import _eval_np
        np, started = self.np, time.perf_counter()
        pixels = np.frombuffer(photo, 'u1').reshape(SIDE, SIDE, 3)
        x = _eval_np(Image.fromarray(pixels), self.encoder.config)[None].astype('f4')
        tokens = self.encoder.session.run(None, {self.encoder.input_name: x})[0][0].astype('f8')
        mean = tokens.mean(0)
        gen, mel = (float(self.lines[k][0] @ mean + self.lines[k][1]) for k in ('gen', 'mel'))
        lead = 'mel' if mel - self.check['mel'] > gen - self.check['gen'] else 'gen'
        z = self.lines['gate'][0] @ mean + self.lines['gate'][1]
        share = np.exp(z - z.max())
        share = dict(zip(self.gate['classes'], share / share.sum()))
        what = 'spot' if share['spot'] >= self.gate['t'] else max((k for k in share if k != 'spot'), key=share.get)
        own = mean - self.centre
        return {
            'gen': gen, 'mel': mel, 'dx': (self.lines['dx'][0] @ mean + self.lines['dx'][1]).round(4).tolist(),
            'kind': what, 'spot': round(float(share['spot']), 4),
            'focus': (tokens @ self.lines[lead][0] + self.lines[lead][1]).round(3).tolist(),
            'id': (own / np.linalg.norm(own)).round(4).tolist(), 'ms': round((time.perf_counter() - started) * 1000),
        }


def _cuts(head):
    return {'check': head['check'], 'soon': head['soon']}


class Desk:
    """Loads the checker once, in the background, and lets one photo through at a time."""

    def __init__(self, make):
        self.make, self.checker, self.waiting = make, None, 0
        self.loading, self.turn, self.count = threading.Lock(), threading.Lock(), threading.Lock()

    def ready(self):
        with self.loading:
            if self.checker is None:
                self.checker = self.make()
        return self.checker

    def check(self, photo):
        if len(photo) != PHOTO_BYTES:
            raise ValueError(f'expected {PHOTO_BYTES} bytes of pixels')
        with self.count:
            if self.waiting >= WAITING_ROOM:
                raise Busy
            self.waiting += 1
        try:
            checker = self.ready()
            with self.turn:
                return checker(photo)
        finally:
            with self.count:
                self.waiting -= 1


def _make():
    from lesnet.config.model import ModelConfig
    from lesnet.models.bundle import ensure_bundle
    home = os.environ.get('LESNET_JEPA_HOME', 'models/jepa')
    encoder = os.environ.get('LESNET_JEPA_ARTIFACTS')
    if not encoder:
        encoder = ensure_bundle(ModelConfig.JEPA_URLS['small'], home, 'small', ['jepa_config.json'])
    heads = ensure_bundle(ModelConfig.SPOT_URL, home, ModelConfig.SPOT_VERSION, ['heads.json'])
    return Checker(encoder, os.path.join(heads, 'heads.json'))


desk = Desk(_make)


def answer(method, path, body):
    """The two addresses the app calls: (status, reply). /ready wakes the model; /check scores one photo."""
    try:
        if path == '/ready':
            return 200, desk.ready().rules
        if method != 'POST':
            return 405, {'why': 'post'}
        return 200, desk.check(body)
    except ValueError:
        return 400, {'why': 'pixels'}
    except Busy:
        return 503, {'why': 'busy'}
    except Exception:  # noqa: BLE001 - the app retries and explains; the reason belongs in the log, without the photo
        import logging
        logging.getLogger(__name__).exception('The spot checker is unavailable')
        return 503, {'why': 'unavailable'}
