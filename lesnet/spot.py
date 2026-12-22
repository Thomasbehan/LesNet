"""Checks one photo of a spot, for the website and for /predict. Both use the one copy of LesNet's own network.

A photo arrives as bare pixels, lives in memory while it is scored, and is never written anywhere or logged.
"""
import json
import os
import threading
import time

SIDE = 256                                     # the app sends SIDE x SIDE pixels, three bytes each, and nothing else
PHOTO_BYTES = SIDE * SIDE * 3
CANCERS, MELANOMA = 4, 2                       # conditions 0-3 are cancers or can become one; 2 is melanoma
KNOWN = 6                                      # conditions that pages from version 5.2 can describe
WAITING_ROOM = 8                               # more than this and a caller is told to come back, not left hanging


class Busy(Exception):
    """Too many photos are waiting."""


class Checker:
    """The released network and the cut-offs that belong to it.

    The network answers patch by patch: `say` holds what each patch of the photo speaks for, one number per condition,
    and `where` how much each patch counts. Their product, added up, is the answer, so the patches that raised it can
    be shown exactly. `feat` describes the whole photo, for telling a spot from anything else and one from another.
    """

    def __init__(self, folder):
        import numpy as np
        import onnxruntime as ort
        with open(os.path.join(folder, 'heads.json'), encoding='utf-8') as handle:
            self.heads = heads = json.load(handle)
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        options.enable_cpu_mem_arena = False                           # hands memory back between photos
        self.session = ort.InferenceSession(os.path.join(folder, 'model.onnx'), options,
                                            providers=['CPUExecutionProvider'])
        self.gate = np.asarray(heads['gate']['w'], 'f8'), np.asarray(heads['gate']['b'], 'f8')
        self.centre = np.asarray(heads['mu'], 'f8')
        # The cut-offs belong to this model, so they go to the app from here and can never be out of step with it.
        self.rules = {k: heads[k] for k in ('version', 'gen', 'mel', 'same', 'screen')}
        # A returning visitor's first visit after a release runs the page from the release before (static/app/sw.js),
        # and that one cannot describe a condition added since. It only reads `classes`, so newer ones go in `more`.
        names = heads['dx']['classes']
        self.rules['dx'] = {**heads['dx'], 'classes': names[:KNOWN], 'more': names[KNOWN:]}
        self.np = np

    def look(self, pixels):
        """SIDE x SIDE x 3 bytes in; the answer, each patch's part in it and the description of the photo out."""
        x = pixels.transpose(2, 0, 1)[None].astype('f4') / 255
        say, where, feat = (v[0].astype('f8') for v in self.session.run(None, {'image': x}))
        parts = where[:, :1] * say
        return parts.sum(0), parts, feat

    def weigh(self, y):
        """Log-odds of any cancer or pre-cancer, and of melanoma, each with the pull of every condition on it."""
        np, found = self.np, []
        for group in (range(CANCERS), (MELANOMA,)):
            us = np.isin(np.arange(len(y)), group)
            pull, odds = np.zeros(len(y)), 0.0
            for side, sign in ((us, 1), (~us, -1)):
                e = np.exp(y[side] - y[side].max())
                odds += sign * (y[side].max() + np.log(e.sum()))
                pull[side] = sign * e / e.sum()
            found.append((float(odds), pull))
        return found

    def kind(self, feat):
        """What the photo shows ('spot', or the likeliest other thing), and how surely it is a spot."""
        np, (w, b), gate = self.np, self.gate, self.heads['gate']
        z = w @ feat + b
        share = np.exp(z - z.max())
        share = dict(zip(gate['classes'], share / share.sum()))
        spot = float(share.pop('spot'))
        return 'spot' if spot >= gate['t'] else max(share, key=share.get), spot

    def __call__(self, photo):
        np, started = self.np, time.perf_counter()
        y, parts, feat = self.look(np.frombuffer(photo, 'u1').reshape(SIDE, SIDE, 3))
        (gen, gen_pull), (mel, mel_pull) = self.weigh(y)
        melanoma_leads = mel - self.rules['mel']['check'] > gen - self.rules['gen']['check']
        what, spot = self.kind(feat)
        own = feat - self.centre
        return {
            'gen': gen, 'mel': mel, 'dx': y.round(4).tolist(), 'kind': what, 'spot': round(spot, 4),
            'focus': (parts @ (mel_pull if melanoma_leads else gen_pull) * len(parts)).round(3).tolist(),
            'id': (own / np.linalg.norm(own)).round(4).tolist(), 'ms': round((time.perf_counter() - started) * 1000),
        }


class Predictor:
    """The same network behind /predict, with cut-offs set on dermoscope photos, which is what that address is for."""

    model = 'LesNet spot network'
    disclaimer = 'Research tool, not a diagnostic device. Its probabilities are not the odds for any one person.'

    def __init__(self, checker, turn):
        self.checker, self.turn = checker, turn
        self.classes = checker.heads['dx']['classes']
        self.bucket_of = {name: 'malignant' if i < CANCERS - 1 else 'not_sure' if i < CANCERS else 'benign'
                          for i, name in enumerate(self.classes)}

    def predict(self, image, record=None, top_k=3):
        from PIL import Image

        from lesnet.ml.triage import triage_decision
        np, checker, cuts = self.checker.np, self.checker, self.checker.heads['derm']
        image = Image.fromarray(image)
        side = min(image.size)
        left, top = (image.width - side) // 2, (image.height - side) // 2
        pixels = np.asarray(image.crop((left, top, left + side, top + side)).resize((SIDE, SIDE), Image.BICUBIC))
        with self.turn:
            y, _, feat = checker.look(pixels)
        what, spot = checker.kind(feat)
        about = {'model': self.model, 'disclaimer': self.disclaimer}
        if what != 'spot':
            return {'triage': 'abstain', 'valid_image': False, 'reason': 'out_of_distribution',
                    'lesion_probability': spot, **about}
        (gen, _), (mel, _) = checker.weigh(y)
        level = sum(gen >= cuts['gen'][k] or mel >= cuts['mel'][k] for k in ('check', 'soon'))
        decision = triage_decision(level / 2, refer_threshold=0.5, urgent_threshold=1.0, abstain_band=(0, 0))
        p = np.exp((y - y.max()) / cuts['temperature'])
        p /= p.sum()
        malignant, suspicious = float(p[:CANCERS - 1].sum()), float(p[CANCERS - 1])
        fine = [{'label': self.classes[i], 'probability': float(p[i]) * 100} for i in np.argsort(-p)[:top_k]]
        return {
            'triage': decision, 'valid_image': True, 'p_malignant': malignant,
            'probabilities': {'benign': max(0.0, 1 - malignant - suspicious), 'suspicious': suspicious,
                              'malignant': malignant},
            'conformal_set': [decision], 'lesion_type': fine[0]['label'], 'fine_predictions': fine, **about,
        }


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
    home = os.environ.get('LESNET_SPOT_HOME', 'models/spot')
    return Checker(ensure_bundle(ModelConfig.SPOT_URL, home, ModelConfig.SPOT_VERSION, ModelConfig.SPOT_FILES))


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
