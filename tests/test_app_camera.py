"""The app's camera (camera.js), run as the phone runs it: which lens it opens, and which photo it calls sharp."""
import json
import os
import shutil
import subprocess

import pytest

from lesnet import site

NODE = shutil.which('node')
pytestmark = pytest.mark.skipif(not NODE and not os.environ.get('CI'), reason='needs Node.js to run the script')

START = """
const store = {}, S = 512; let phone = null; const AF = ['manual', 'single-shot', 'continuous'];
globalThis.localStorage = { getItem: (k) => store[k] ?? null, setItem: (k, v) => { store[k] = v; } };
const mediaDevices = {                   // names stay hidden until the person has said yes once, as in a real browser
  enumerateDevices: async () => phone.lenses.map((l) => ({ kind: 'videoinput',
    deviceId: phone.asked ? l.id : '', label: phone.asked ? l.label : '' })),
  getUserMedia: async ({ video }) => {
    const id = video.deviceId?.exact, want = video.facingMode?.ideal === 'user' ? /front/i : /back/i;
    phone.asked = true; const all = phone.lenses;
    const l = id ? all.find((q) => q.id === id) : all.find((q) => want.test(q.label)) || all[0];
    if (!l) throw new Error('no such camera'); phone.open = l; l.sent = [];
    const track = { stop() {}, getSettings: () => ({ deviceId: l.id }), getCapabilities: () => l.caps || {},
      applyConstraints: async (c) => { l.sent.push(...c.advanced); } };
    return { getTracks: () => [track], getVideoTracks: () => [track] };
  },
};
Object.defineProperty(globalThis, 'navigator', { configurable: true, value: { userAgent: 'test', mediaDevices } });
new Function('self', require('fs').readFileSync(process.argv[1], 'utf8'))(globalThis);
const C = globalThis.LesNetCamera, video = () => ({ srcObject: null, play: async () => {} });
"""
PHONES = """
const main = { focusMode: AF, focusDistance: { min: 0.1 }, torch: true }, wide = { focusMode: ['manual'] };
const phones = {
  samsung: [['1', 'camera2 1, facing front'], ['2', 'camera2 2, facing back', wide],
    ['0', 'camera2 0, facing back', main]],
  'main lens not first': [['0', 'camera2 0, facing back', wide], ['2', 'camera2 2, facing back', main]],
  'no lens can focus': [['2', 'camera2 2, facing back', wide], ['0', 'camera2 0, facing back', wide]],
  iphone: [['t', 'Back Triple Camera', { torch: true, zoom: { min: 0.5, max: 10 } }],
    ['u', 'Back Ultra Wide Camera'], ['f', 'Front Camera']],
  firefox: [['u', 'Camera 2, Facing back, Orientation 90'], ['m', 'Camera 0, Facing back, Orientation 90']],
  laptop: [['w', 'Integrated Webcam (0c45:6a10)']],
  'two webcams': [['w', 'Integrated Webcam (0c45:6a10)'], ['x', 'USB Camera (1bcf:0b15)']],
};
(async () => {
  const out = {};
  for (const [name, list] of Object.entries(phones)) {
    for (const k of Object.keys(store)) delete store[k];
    phone = { lenses: list.map(([id, label, caps]) => ({ id, label, caps })) };
    const eye = new C.Eye(video()), again = new C.Eye(video());
    await eye.open(); const first = eye.id, sent = phone.open.sent, light = eye.hasLight, lenses = eye.list.length;
    await eye.open('back', eye.next() || undefined); eye.remember(); const chosen = eye.id;
    await again.open(); await eye.open('front'); const front = eye.id;
    const compared = again.compared; if (!compared) again.settled();
    for (const l of phone.lenses) l.id += 'x';           // a browser may hand out new ids; the names stay
    const later = new C.Eye(video()); await later.open();
    out[name] = { first, sent, light, lenses, chosen, again: again.id, compared, front,
      later: [later.id, later.compared] };
  }
  phone = { lenses: [{ id: 'm', label: 'camera2 0, facing back', caps: main }] };
  const modes = () => phone.open.sent.splice(0).map((q) => q.focusMode).filter(Boolean);
  const eye = new C.Eye(video()); await eye.open();
  const focus = { follows: [modes(), eye.parked] };
  await eye.nudge(); focus.nudged = [modes(), eye.parked]; await eye.relax(); focus.after = [modes(), eye.parked];
  const reach = [{}, main, { focusDistance: { min: 0.2 } }].map(C.reach);
  console.log(JSON.stringify({ ...out, reach, focus }));
})();
"""
PHOTOS = """
function soften(a, s) {
  if (!s) return a;
  const r = Math.ceil(s * 3), k = Array.from({ length: 2 * r + 1 }, (_, i) => Math.exp(-((i - r) ** 2) / (2 * s * s)));
  const t = k.reduce((p, q) => p + q), clip = (v) => Math.min(S - 1, Math.max(0, v));
  for (const [dx, dy] of [[1, 0], [0, 1]]) {
    const o = new Float32Array(S * S);
    for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) {
      let q = 0; for (let i = -r; i <= r; i++) q += k[i + r] * a[clip(y + i * dy) * S + clip(x + i * dx)];
      o[y * S + x] = q / t;
    }
    a = o;
  }
  return a;
}
function photo({ blur = 0, grain = 0, zoomed = false, light = 1 }) {       // skin with creases, hairs and one mole
  let seed = 11; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647 - 0.5;
  let v = new Float32Array(S * S);
  for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) {
    const r = Math.hypot(x - 250, y - 262) - 90 - 8 * Math.sin(5 * Math.atan2(y - 262, x - 250));
    v[y * S + x] = 165 + 5 * Math.sin(x / 9 + Math.sin(y / 23) * 3) - 75 / (1 + Math.exp(r / 1.5));
  }
  for (let h = 0; h < 40; h++) {
    const x = (rnd() + 0.5) * S, y = (rnd() + 0.5) * S, a = rnd() * 3, n = 20 + 60 * (rnd() + 0.5);
    for (let t = 0; t < n; t += 0.5) for (const w of [0, 1]) {
      const X = x + Math.cos(a) * t + w | 0, Y = y + Math.sin(a) * t | 0;
      if (X >= 0 && Y >= 0 && X < S && Y < S) v[Y * S + X] -= 45;
    }
  }
  v = soften(v, blur); let n = Float32Array.from({ length: S * S }, () => rnd() * 3.46 * grain);
  if (zoomed) n = soften(n, 0.8).map((q) => q * 2.8);
  const px = new Uint8ClampedArray(S * S * 4).fill(255);
  for (let i = 0; i < S * S; i++) for (let c = 0; c < 3; c++) px[i * 4 + c] = (v[i] + n[i]) * light;
  return px;
}
const look = (o) => { const { small, dim, ...rest } = C.study(photo(o), S); return rest; };
const seen = { sharp: look({}), 'sharp, grainy': look({ grain: 3 }),
  'sharp, zoomed grain': look({ grain: 2, zoomed: true }),
  'out of focus': look({ blur: 5 }), 'out of focus, grainy': look({ blur: 5, grain: 3 }),
  'far out of focus, zoomed grain': look({ blur: 14, grain: 2, zoomed: true }), dark: look({ light: 0.25 }) };
const plain = seen.sharp, lit = { ...plain, lit: 1 }, m = new C.Memory(4);
for (const [t, k] of [[0, 'sharp'], [900, 'out of focus'], [1000, 'sharp'], [1100, 'out of focus']])
  m.add({ ...seen[k], t, still: 1 });
const best = m.best(1150).t, old = m.best(3000); m.add({ ...plain, t: 1200, still: 1 });
console.log(JSON.stringify({ seen, SHARP: C.SHARP, BLURRED: C.BLURRED, best, old, kept: m.all.length,
  near: m.like(m.all[1]).map((q) => q.t), even: C.choose(plain, { ...lit, clear: plain.clear + 0.1 }) === plain,
  crisp: Object.fromEntries(Object.entries({ ...seen, soft: look({ blur: 2.5 }) }).map(([k, f]) => [k, C.crisp(f)])),
  rescued: C.choose(seen.dark, lit) === lit, none: C.choose(plain, null, null) === plain }));
"""


def run(script):
    camera = os.path.join(site.STATIC, 'app', 'camera.js')
    done = subprocess.run([NODE or 'node', '-e', START + script, camera], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


@pytest.fixture(scope='module')
def phones():
    return run(PHONES)


@pytest.fixture(scope='module')
def photos():
    return run(PHOTOS)


@pytest.mark.parametrize('phone, lens', [('samsung', '0'), ('main lens not first', '2'), ('no lens can focus', '0'),
                                         ('iphone', 't'), ('firefox', 'm'), ('laptop', 'w'), ('two webcams', 'w')])
def test_opens_the_lens_that_can_focus(phones, phone, lens):
    assert phones[phone]['first'] == lens


def test_focus_and_zoom_are_asked_for_only_where_the_phone_has_them(phones):
    assert {'focusMode': 'continuous'} in phones['samsung']['sent']
    assert phones['iphone']['sent'] == [{'zoom': 1.8}]        # at 2 many phones change lens by themselves, and back
    assert phones['laptop']['sent'] == [] and not phones['laptop']['light']


def test_the_lens_button_changes_lens_and_is_remembered(phones):
    assert phones['samsung']['lenses'] == 2                  # the front camera has a button of its own
    assert phones['samsung']['chosen'] == phones['samsung']['again'] == '2'
    assert phones['two webcams']['chosen'] == phones['two webcams']['again'] == 'x'


def test_the_back_cameras_are_compared_once_and_only_where_they_have_numbers(phones):
    assert not phones['samsung']['compared']
    assert phones['samsung']['later'] == ['2x', True]        # never again, and still the same lens under its new id
    assert phones['iphone']['compared'] and phones['two webcams']['compared'] and phones['laptop']['compared']


def test_the_phone_keeps_following_the_spot_except_just_after_being_asked_to_focus(phones):
    assert phones['focus'] == {'follows': [['continuous'], False],
                               'nudged': [['continuous', 'single-shot'], True], 'after': [['continuous'], False]}


def test_the_front_camera_opens(phones):
    assert phones['samsung']['front'] == '1' and phones['iphone']['front'] == 'f'


def test_the_distance_to_hold_it_follows_the_lens(phones):
    assert phones['reach'] == [15, 15, 30]                   # centimetres: unknown, nearest focus 10 cm, nearest 20 cm


@pytest.mark.parametrize('name', ['sharp', 'sharp, grainy', 'sharp, zoomed grain'])
def test_a_sharp_photo_is_called_sharp(photos, name):
    assert photos['seen'][name]['clear'] >= photos['SHARP']


@pytest.mark.parametrize('name', ['out of focus', 'out of focus, grainy', 'far out of focus, zoomed grain'])
def test_grain_never_makes_a_blurred_photo_look_sharp(photos, name):
    assert photos['seen'][name]['clear'] < photos['BLURRED']


def test_only_a_photo_in_focus_is_taken_by_itself(photos):
    crisp = photos['crisp']
    assert min(crisp['sharp'], crisp['sharp, grainy'], crisp['sharp, zoomed grain']) >= 1
    assert crisp['soft'] < 1 and max(v for k, v in crisp.items() if 'out of focus' in k) < 0.5


def test_the_photo_taken_is_the_best_of_the_last_second(photos):
    assert photos['best'] == 1000 and photos['old'] is None and photos['kept'] == 4
    assert photos['near'] == [1000, 1200]                    # the photo leads; its blurred neighbours are left out


def test_the_lit_photo_replaces_the_plain_one_only_when_clearly_better(photos):
    assert photos['even'] and photos['rescued'] and photos['none']
