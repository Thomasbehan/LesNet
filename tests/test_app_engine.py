"""The app's picture layers, run as the phone runs them: `derm()` in engine.js, on skin painted for the purpose."""
import json
import os
import shutil
import subprocess

import pytest

from lesnet import site

NODE = shutil.which('node')
pytestmark = pytest.mark.skipif(not NODE and not os.environ.get('CI'), reason='needs Node.js to run the script')

SCENES = """
const S = 512, self = { navigator: {} };
new Function('self', require('fs').readFileSync(process.argv[1], 'utf8'))(self);
const pale = [205, 160, 135], deep = [100, 66, 50], edge = (r) => 1 / (1 + Math.exp((r - 0.16) / 0.01));
const scenes = {                         // skin, spot, and the share of light that reaches each point
  black: [pale, [24, 21, 24]], blue: [pale, [52, 62, 78]], brown: [pale, [120, 72, 45]], pink: [pale, [205, 105, 100]],
  'black on dark skin': [deep, [24, 18, 20]], 'black in half shade': [pale, [24, 21, 24], (x) => x < 0.5 ? 0.45 : 1],
  shadow: [pale, null, (x) => x < 0.3 ? 0.3 : 1], 'fading light': [pale, null, (x) => 1 - 0.8 * x],
  crease: [pale, null, (x, y) => 1 - 0.75 * Math.exp(-(((y - 0.5) / 0.01) ** 2))],
};
const luma = (v, x, y) => { const o = (Math.round(y * S) * S + Math.round(x * S)) * 4;
  return 0.3 * v[o] + 0.59 * v[o + 1] + 0.11 * v[o + 2]; };
const out = {};
for (const [name, [skin, spot, light]] of Object.entries(scenes)) {
  const px = new Uint8ClampedArray(S * S * 4); let seed = 7;
  for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) {
    const t = spot ? edge(Math.hypot(x / S - 0.5, y / S - 0.5)) : 0, l = light ? light(x / S, y / S) ** (1 / 2.2) : 1;
    seed = (seed * 16807) % 2147483647; const grain = (seed / 2147483647 - 0.5) * 6;
    for (let c = 0; c < 3; c++) px[(y * S + x) * 4 + c] = (skin[c] + t * ((spot || skin)[c] - skin[c])) * l + grain;
    px[(y * S + x) * 4 + 3] = 255;
  }
  const d = self.LesNetEngine.derm([px], S), at = (v) => ({ middle: luma(v, 0.5, 0.5), left: luma(v, 0.12, 0.5),
    right: luma(v, 0.88, 0.5), above: luma(v, 0.5, 0.12) });
  out[name] = { pigment: at(d.pigment), blood: at(d.blood) };
}
console.log(JSON.stringify(out));
"""


@pytest.fixture(scope='module')
def views():
    engine = os.path.join(site.STATIC, 'app', 'engine.js')
    run = subprocess.run([NODE or 'node', '-e', SCENES, engine], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout)


@pytest.mark.parametrize('spot', ['black', 'blue', 'brown', 'black on dark skin', 'black in half shade'])
def test_a_dark_spot_is_painted_as_pigment(views, spot):
    paint = views[spot]['pigment']
    assert paint['middle'] < min(paint['left'], paint['right'], paint['above']) - 60


def test_a_pink_spot_is_blood_and_not_pigment(views):
    pigment, blood = views['pink']['pigment'], views['pink']['blood']
    assert pigment['middle'] > pigment['above'] - 10
    assert blood['middle'] < blood['above'] - 60


@pytest.mark.parametrize('light, shaded', [('shadow', 'left'), ('fading light', 'right'), ('crease', 'middle')])
def test_less_light_is_not_pigment(views, light, shaded):
    paint = views[light]['pigment']
    assert paint[shaded] > paint['above'] - 25


def test_a_black_spot_is_not_painted_as_blood(views):
    paint = views['black']['blood']
    assert paint['middle'] > paint['above'] - 10
