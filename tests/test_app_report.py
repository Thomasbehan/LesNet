"""The summary for a doctor (report.js), run as the browser runs it."""
import json
import os
import shutil
import subprocess

import pytest

from lesnet import site

NODE = shutil.which('node')
pytestmark = pytest.mark.skipif(not NODE and not os.environ.get('CI'), reason='needs Node.js to run the script')

START = """
new Function('self', require('fs').readFileSync(process.argv[1], 'utf8'))(globalThis);
const R = globalThis.LesNetReport, DAY = 864e5;
const check = (day, more = {}) => ({ t: day * DAY, img: 'data:image/jpeg;base64,AA' + day, level: 'low', signs: [],
  dx: [{ label: 'nevus', p: .7 }, { label: 'melanoma', p: .2 }, { label: 'x', p: .001 }], ...more });
const words = { day: (t) => 'day ' + t / DAY, nice: (l) => l, esc: (s) => String(s).replace(/</g, '&lt;'),
  figure: (side, dot) => `[${side} ${dot}]`, place: (s) => s.pos ? 'Chest' : '', rates: [98, 88, 30],
  size: (s) => s.checks.length > 1 ? 'Wider' : '', signs: [['bleeds', 'It bleeds'], ['odd', 'It looks different']],
  verdict: { low: ['Nothing stood out'], soon: ['Get this seen soon'] } };
const spot = (n, more = {}) => ({ name: 'Mole', side: 'front', pos: null,
  checks: Array.from({ length: n }, (_, i) => check(i + 1)), ...more });
"""


def run(script):
    path = os.path.join(site.STATIC, 'app', 'report.js')
    done = subprocess.run([NODE, '-e', f'{START}\nconsole.log(JSON.stringify({script}))', path], capture_output=True,
                          text=True, encoding='utf-8', timeout=30)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


@pytest.mark.parametrize('count, days', [(1, [1]), (4, [1, 2, 3, 4]), (6, [1, 3, 4, 6]), (30, [1, 11, 20, 30])])
def test_the_first_and_latest_photos_are_always_shown(count, days):
    assert run(f'R.pick(spot({count}).checks).map((k) => k.t / DAY)') == days


def test_the_page_says_it_is_not_a_diagnosis_before_anything_else():
    for text in (run("R.page('Sam', [spot(2)], words, 9 * DAY)"), run("R.text('Sam', [spot(2)], words, 9 * DAY)")):
        start = text.index('not a diagnostic device')
        assert start < text.index('Mole') and '88% of melanomas' in text and '70% of harmless spots' in text


def test_names_cannot_add_to_the_page():
    page = run("R.page('<b>Sam', [spot(1, { name: '<img src=x>' })], words)")
    assert '<b>' not in page and '<img src=x' not in page and '&lt;b>Sam' in page


def test_warning_signs_are_those_of_the_latest_check():
    seen = "spot(0, { checks: [check(1, { signs: ['odd'] }), check(2, { signs: ['bleeds'], level: 'soon' })] })"
    page = run(f"R.page('', [{seen}], words)")
    assert 'It bleeds.' in page and 'It looks different' not in page
    assert page.index('Get this seen soon') < page.index('Nothing stood out')          # the latest first
    assert 'None of the warning signs' in run("R.page('', [spot(1)], words)")


LIKELY = """[['nevus', .6], ['seborrheic keratosis', .2], ['other harmless spot', .1], ['basal cell carcinoma', .06],
  ['melanoma', .04]].map(([label, p]) => ({ label, p }))"""


@pytest.mark.parametrize('level, flags, rule', [
    ('low', '{}', []), ('unsure', '{}', []),
    ('check', '{ flagged: true }', ['basal cell carcinoma']),  # never flagged without saying for what
    ('check', '{ flagged: true, melFlag: true }', ['melanoma']),
    ('soon', '{ flagged: true, melFlag: true }', ['melanoma']),
    ('check', '{ flagged: false }', [])])                                               # only the person's own signs
def test_what_needs_ruling_out_comes_before_a_harmless_name(level, flags, rule):
    new = run(f"R.sort({LIKELY}, '{level}', {flags})")
    assert rule == [q['label'] for q in new['rule']][:len(rule)] and bool(rule) == bool(new['rule'])
    assert [q['label'] for q in new['also']] == ['nevus', 'seborrheic keratosis', 'other harmless spot']
    saved = run(f"((s) => R.sort([...s.rule, ...s.also], '{level}'))(R.sort({LIKELY}, '{level}', {flags}))")
    assert saved == new  # a saved check reads the same later


def test_a_flagged_check_leads_with_the_cancer_in_the_summary():
    text = run("R.text('', [spot(0, { checks: [check(1, { level: 'soon' })] })], words)")
    assert 'Possible matches: melanoma 20%, nevus 70%' in text
    assert 'Possible matches: nevus 70%, melanoma 20%' in run("R.text('', [spot(1)], words)")


def test_the_app_gives_no_change_in_width():
    """Each photo is zoomed to the spot, which hides growth, so a figure from two photos would be false comfort."""
    with open(os.path.join(site.STATIC, 'app', 'app.js'), encoding='utf-8') as f:
        app = f.read()
    assert 'same width' not in app and '% wider' not in app and 'growth may not show' in app


def test_one_photo_has_no_size_and_no_map_without_a_place():
    page = run("R.page('', [spot(1)], words)")
    assert 'Size' not in page and '[front' not in page and 'Photo taken day 1.' in page
    assert '[front <circle cx="50" cy="60" r="6"/>]' in run("R.page('', [spot(2, { pos: [50, 60] })], words)")
    assert 'x 1%' in page                                                               # never "0%"
