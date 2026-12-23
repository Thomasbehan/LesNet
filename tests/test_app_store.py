"""Where the tracker is kept (store.js), run as the browser runs it on a small stand-in for the browser's database."""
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
const disk = { people: new Map(), spots: new Map() }, damaged = new Set(), modes = []; let full = false;
const later = (r, f) => {
  setTimeout(() => { try { r.result = f(); r.onsuccess?.(); } catch (e) { r.error = e; r.onerror?.(); } }); return r; };
const read = (t, k) => {
  if (damaged.has(k)) throw new Error('Failed to read large IndexedDB value'); return disk[t].get(k); };
const open = { transaction(t, mode, more) {
  if (mode) modes.push(more?.durability); const x = {}, m = disk[t];
  if (mode) setTimeout(() => { if (full) { x.error = new Error('full'); x.onabort(); } else x.oncomplete(); }, 5);
  return Object.assign(x, { objectStore: () => ({
    getAll: () => later({}, () => [...m.keys()].map((k) => read(t, k))),
    getAllKeys: () => later({}, () => [...m.keys()]),
    get: (k) => later({}, () => read(t, k)), put: (v) => { if (!full) { m.set(v.id, v); damaged.delete(v.id); } },
    delete: (k) => { m.delete(k); damaged.delete(k); }, clear: () => { m.clear(); damaged.clear(); } }) }); } };
const S = new LesNetStore({ open: () => later({}, () => open) });
const ids = async () => (await S.all('spots')).map((v) => v.id);
"""


def run(script):
    path = os.path.join(site.STATIC, 'app', 'store.js')
    full = f'{START}\n(async () => {{ {script} }})().then((r) => console.log(JSON.stringify(r)))'
    done = subprocess.run([NODE, '-e', full, path], capture_output=True, text=True, encoding='utf-8', timeout=60)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


THREE = "for (const id of ['a', 'b', 'c']) await S.put('spots', { id });"


def test_a_save_waits_until_it_is_on_the_disk():
    """Otherwise a phone that loses power can be left with a record it can never read."""
    seen = run(f"{THREE} await S.del('spots', 'a'); return [modes, await ids(), S.ok]")
    assert seen == [['strict'] * 4, ['b', 'c'], True]


def test_one_damaged_spot_does_not_hide_the_others():
    assert run(f"{THREE} damaged.add('b'); return [await ids(), S.lost.spots, S.ok]") == [['a', 'c'], ['b'], True]


def test_a_damaged_spot_can_be_restored_or_removed():
    script = f"""{THREE} damaged.add('b'); damaged.add('c'); await ids(); await S.put('spots', {{ id: 'b' }});
      const back = [await ids(), S.lost.spots]; await S.del('spots', 'c'); return [back, await ids(), S.lost.spots]"""
    assert run(script) == [[['a', 'b'], ['c']], ['a', 'b'], []]


def test_erasing_everything_takes_the_damaged_ones_too():
    assert run(f"{THREE} damaged.add('b'); await S.clear('spots'); return [disk.spots.size, await ids()]") == [0, []]


def test_a_spot_the_browser_refuses_to_keep_is_still_shown():
    script = "await S.put('spots', { id: 'a', n: 1 }); full = true; await S.put('spots', { id: 'a', n: 2 });"
    assert run(f"{script} return [await S.all('spots'), S.ok]") == [[{'id': 'a', 'n': 2}], False]
    script += " full = false; await S.put('spots', { id: 'a', n: 3 }); return S.all('spots')"
    assert run(script) == [{'id': 'a', 'n': 3}]


def test_a_browser_with_no_storage_holds_spots_until_it_closes():
    script = "const N = new LesNetStore(null); await N.put('spots', { id: 'a' }); return [await N.all('spots'), N.ok]"
    assert run(script) == [[{'id': 'a'}], False]
