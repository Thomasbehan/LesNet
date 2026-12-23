"""The lock on My spots (lock.js), run as the browser runs it."""
import json
import os
import shutil
import subprocess

import pytest

from lesnet import site

NODE = shutil.which('node')
pytestmark = pytest.mark.skipif(not NODE and not os.environ.get('CI'), reason='needs Node.js to run the script')

START = """
const kept = {}; globalThis.crypto ??= require('crypto').webcrypto;
globalThis.localStorage = { getItem: (k) => kept[k] ?? null, setItem: (k, v) => { kept[k] = v; },
  removeItem: (k) => { delete kept[k]; } };
new Function('self', require('fs').readFileSync(process.argv[1], 'utf8'))(globalThis);
const Lock = globalThis.LesNetLock, later = () => new Lock();       // a new Lock is the app opened again
"""


def run(script):
    path = os.path.join(site.STATIC, 'app', 'lock.js')
    full = f'{START}\n(async () => {{ {script} }})().then((r) => console.log(JSON.stringify(r)))'
    done = subprocess.run([NODE, '-e', full, path], capture_output=True, text=True, encoding='utf-8', timeout=60)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_no_lock_until_someone_sets_one():
    assert run('const l = later(); return [l.on, l.shut, l.way]') == [False, False, None]


def test_the_passcode_opens_it_and_is_not_written_down():
    assert run("""const l = later(); await l.useCode('2468'); const again = later(), before = again.shut;
      const no = await again.tryCode('2469'), still = again.shut, yes = await again.tryCode('2468');
      return [l.shut, before, no, still, yes, again.shut, JSON.stringify(kept).includes('2468')]"""
               ) == [False, True, False, True, True, False, False]


def test_a_shut_lock_cannot_be_turned_off():
    assert run("""await later().useCode('2468'); const l = later(), a = l.off(), b = l.on; await l.tryCode('2468');
      return [a, b, l.off(), l.on]""") == [False, True, True, False]


def test_five_wrong_tries_bring_a_wait_that_grows_and_survives_a_restart():
    assert run("""await later().useCode('2468'); const l = later(); for (let i = 0; i < 5; i++) await l.tryCode('1', 0);
      const wait = later().waiting(0), early = await later().tryCode('2468', 1000); await later().tryCode('1', 31000);
      const next = later().waiting(31000), yes = await later().tryCode('2468', 31000 + 61000);
      return [wait, early, next, yes, later().waiting(0)]""") == [30, False, 60, True, 0]


@pytest.mark.parametrize('seconds, shut', [(59, False), (61, True)])
def test_it_locks_again_after_a_minute_out_of_sight(seconds, shut):
    assert run(f"""const l = later(); await l.useCode('2468'); l.away(1000);
      return l.back(1000 + {seconds} * 1000)""") is shut


def test_the_phones_own_lock():
    assert run("""let says = false; const phone = async () => says, l = new Lock(phone);
      const no = await l.usePhone(), before = l.on; says = true; await l.usePhone();
      const m = new Lock(phone); says = false; const refused = await m.tryPhone(), still = m.shut;
      says = null; const gone = await m.tryPhone(); return [no, before, l.way, refused, still, gone]"""
               ) == [False, False, 'phone', False, True, True]
