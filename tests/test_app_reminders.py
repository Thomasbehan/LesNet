"""The app's reminders (remind.js), run as the browser runs them: when a spot is due, and the calendar file."""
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
const R = globalThis.LesNetReminders, at = (...d) => +new Date(...d);
const spot = (t, every, checks = 1) => ({ id: 'ab12', name: 'Mole on Sam', every, checks: Array(checks).fill({ t }) });
const show = (d) => [d.getFullYear(), d.getMonth() + 1, d.getDate(), d.getHours(), d.getMinutes()];
"""


def run(script, zone='Europe/London'):
    path = os.path.join(site.STATIC, 'app', 'remind.js')
    done = subprocess.run([NODE, '-e', f'{START}\nconsole.log(JSON.stringify({script}))', path], capture_output=True,
                          text=True, encoding='utf-8', env={**os.environ, 'TZ': zone}, timeout=30)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


@pytest.mark.parametrize('zone', ['Europe/London', 'America/New_York', 'Asia/Kolkata'])
def test_due_at_ten_in_the_morning_even_when_the_clocks_change(zone):
    assert run('show(R.next(spot(at(2026, 2, 1, 23, 50), 30)))', zone) == [2026, 3, 31, 10, 0]
    assert run('show(R.next(spot(at(2026, 9, 10, 0, 5), 90)))', zone) == [2027, 1, 8, 10, 0]


@pytest.mark.parametrize('now, days', [('2026, 0, 1, 23, 59', 30), ('2026, 0, 30, 9', 1), ('2026, 0, 31, 0, 1', 0),
                                       ('2026, 1, 2, 12', -2)])
def test_days_left_are_counted_by_the_calendar(now, days):
    assert run(f'R.left(spot(at(2026, 0, 1, 12), 30), at({now}))') == days


def calendar(now, checks=1):
    return run(f"R.calendar(spot(at(2026, 0, 1, 12), 30, {checks}), 'https://lesnet.test/', at({now}))")


def test_the_calendar_file_is_one_event_with_an_alarm():
    text = calendar('2026, 0, 2')
    lines = text.split('\r\n')
    assert text.endswith('END:VCALENDAR\r\n') and '\n' not in text.replace('\r\n', '')
    assert all(len(line.encode()) <= 75 for line in lines)
    assert [line for line in lines if line.startswith('BEGIN:')] == ['BEGIN:VCALENDAR', 'BEGIN:VEVENT', 'BEGIN:VALARM']
    assert 'DTSTART:20260131T100000' in lines and 'DTEND:20260131T101500' in lines


def test_a_late_spot_is_put_on_tomorrow():
    assert 'DTSTART:20260311T100000' in calendar('2026, 2, 10, 15')


def test_checking_again_moves_the_same_event():
    first, second = calendar('2026, 0, 2'), calendar('2026, 0, 2', checks=2)
    assert 'UID:ab12@lesnet' in first and 'UID:ab12@lesnet' in second
    assert 'SEQUENCE:1' in first and 'SEQUENCE:2' in second


def test_the_calendar_names_neither_the_spot_nor_the_person():
    assert 'Sam' not in calendar('2026, 0, 2') and 'Mole' not in calendar('2026, 0, 2')
