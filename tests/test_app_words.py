"""The app in other languages (words.js and words-xx.js), run as the browser runs it."""
import json
import os
import re
import shutil
import subprocess

import pytest

from lesnet import site

NODE = shutil.which('node')
pytestmark = pytest.mark.skipif(not NODE and not os.environ.get('CI'), reason='needs Node.js to run the script')
APP = os.path.join(site.STATIC, 'app')
LANGUAGES = sorted(f[6:8] for f in os.listdir(APP) if re.fullmatch(r'words-\w\w\.js', f))

START = """
const fs = require('fs'), [dir, lang] = process.argv.slice(1), code = (f) => fs.readFileSync(dir + '/' + f, 'utf8');
new Function('self', code('words.js'))(globalThis); const W = LesNetWords;
const list = {}; { const learn = W.learn; W.learn = (l, n) => { Object.assign(list, l); learn(l, n); }; }
new Function('LesNetWords', code('words-' + lang + '.js'))(W);
"""


def run(script, lang='es'):
    return json.loads(node(f'console.log(JSON.stringify({script}))', lang))


def node(script, lang):
    done = subprocess.run([NODE, '-e', f'{START}\n{script}', APP, lang], capture_output=True, text=True,
                          encoding='utf-8', timeout=30)
    assert done.returncode == 0, done.stderr
    return done.stdout


@pytest.fixture(scope='module')
def lists():
    return {lang: run('list', lang) for lang in LANGUAGES}


def test_every_language_on_the_menu_has_its_words():
    assert run('Object.keys(W.NAMES).filter((l) => l !== "en")') == LANGUAGES


def holes(text):
    return sorted(re.findall(r'\{\w\}', text))


def numbers(text):
    """The figures in a text, without the marks each language puts between thousands."""
    return {re.sub(r'(?<=\d)[.,\s](?=\d{3})', '', n) for n in re.findall(r'\d[\d.,\s]*\d|\d', text)}


def test_languages_cover_the_same_texts_and_keep_their_numbers(lists):
    first = set(lists[LANGUAGES[0]])
    for lang, words in lists.items():
        assert set(words) == first, lang
        for en, other in words.items():
            assert other.strip() == other != '', (lang, en)
            assert holes(en) == holes(other), (lang, en)
            assert numbers(en) - {'100'} == numbers(other) - {'100'}, (lang, en)      # 88% may be written as 88 in 100


def test_a_translated_text_is_never_translated_again(lists):
    for lang, words in lists.items():
        assert not [(en, o) for en, o in words.items() if words.get(o, o) != o], lang


def test_what_the_camera_says_is_translated(lists):
    source = open(os.path.join(APP, 'app.js'), encoding='utf-8').read()
    scan = source[source.index('async function startScan('):source.index('function draw() {')]
    said = {t for call in re.findall(r'(?:tell\(|msg = |refocusing = )(.*?)(?:;|\n)', scan)
            for t in re.findall(r'"([^"]*[a-z][^"]*)"', call) if re.match(r"[A-Z]", t)}
    assert len(said) > 25 and not said - set(lists['es']), said - set(lists['es'])


def test_every_text_is_one_the_app_still_shows(lists):
    """A sentence changed in the app but not here would quietly go back to English."""
    source = ''.join(open(p, encoding='utf-8').read() for p in (
        *(os.path.join(APP, f) for f in ('app.js', 'report.js', 'remind.js')),
        os.path.join(os.path.dirname(site.STATIC), 'templates', 'app.jinja2')))
    built = re.compile('|'.join((                                        # these the app puts together from pieces
        r'(Right|Left) (hand|forearm|upper arm|foot|lower leg|thigh)', r'(Front|Back) of the body', r'Light: \w+',
        r'Check (1 scan|\{n\} scans|this photo|\{n\} photos)', r'Move \w+ a little', r'Size: \{x\}', r'Seven image.*',
        r'Hold it .*', r'.*(photos? left out|files? couldn).*',
        r'(Remove the app|Clear your browser) and.*', r'Delete (1|\{n\}) checks? for good\?', r'Too many tries.*',
        r'Skin spot summary.*', r'For \{e\}.*', r'\{x\} \{n\}%')))
    gone = [en for en in lists['es'] if not built.fullmatch(en)
            and not all(part.strip() in source for part in re.split(r'\{\w\}', en))]
    assert not gone


@pytest.mark.parametrize('english, spanish', [
    ('Melanoma', 'Melanoma'), ('  My spots\n', '  Mis manchas\n'), ('42%', '42%'), ('Ana', 'Ana'),
    ('Ana. Due now.', 'Ana. Toca mirarla ya.'), ('Ana. Look again in 30 days.', 'Ana. Vuelve a mirarla en 30 días.'),
    ('For Ana. Made 3 dic 2026.', 'De Ana. Hecho el 3 dic 2026.'),
    ('Common mole 42%, Melanoma 39%', 'Lunar común 42%, Melanoma 39%'),
    ('Looked most like common mole, 42%. You noted: changed, unlike my others.',
     'Se parecía más a: lunar común, 42%. Notaste: ha cambiado, distinta de las demás.'),
    ('It has changed size, shape or colour. It looks different from my other spots.',
     'Ha cambiado de tamaño, forma o color. Es distinta de mis otras manchas.'),
    ('3 déc. 2026: Get this checked. Possible matches: Melanoma 39%, Common mole 7%',
     '3 déc. 2026: Que la revise un médico. Posibles coincidencias: Melanoma 39%, Lunar común 7%'),
    ("To rule out: melanoma, basal cell carcinoma. You noted: changed, bleeds or won't heal.",
     'A descartar: melanoma, carcinoma basocelular. Notaste: ha cambiado, sangra o no se cura.'),
    ('Something nobody has translated.', 'Something nobody has translated.')])
def test_sentences_the_app_puts_together(english, spanish):
    assert run(f'W.say({json.dumps(english)})') == spanish


def test_german_nouns_keep_their_capital():
    assert 'Gewöhnliches Muttermal' in run('W.say("Looked most like common mole, 42%.")', 'de')


def test_the_warning_is_never_softer_than_the_english(lists):
    """Not a diagnosis, can miss cancer, see a doctor: each of the three is in the line on every screen."""
    line = 'Research and triage tool, not a diagnostic device. It can miss cancer. If a spot worries you, see a doctor.'
    for lang, doctor in {'es': 'médico', 'fr': 'médecin', 'de': 'Arzt', 'pt': 'médico', 'it': 'medico'}.items():
        text = lists[lang][line]
        assert text.count('.') == 3 and doctor in text.rsplit('. ', 1)[1], lang
        assert re.search(r'\b(no|pas|kein|não|non)\b', text.split('. ')[0]), lang


def test_a_calendar_file_can_be_in_another_language():
    text = node('''new Function('self', code('remind.js'))(globalThis);
      const spot = { id: 'a', every: 30, checks: [{ t: 0 }] };
      console.log(LesNetReminders.calendar(spot, 'https://lesnet.test/', 0, W.say));''', 'es')
    assert 'SUMMARY:Volver a mirar una mancha' in text and 'compárala con la última vez' in text
