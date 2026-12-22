"""The app as plain files: the build, the quick server, and the static host's settings."""
import gzip
import os
import re
import subprocess
import sys
import types

import pytest
from pyramid.request import Request

from lesnet import serve, site


@pytest.fixture(scope='module')
def folder(tmp_path_factory):
    return site.build(str(tmp_path_factory.mktemp('out') / 'site'))


@pytest.fixture(scope='module')
def app(folder):
    return serve.Site(folder)


def get(app, path, **kw):
    return Request.blank(path, **kw).get_response(app)


def test_every_file_the_page_names_is_in_the_site(app, folder):
    page = get(app, '/')
    listed = re.search(r'name="lesnet-files" content="([^"]+)"', page.text).group(1).split()
    named = re.findall(r'(?:src|href)="(/[^"]*)"', page.text)
    assert len(listed) > 10
    for path in {*listed, *named, '/sw.js'} - {'/'}:
        assert get(app, path).status_int == 200, path
    # the worker finds files by their whole address, so what the page loads must be what the page lists
    assert {n for n in named if n.startswith('/static/app/')} <= set(listed)


def test_the_script_asks_for_samples_by_the_address_that_is_stored():
    with open(os.path.join(site.STATIC, 'app', 'app.js'), encoding='utf-8') as handle:
        script = handle.read()
    assert not re.findall(r'sample-[^`"]*\.jpg(?:`|"(?! \+ VER))', script)


def test_headers(app):
    page = get(app, '/')
    assert page.headers['Cache-Control'] == 'no-cache' and page.content_type == 'text/html'
    assert page.headers['Content-Security-Policy'] == site.policy()
    assert 'immutable' in get(app, '/static/app/app.js').headers['Cache-Control']
    assert get(app, '/sw.js').headers['Cache-Control'] == 'no-cache'


def test_text_is_compressed_when_the_browser_allows_it(app):
    plain = get(app, '/static/app/app.js')
    small = get(app, '/static/app/app.js', headers={'Accept-Encoding': 'gzip, br'})
    assert small.headers['Content-Encoding'] == 'gzip' and gzip.decompress(small.body) == plain.body
    assert len(small.body) < len(plain.body) / 2


@pytest.mark.parametrize('path', ['/nope', '/../setup.py', '/static/../../setup.py', '/static/app/'])
def test_only_built_files_are_served(app, path):
    reply = get(app, path)
    assert reply.status_int == 404 and 'Check a spot' in reply.text


def test_old_page_leads_home_and_posting_to_a_file_is_refused(app):
    assert get(app, '/supported-diagnoses').location.endswith('/')
    assert get(app, '/', method='POST').status_int == 404


def test_the_api_still_answers(app):
    assert get(app, '/predict', method='POST').status_int in (400, 503)


def test_a_folder_without_a_site_is_refused(tmp_path):
    with pytest.raises(FileNotFoundError):
        serve.Site(str(tmp_path))


def test_the_server_starts_without_the_framework_or_any_ai_library():
    code = ("import sys, lesnet.serve; heavy = {'pyramid', 'numpy', 'PIL', 'onnxruntime', 'jinja2', 'requests', "
            "'pkg_resources', 'tensorflow'} & set(sys.modules); print(sorted(heavy)); sys.exit(bool(heavy))")
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_release_token_follows_content_only(monkeypatch, tmp_path):
    first = site.release_token()
    assert first == site.release_token()
    copy = tmp_path / 'static'
    site.shutil.copytree(site.STATIC, copy)
    monkeypatch.setattr(site, 'STATIC', str(copy))
    assert site.release_token() == first
    with open(copy / 'app' / 'app.css', 'a') as handle:
        handle.write('/* changed */')
    assert site.release_token() != first


def test_static_host_sends_the_same_headers():
    with open(os.path.join(os.path.dirname(__file__), '..', 'render.yaml'), encoding='utf-8') as handle:
        text = handle.read()
    checker = re.search(r'LESNET_CHECK_AT\n\s+value: (\S+)', text).group(1)
    rules = re.findall(r'- path: (\S+)\n\s+name: (\S+)\n\s+value: "?([^"\n]+)"?', text)
    assert {name: value for path, name, value in rules if path == '/*'} == {
        **site.SECURITY, 'Content-Security-Policy': site.policy(checker)}
    assert {path: value for path, name, value in rules if name == 'Cache-Control'} == {
        '/static/app/*': site.cache_rule('/static/app/x')}


def test_production_settings_start_the_quick_server(tmp_path, monkeypatch):
    from paste.deploy import loadapp
    started = []
    monkeypatch.setattr(serve.spot, 'answer', lambda *a: started.append(a))
    monkeypatch.setattr(serve.threading, 'Timer', lambda after, run, args: types.SimpleNamespace(
        start=lambda: run(*args), daemon=False))
    site.build(str(tmp_path / 'www'))
    ini = site.shutil.copy(os.path.join(os.path.dirname(__file__), '..', 'production.ini'), tmp_path)
    app = loadapp(f'config:{ini}')
    assert get(app, '/').status_int == 200 and started == [('GET', '/ready', b'')]
