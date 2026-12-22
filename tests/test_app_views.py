"""The app's page, offline worker and manifest, as the web framework serves them."""
import json
import re

import pytest
from pyramid.request import Request

import lesnet


@pytest.fixture(scope='module')
def site():
    return lesnet.main({})


def get(site, path):
    return Request.blank(path).get_response(site)


def test_home_is_the_app_and_keeps_the_disclaimer(site):
    page = get(site, '/')
    assert page.status_int == 200
    assert 'data-check=""' in page.text                              # photos go to this same server
    assert 'data-sw="/sw.js"' in page.text
    assert '<small>Research preview</small>' in page.text                # on every screen, before anyone takes a photo
    script = get(site, re.search(r'src="(/static/app/app\.js[^"]*)"', page.text).group(1))
    assert 'Research and triage tool, not a diagnostic device.' in script.text


def test_the_browser_limits_who_the_page_can_talk_to(site):
    policy = dict(rule.split(' ', 1) for rule in get(site, '/').headers['Content-Security-Policy'].split('; '))
    assert policy['connect-src'].split() == ["'self'"]
    assert policy['default-src'] == policy['form-action'] == "'none'"
    assert "'unsafe-eval'" not in policy['script-src'] and "'unsafe-inline'" not in policy['script-src']


def test_worker_and_manifest(site):
    worker = get(site, '/sw.js')
    assert worker.content_type == 'text/javascript' and 'max-age=0' in worker.headers['Cache-Control']
    manifest = get(site, '/manifest.webmanifest')
    assert manifest.content_type == 'application/manifest+json'
    body = json.loads(manifest.body)
    assert body['display'] == 'standalone'
    for icon in body['icons']:
        assert get(site, icon['src']).content_type == 'image/png'


def test_old_diagnoses_page_leads_home(site):
    reply = get(site, '/supported-diagnoses')
    assert reply.status_int == 302 and reply.location.endswith('/')


def test_unknown_page_is_a_friendly_404(site):
    reply = get(site, '/nope')
    assert reply.status_int == 404 and 'Check a spot' in reply.text
