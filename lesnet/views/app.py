"""The app: its page, offline worker and install manifest, and the checker the page sends photos to.

A photo is scored by this server and never stored. A live site usually serves the pages as plain files (lesnet/site.py,
lesnet/serve.py); these views are where they are defined, and what development.ini runs.
"""
import os

from pyramid.httpexceptions import HTTPFound
from pyramid.response import FileResponse
from pyramid.view import view_config

from lesnet import spot
from lesnet.config.model import ModelConfig
from lesnet.site import SECURITY, STATIC, app_files


@view_config(route_name='home', renderer='lesnet:templates/app.jinja2')
def home_view(request):
    request.response.headers.update(SECURITY)
    request.response.cache_control = 'no-cache'          # always revalidated, so a release reaches everyone
    files = [request.static_path(f'lesnet:static/{name}') for name in [*app_files(), 'favicon-32.png']]
    return {'check': ModelConfig.CHECK_AT, 'files': ' '.join([*files, '/manifest.webmanifest'])}


@view_config(route_name='ready', renderer='json')
@view_config(route_name='check', renderer='json')
def check_view(request):
    """/ready wakes the model and returns its cut-offs. /check scores one photo, sent as bare pixels."""
    body = request.body if request.content_length == spot.PHOTO_BYTES else b''
    request.response.status_int, reply = spot.answer(request.method, request.path, body)
    request.response.headers.update({'Cache-Control': 'no-store', 'Access-Control-Allow-Origin': '*'})
    return reply


@view_config(route_name='supported-diagnoses')
def supported_diagnoses_view(request):
    """The old list of diagnoses described the server model. The app's Accuracy page replaces it."""
    return HTTPFound(location=request.route_path('home'))


@view_config(route_name='service-worker')
def service_worker_view(request):
    """Served from the root, because a worker may only control pages at or below its own address."""
    return FileResponse(os.path.join(STATIC, 'app', 'sw.js'), request=request, cache_max_age=0,
                        content_type='text/javascript')


@view_config(route_name='manifest', renderer='json')
def manifest_view(request):
    request.response.content_type = 'application/manifest+json'

    def icon(name, size, purpose):
        return {'src': request.static_path(f'lesnet:static/app/{name}'), 'sizes': f'{size}x{size}',
                'type': 'image/png', 'purpose': purpose}

    return {
        'name': 'LesNet', 'short_name': 'LesNet', 'id': '/', 'start_url': '/', 'scope': '/',
        'description': 'Check a skin spot and track it over time. Research preview, not a diagnostic device.',
        'display': 'standalone', 'orientation': 'any',
        'background_color': '#041426', 'theme_color': '#0c3c6c',
        'icons': [icon('icon-192.png', 192, 'any'), icon('icon-512.png', 512, 'any'),
                  icon('icon-512.png', 512, 'maskable')],
    }
