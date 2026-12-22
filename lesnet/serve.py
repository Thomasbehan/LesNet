"""A server that is ready almost at once, for hosts that put idle services to sleep.

    python -m lesnet.serve dist/site

The app is plain files, so they are served straight from the folder `lesnet.site.build` wrote. The web framework and
the image libraries take fifteen times longer to import than this file. The page goes out first; the model is loaded
behind it, while the visitor is still pointing their camera, and the framework only if something asks for /predict.
"""
import gzip
import json
import os
import sys
import threading
import time

from waitress import create_server

from lesnet import spot
from lesnet.site import SECURITY, TYPES, cache_rule

SQUEEZE = ('.html', '.js', '.css', '.webmanifest')
BLOCK = 1 << 18
STATUS = {200: 'OK', 400: 'Bad Request', 405: 'Method Not Allowed', 503: 'Service Unavailable'}


class Site:
    def __init__(self, folder):
        self.files, self.small, self.api, self.lock = {}, {}, None, threading.Lock()
        folder = os.path.abspath(folder)
        for here, _, names in os.walk(folder):
            for name in names:
                full = os.path.join(here, name)
                self.files['/' + os.path.relpath(full, folder).replace(os.sep, '/')] = full
        if '/index.html' not in self.files:
            raise FileNotFoundError(f'{folder} has no index.html; run commands/build_site.py first')

    def __call__(self, environ, start_response):
        path, method = environ.get('PATH_INFO') or '/', environ['REQUEST_METHOD']
        name = '/index.html' if path == '/' else path
        if method in ('GET', 'HEAD') and name in self.files:         # an exact list, so no path can climb out of it
            return self.send(name, path, '200 OK', environ, start_response)
        if path in ('/ready', '/check'):
            return self.checker(method, path, environ, start_response)
        if path in ('/predict', '/labels'):
            return self.framework()(environ, start_response)
        if path == '/supported-diagnoses':
            start_response('302 Found', [('Location', '/'), ('Content-Length', '0')])
            return [b'']
        return self.send('/404.html', path, '404 Not Found', environ, start_response)

    def checker(self, method, path, environ, start_response):
        size = int(environ.get('CONTENT_LENGTH') or 0)
        body = environ['wsgi.input'].read(size) if size == spot.PHOTO_BYTES else b''
        code, reply = spot.answer(method, path, body)
        reply = json.dumps(reply, separators=(',', ':')).encode()
        start_response(f'{code} {STATUS[code]}', [
            ('Content-Type', 'application/json'), ('Cache-Control', 'no-store'), ('Access-Control-Allow-Origin', '*'),
            ('Content-Length', str(len(reply)))])
        return [reply]

    def framework(self):
        with self.lock:
            if self.api is None:
                import lesnet
                self.api = lesnet.main({})
        return self.api

    def send(self, name, path, status, environ, start_response):
        full, kind = self.files[name], os.path.splitext(name)[1]
        headers = [('Content-Type', TYPES.get(kind, 'application/octet-stream')),
                   ('Cache-Control', cache_rule(path) if status[0] == '2' else 'no-cache'), ('Vary', 'Accept-Encoding')]
        if kind == '.html':
            headers += SECURITY.items()
        if kind in SQUEEZE and 'gzip' in environ.get('HTTP_ACCEPT_ENCODING', ''):
            if name not in self.small:
                with open(full, 'rb') as handle:
                    self.small[name] = gzip.compress(handle.read(), 6)
            body, size = [self.small[name]], len(self.small[name])
            headers.append(('Content-Encoding', 'gzip'))
        else:
            size = os.path.getsize(full)
            body = None
        start_response(status, [*headers, ('Content-Length', str(size))])
        if environ['REQUEST_METHOD'] == 'HEAD':
            return [b'']
        return body or environ.get('wsgi.file_wrapper', chunks)(open(full, 'rb'), BLOCK)


def chunks(handle, size):
    with handle:
        while block := handle.read(size):
            yield block


def app(global_config=None, folder='www', **settings):
    """The site as a WSGI application, for `pserve production.ini`. Loads the model once the first page is out."""
    made = Site(folder)
    warm = threading.Timer(float(settings.get('warm_after', 1)), spot.answer, ('GET', '/ready', b''))
    warm.daemon = True
    warm.start()
    return made


def main(argv=None):
    started = time.perf_counter()
    folder = (argv or sys.argv[1:] or ['dist/site'])[0]
    port = int(os.environ.get('PORT', 6543))
    server = create_server(app(folder=folder), host='0.0.0.0', port=port, threads=8, url_scheme='https',
                           max_request_body_size=40 << 20)
    print(f'LesNet is ready on port {port} after {time.perf_counter() - started:.2f}s', flush=True)
    server.run()


if __name__ == '__main__':
    main()
