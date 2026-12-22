"""The app as plain files, so that it can be served without starting the Python web framework.

`build()` asks the real application for each page and writes the answer to a folder. A static host can serve that
folder as it is, and `lesnet.serve` serves it in a fraction of a second on a small machine.
"""
import hashlib
import os
import shutil

from lesnet.config.model import ModelConfig

STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'static')
YEAR, HOUR = 'public, max-age=31536000, immutable', 'public, max-age=3600'


def policy(check_at=''):
    """What the page may load and talk to: this site, its fonts, and the checker if that lives somewhere else."""
    return '; '.join([
        "default-src 'none'",
        "script-src 'self'",
        "worker-src 'self'",
        ' '.join(["connect-src 'self'", check_at]).strip(),
        "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com",
        "font-src https://fonts.gstatic.com",
        "img-src 'self' blob: data:",
        "media-src 'self' blob: mediastream:",
        "manifest-src 'self'",
        "base-uri 'none'",
        "form-action 'none'",
        "frame-ancestors 'self'",
    ])


# Headers for each path, first match wins. render.yaml repeats them for the static host; a test keeps the two alike.
SECURITY = {'Content-Security-Policy': policy(ModelConfig.CHECK_AT), 'Referrer-Policy': 'no-referrer',
            'X-Content-Type-Options': 'nosniff'}
TYPES = {
    '.html': 'text/html; charset=UTF-8', '.js': 'text/javascript; charset=UTF-8', '.css': 'text/css; charset=UTF-8',
    '.json': 'application/json', '.webmanifest': 'application/manifest+json', '.png': 'image/png',
    '.jpg': 'image/jpeg',
}


def cache_rule(path):
    """Pages are always checked for a newer version; files whose address changes with their content never are."""
    if path.startswith('/static/app/'):
        return YEAR
    return HOUR if path.startswith('/static/') else 'no-cache'


def app_files():
    """Everything the page needs offline, in a fixed order."""
    return ['app/' + f for f in sorted(os.listdir(os.path.join(STATIC, 'app'))) if f not in ('sw.js', 'CREDITS.md')]


def release_token():
    """Changes only when a file does, so waking a sleeping server never empties anyone's cache."""
    digest = hashlib.sha256()
    for name in [*app_files(), 'app/sw.js', 'favicon-32.png', 'apple-touch-icon.png']:
        with open(os.path.join(STATIC, name), 'rb') as handle:
            digest.update(name.encode() + handle.read())
    return digest.hexdigest()[:10]


def build(out):
    """Write the site to the folder `out`, replacing what was there."""
    from pyramid.request import Request

    import lesnet
    app = lesnet.main({})
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    for path, name in (('/', 'index.html'), ('/sw.js', 'sw.js'), ('/manifest.webmanifest', 'manifest.webmanifest'),
                       ('/no-such-page', '404.html')):
        with open(os.path.join(out, name), 'wb') as handle:
            handle.write(Request.blank(path).get_response(app).body)
    shutil.copytree(STATIC, os.path.join(out, 'static'), ignore=shutil.ignore_patterns('CREDITS.md'))
    return out
