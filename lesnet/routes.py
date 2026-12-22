from pyramid.static import QueryStringConstantCacheBuster

from lesnet.site import release_token


def includeme(config):
    config.add_static_view('static', 'static', cache_max_age=3600)
    # The ?x= token on static addresses changes only when a file does, so browsers never keep a stale script and
    # never fetch an unchanged one again.
    config.add_cache_buster('lesnet:static/', QueryStringConstantCacheBuster(release_token()))
    config.add_route('home', '/')
    config.add_route('supported-diagnoses', '/supported-diagnoses')
    config.add_route('service-worker', '/sw.js')
    config.add_route('manifest', '/manifest.webmanifest')
    config.add_route('ready', '/ready')
    config.add_route('check', '/check')
    config.add_route('predict', '/predict')
    config.add_route('labels', '/labels')
