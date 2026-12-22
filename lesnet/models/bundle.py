"""Fetch a released model bundle (a .tar.gz holding one folder) so a fresh deployment heals itself."""
import logging
import os
import shutil
import tarfile
import tempfile
import threading

import requests

log = logging.getLogger(__name__)
_lock = threading.Lock()


def ensure_bundle(url, home, name, files):
    """Return `<home>/<name>`, downloading and unpacking `url` first if any of `files` is missing.

    The bundle is unpacked beside its destination and moved into place whole, so a dropped connection can
    never leave half a model being served.
    """
    target = os.path.abspath(os.path.join(home, name))

    def complete():
        return all(os.path.exists(os.path.join(target, f)) for f in files)

    if complete():
        return target
    with _lock:                                   # several browsers can ask at once on a cold start
        if complete():
            return target
        os.makedirs(home, exist_ok=True)
        work = tempfile.mkdtemp(dir=home)
        try:
            archive = os.path.join(work, 'bundle.tar.gz')
            log.info("Fetching %s from %s", name, url)
            with requests.get(url, stream=True, timeout=600) as response:
                response.raise_for_status()
                with open(archive, 'wb') as handle:
                    for chunk in response.iter_content(1 << 20):
                        handle.write(chunk)
            with tarfile.open(archive) as tar:
                tar.extractall(work, filter='data')
            missing = [f for f in files if not os.path.exists(os.path.join(work, name, f))]
            if missing:
                raise FileNotFoundError(f'{url} has no {", ".join(missing)}')
            shutil.rmtree(target, ignore_errors=True)
            os.replace(os.path.join(work, name), target)
        finally:
            shutil.rmtree(work, ignore_errors=True)
    return target
