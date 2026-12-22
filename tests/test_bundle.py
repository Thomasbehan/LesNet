"""Fetching a released model bundle on first use."""
import io
import tarfile

import pytest

from lesnet.models import bundle


def archive(names):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode='w:gz') as tar:
        for name in names:
            info = tarfile.TarInfo(f'v1/{name}')
            info.size = 5
            tar.addfile(info, io.BytesIO(b'model'))
    return buffer.getvalue()


class Download:
    """Stands in for requests.get(..., stream=True)."""

    def __init__(self, body):
        self.body, self.calls = body, 0

    def __call__(self, url, **_):
        self.calls += 1
        return self

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def raise_for_status(self):
        if self.body is None:
            raise OSError('404')

    def iter_content(self, _):
        yield self.body


def test_it_is_fetched_once_and_leaves_nothing_half_unpacked(tmp_path, monkeypatch):
    download = Download(archive(['heads.json']))
    monkeypatch.setattr(bundle.requests, 'get', download)
    for _ in range(2):
        folder = bundle.ensure_bundle('https://example.test/v1.tar.gz', str(tmp_path), 'v1', ['heads.json'])
        with open(f'{folder}/heads.json', 'rb') as handle:
            assert handle.read() == b'model'
    assert download.calls == 1
    assert [p.name for p in tmp_path.iterdir()] == ['v1']


@pytest.mark.parametrize('body', [None, archive(['something-else.json'])])
def test_a_failed_or_incomplete_download_leaves_nothing(tmp_path, monkeypatch, body):
    monkeypatch.setattr(bundle.requests, 'get', Download(body))
    with pytest.raises(OSError):
        bundle.ensure_bundle('https://example.test/v1.tar.gz', str(tmp_path), 'v1', ['heads.json'])
    assert list(tmp_path.iterdir()) == []
