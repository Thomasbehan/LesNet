"""Put the app's screens and its model inside the Android project, so that the phone app needs no server.

    python -m commands.build_phone_app
    cd android
    ./gradlew testDebugUnitTest assembleDebug

The model is the released one the website uses, with its large weights stored at half size. The unit test holds the
phone's answers for the sample photos to the website's.
"""
import argparse
import json
import os
import re
import shutil
import sys

import numpy as np

from lesnet import site
from lesnet.config.model import ModelConfig
from lesnet.models.npu import plain

ANDROID = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'android', 'app', 'src')
FONT = 'https://fonts.googleapis.com/css2?family=Roboto+Flex:opsz,wdth,wght@8..144,100..151,300..700&display=swap'


def screens(out, font=None):
    """The website's own files, without the parts that only make sense in a browser."""
    site.build(out)
    for name in ('sw.js', 'manifest.webmanifest', '404.html'):
        os.remove(os.path.join(out, name))
    page = os.path.join(out, 'index.html')
    with open(page, encoding='utf-8') as handle:
        html = handle.read()
    html, dropped = re.subn(r'<link rel="manifest"[^>]*>\s*| data-sw="[^"]*"', '', html)
    if dropped != 2:
        raise ValueError('the page no longer looks the way this script expects')
    rules = re.sub(r" https://\S+?(?=[; ]|$)|; frame-ancestors [^;]*", '', site.policy())
    rules = rules.replace('font-src', "font-src 'self'")
    html = html.replace('<meta charset="utf-8">',
                        f'<meta charset="utf-8">\n<meta http-equiv="Content-Security-Policy" content="{rules}">')
    with open(page, 'w', encoding='utf-8', newline='\n') as handle:
        handle.write(html)
    if font:
        css, file = font
        with open(os.path.join(out, 'static', 'app', 'font.woff2'), 'wb') as handle:
            handle.write(file)
        with open(os.path.join(out, 'static', 'app', 'app.css'), 'a', encoding='utf-8', newline='\n') as handle:
            handle.write('\n' + css)
    return out


def fetch_font():
    """Roboto Flex (SIL Open Font Licence), the Latin letters only, as a style rule and a file."""
    import requests
    modern = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) '
                            'Chrome/130.0.0.0 Safari/537.36'}                  # anything older is sent a larger format
    sheet = requests.get(FONT, headers=modern, timeout=60)
    sheet.raise_for_status()
    rule = re.search(r'/\* latin \*/\s*(@font-face \{.*?\})', sheet.text, re.S).group(1)
    where = re.search(r'url\((https://fonts\.gstatic\.com/[^)]+)\)', rule).group(1)
    file = requests.get(where, timeout=60)
    file.raise_for_status()
    return rule.replace(where, 'font.woff2') + '\n', file.content


def model(encoder, heads, out):
    """The encoder's graph, its weights, and the small final step.

    The large weights are stored at half size. The scales and offsets keep their full size: they are a third of a
    megabyte in all, and rounding them lowers every cancer score a little.
    """
    import onnx
    os.makedirs(out, exist_ok=True)
    export = os.path.join(encoder, 'export')
    weights = np.fromfile(os.path.join(export, 'encoder_fp32.onnx.data'), '<f4')
    half = weights.astype('<f2')
    if not np.isfinite(half).all():
        raise ValueError('a weight is too large to store at half size')
    half.tofile(os.path.join(out, 'weights.bin'))
    full = onnx.load(os.path.join(export, 'encoder_fp32.onnx'), load_external_data=False)
    with open(os.path.join(out, 'whole.bin'), 'wb') as handle:         # where it goes, how many, then the numbers
        for tensor in full.graph.initializer:
            if tensor.external_data and len(tensor.dims) == 1:
                place = {e.key: int(e.value) for e in tensor.external_data if e.key != 'location'}
                at, count = place['offset'] // 4, place['length'] // 4
                handle.write(np.array([at, count], '<i4').tobytes() + weights[at:at + count].tobytes())
    shutil.copyfile(os.path.join(export, 'encoder_fp32.onnx'), os.path.join(out, 'encoder.onnx'))
    onnx.save(plain(full), os.path.join(out, 'encoder-npu.onnx'))       # the same weights, in steps an AI chip knows
    shutil.copyfile(heads, os.path.join(out, 'heads.json'))


def answers(encoder, heads, out):
    """What the website says about each sample photo, for the unit test to hold the phone to."""
    from PIL import Image

    from lesnet.spot import Checker
    check = Checker(encoder, heads)
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    want = {}
    photos = os.path.join(site.STATIC, 'app')
    for name in sorted(f for f in os.listdir(photos) if f.startswith('sample-')):
        with Image.open(os.path.join(photos, name)) as image:
            side = min(image.size)
            left, top = (image.width - side) // 2, (image.height - side) // 2
            pixels = image.convert('RGB').crop((left, top, left + side, top + side)).resize((256, 256), Image.BICUBIC)
        bare = pixels.tobytes()
        with open(os.path.join(out, name[:-4] + '.rgb'), 'wb') as handle:
            handle.write(bare)
        want[name[:-4]] = check(bare)
    with open(os.path.join(out, 'answers.json'), 'w', encoding='utf-8') as handle:
        json.dump(want, handle)


def main(argv=None):
    from lesnet.models.bundle import ensure_bundle
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--models', default='models/jepa', help='where released models are kept')
    args = parser.parse_args(argv)
    encoder = ensure_bundle(ModelConfig.JEPA_URLS['small'], args.models, 'small',
                            ['jepa_config.json', 'export/encoder_fp32.onnx.data'])
    heads = os.path.join(ensure_bundle(ModelConfig.SPOT_URL, args.models, ModelConfig.SPOT_VERSION, ['heads.json']),
                         'heads.json')
    assets = os.path.join(ANDROID, 'main', 'assets')
    shutil.rmtree(assets, ignore_errors=True)
    screens(os.path.join(assets, 'site'), fetch_font())
    model(encoder, heads, os.path.join(assets, 'model'))
    answers(encoder, heads, os.path.join(ANDROID, 'test', 'resources', 'samples'))
    size = sum(os.path.getsize(os.path.join(here, name)) for here, _, names in os.walk(assets) for name in names)
    print(f'{os.path.relpath(assets)}: {size / 1e6:.0f} MB')
    return 0


if __name__ == '__main__':
    sys.exit(main())
