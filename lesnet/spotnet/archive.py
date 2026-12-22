"""List the ISIC archive's openly licensed photos, fetch them, and split them so that no person is on both sides.

Trained on: CC-0 and CC-BY only. CC-BY-NC photos are listed apart and only ever tested on.
"""
import collections
import concurrent.futures as cf
import io
import json
import os
import time

import numpy as np
import requests

API = 'https://api.isic-archive.com/api/v2/images/search/'
FREE, KEPT = ('CC-0', 'CC-BY'), 'CC-BY-NC'
KIND = {'clinical: close-up': 'clinic', 'clinical: overview': 'clinic', 'dermoscopic': 'derm',
        'TBP tile: close-up': 'tile'}
CANCER, BENIGN = [0, 1, 2], [4, 5, 6]                                 # places in net.LEAVES
EVERY = 10 ** 6
SIDE = 480


def queries():
    """What to ask the archive for, and how many at most."""
    for lic in FREE:
        for dx in ('Malignant', 'Indeterminate'):
            yield f'copyright_license:"{lic}" AND diagnosis_1:"{dx}"', EVERY
        benign = f'copyright_license:"{lic}" AND diagnosis_1:"Benign" AND image_type:'
        for kind in ('clinical: close-up', 'clinical: overview'):
            yield f'{benign}"{kind}"', EVERY
        yield f'{benign}"TBP tile: close-up"', 9000
        for sex in ('male', 'female'):                                # splits a long list so it can be read in parallel
            yield f'{benign}"dermoscopic" AND sex:"{sex}"', 14000
    for dx in ('Benign', 'Malignant', 'Indeterminate'):
        yield f'copyright_license:"{KEPT}" AND image_type:"clinical: close-up" AND diagnosis_1:"{dx}"', EVERY


def pages(query, most, session=None):
    session, url, params, rows = session or requests.Session(), API, {'query': query, 'limit': 100}, []
    while url and len(rows) < most:
        for attempt in range(6):
            try:
                reply = session.get(url, params=params, timeout=60)
                reply.raise_for_status()
                break
            except requests.RequestException:
                time.sleep(2 ** attempt)
        else:
            raise RuntimeError(f'the archive stopped answering: {query}')
        body = reply.json()
        rows += body['results']
        url, params = body.get('next'), None
    return rows


def flat(d):
    about, how = d['metadata']['clinical'], d['metadata'].get('acquisition', {})
    lesion = about.get('lesion_id') or d['isic_id']
    return {'id': d['isic_id'], 'free': d['copyright_license'] in FREE, 'kind': KIND.get(how.get('image_type')),
            'wide': how.get('image_type') == 'clinical: overview',
            'y': leaves([about.get(f'diagnosis_{k}') for k in range(1, 6)]),
            'patient': about.get('patient_id') or lesion, 'lesion': lesion, 'by': d.get('attribution') or '',
            'url': d['files']['full']['url']}


def leaves(dx):
    """The conditions a diagnosis allows: one if it is specific, several if it only says benign or malignant."""
    top, s = dx[0], ' '.join(d for d in dx if d).lower()
    if 'actinic keratosis' in s:
        return [3]
    if top == 'Malignant':
        named = (('melanoma', 2), ('basal cell', 0), ('squamous cell', 1), ('keratoacanthoma', 1), ('bowen', 1))
        return CANCER if 'collision' in s else next(([leaf] for key, leaf in named if key in s), CANCER)
    if top == 'Benign':
        keratoses = ('seborrheic keratosis', 'solar lentigo', 'lichen planus like', 'pigmented benign keratosis')
        if any(k in s for k in keratoses):
            return [5]
        if 'nevus' in s or 'melanocytic proliferation' in s:
            return [4]
        return [6] if dx[1] and dx[2] else BENIGN
    return None                                                       # atypical or undecided: no usable answer


def split(rows, seed=0):
    """Give every photo a set.

    train, val    openly licensed, no person in both
    clinic2       openly licensed clinic photos from hospitals that train and val never saw
    test          the restricted photos, of people who appear nowhere else
    """
    rows = [r for r in rows if r['y'] and r['kind']]
    free = [r for r in rows if r['free']]
    first = ('ufes', 'espirito santo', 'espírito santo')              # the one large clinic-photo source we train on
    away = {r['id'] for r in free if r['kind'] == 'clinic' and not any(k in r['by'].lower() for k in first)}
    held = {r['patient'] for r in free if r['id'] in away}
    people = sorted({r['patient'] for r in free} - held)
    val = set(np.random.default_rng(seed).permutation(people)[:len(people) // 8])
    known = {r['patient'] for r in free} | {r['lesion'] for r in free}
    out = []
    for r in rows:
        if not r['free']:
            name = None if r['patient'] in known or r['lesion'] in known else 'test'
        elif r['id'] in away:
            name = 'clinic2'
        else:
            name = None if r['patient'] in held else 'val' if r['patient'] in val else 'train'
        if name:
            out.append({**r, 'set': name})
    return out


def shrink(raw):
    from PIL import Image
    image = Image.open(io.BytesIO(raw))
    image.draft('RGB', (SIDE * 2, SIDE * 2))
    image = image.convert('RGB')
    k = SIDE / min(image.size)
    if k < 1:
        image = image.resize((round(image.width * k), round(image.height * k)), Image.LANCZOS)
    out = io.BytesIO()
    image.save(out, 'JPEG', quality=91)
    return out.getvalue()


def fetch(rows, folder, workers=24):
    """Save every photo at `SIDE` pixels, skipping those already there. Returns the ids that would not come."""
    os.makedirs(folder, exist_ok=True)

    def one(row):
        path = os.path.join(folder, row['id'] + '.jpg')
        if os.path.exists(path):
            return None
        for attempt in range(6):
            try:
                reply = requests.get(row['url'], timeout=90)
                reply.raise_for_status()
                with open(path + '.part', 'wb') as handle:
                    handle.write(shrink(reply.content))
                os.replace(path + '.part', path)
                return None
            except (requests.RequestException, OSError):
                time.sleep(2 ** attempt)
        return row['id']
    with cf.ThreadPoolExecutor(workers) as pool:
        return [i for i in pool.map(one, rows) if i]


def build(folder):
    """`folder/photos.json` and `folder/photos/`: everything training needs."""
    found = {}
    with cf.ThreadPoolExecutor(8) as pool:
        for rows in pool.map(lambda job: pages(*job), queries()):
            found.update((r['isic_id'], flat(r)) for r in rows)
    rows = split(found.values())
    missing = set(fetch(rows, os.path.join(folder, 'photos')))
    rows = [r for r in rows if r['id'] not in missing]
    with open(os.path.join(folder, 'photos.json'), 'w', encoding='utf-8') as handle:
        json.dump(rows, handle)
    print(collections.Counter((r['set'], r['kind']) for r in rows).most_common(), 'missing', len(missing))
