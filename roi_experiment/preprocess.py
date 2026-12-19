"""Build a separate scene-grouped COCO ROI dataset. Never modifies the source.

Run: python -B roi_prepare.py  (fails if roi_experiment already exists).
"""
import collections
import csv
import hashlib
import json
import math
import re
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy.fft import dctn

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from densenet121 import BASE, CLASS_NAMES, DEFAULT_ZIP

SOURCE = BASE / 'results' / '_dataset' / Path(DEFAULT_ZIP).stem / 'train'
OUT = Path(__file__).resolve().parent / 'prepared_v2'
SEED = 42
PADDING = 0.20  # Fraction of box width/height added on each side.
NEIGHBOR_SECONDS = 30
PHASH_DISTANCE = 4
SIZE = 224


def name_key(image):
    name = image.get('extra', {}).get('name') or image['file_name'].split('.rf.')[0]
    name = Path(name).name.lower()
    name = re.sub(r'^(copy[-_ ]of[-_ ]|copy[-_ ])+', '', name)
    name = re.sub(r'\.(jpe?g|png)$', '', name)
    # Edits of timestamped frames are treated as the same source frame.
    return re.sub(r'(_edit.*)$', '', name)


def timestamp(name):
    match = re.search(r'(?:img|pxl)[_-]?(20\d{6})[_-]?(\d{6})', name, re.I)
    if match:
        try:
            return datetime.strptime(''.join(match.groups()), '%Y%m%d%H%M%S')
        except ValueError:
            pass
    return None


def phash(path):
    with Image.open(path) as im:
        im = im.convert('L').resize((32, 32), Image.Resampling.LANCZOS)
        coeff = dctn(np.asarray(im, dtype=float), norm='ortho')[:8, :8].ravel()[1:]
        return coeff > np.median(coeff)


def save_csv(path, rows, fields):
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def main():
    if OUT.exists():
        raise FileExistsError(f'Refusing to overwrite existing output: {OUT}')
    coco = json.loads((SOURCE / '_annotations.coco.json').read_text(encoding='utf-8'))
    images = sorted(coco['images'], key=lambda x: x['id'])
    ids = {im['id']: i for i, im in enumerate(images)}
    categories = {x['id']: x['name'] for x in coco['categories']}
    parent = list(range(len(images)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[max(a, b)] = min(a, b)

    keys, digests, hashes = [], [], []
    key_first, hash_first = {}, {}
    for i, im in enumerate(images):
        path = SOURCE / im['file_name']
        key = name_key(im)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        keys.append(key); digests.append(digest); hashes.append(phash(path))
        if key in key_first: union(i, key_first[key])
        else: key_first[key] = i
        if digest in hash_first: union(i, hash_first[digest])
        else: hash_first[digest] = i
    times = sorted((t, i) for i, key in enumerate(keys) if (t := timestamp(key)))
    temporal_edges = 0
    for (a, i), (b, j) in zip(times, times[1:]):
        if (b - a).total_seconds() <= NEIGHBOR_SECONDS:
            union(i, j); temporal_edges += 1
    hashes = np.asarray(hashes)
    near_edges = []
    for i in range(len(images)):
        distances = np.count_nonzero(hashes[i + 1:] != hashes[i], axis=1)
        for off in np.flatnonzero(distances <= PHASH_DISTANCE):
            j = i + 1 + int(off)
            near_edges.append((i, j, int(distances[off])))
            union(i, j)
    groups = [find(i) for i in range(len(images))]
    ann_by_image = collections.defaultdict(list)
    invalid = []
    for ann in coco['annotations']:
        if categories.get(ann['category_id']) not in CLASS_NAMES:
            invalid.append((ann['id'], 'unknown category')); continue
        if ann['image_id'] not in ids:
            invalid.append((ann['id'], 'missing image')); continue
        im = images[ids[ann['image_id']]]
        try:
            x, y, w, h = map(float, ann['bbox'])
            valid = all(map(math.isfinite, (x, y, w, h))) and w > 0 and h > 0 and x < im['width'] and y < im['height'] and x + w > 0 and y + h > 0
        except (ValueError, TypeError, KeyError):
            valid = False
        if not valid or ann.get('iscrowd', 0):
            invalid.append((ann['id'], 'invalid bbox' if not valid else 'crowd')); continue
        ann_by_image[ann['image_id']].append(ann)

    # Choose a deterministic group split that balances object labels and image counts.
    unique_groups = sorted(set(groups)); gi = {g: i for i, g in enumerate(unique_groups)}
    counts = np.zeros((len(gi), len(CLASS_NAMES) + 1), dtype=int)
    for i, im in enumerate(images):
        counts[gi[groups[i]], -1] += 1
        for a in ann_by_image[im['id']]: counts[gi[groups[i]], CLASS_NAMES.index(categories[a['category_id']])] += 1
    total = counts.sum(axis=0); rng = np.random.default_rng(SEED)
    best, best_score = None, float('inf')
    for _ in range(2000):
        order = rng.permutation(len(gi)); shuffled = counts[order, -1].cumsum()
        n_test = max(1, int(np.searchsorted(shuffled, total[-1] * .10)) + 1)
        n_val = max(n_test + 1, int(np.searchsorted(shuffled, total[-1] * .20)) + 1)
        split = np.zeros(len(gi), dtype=int); split[order[:n_test]] = 2; split[order[n_test:n_val]] = 1
        sums = np.array([counts[split == s].sum(axis=0) for s in range(3)])
        if np.any(sums[:, :-1] == 0): continue
        score = np.square(sums / total - np.array([.8, .1, .1])[:, None]).sum()
        if score < best_score: best, best_score = split, score
    if best is None: raise RuntimeError('Cannot create group split with every class; review scene grouping.')
    split_names = ['train', 'val', 'test']
    splits = [split_names[best[gi[g]]] for g in groups]
    OUT.mkdir()
    (OUT / 'crops').mkdir()
    image_rows, crop_rows, review = [], [], []
    for i, im in enumerate(images):
        anns = ann_by_image[im['id']]; classes = sorted({categories[a['category_id']] for a in anns})
        image_rows.append(dict(image_id=im['id'], filename=im['file_name'], source_name=keys[i], sha256=digests[i], scene_id=groups[i], split=splits[i], labels='|'.join(classes)))
        if len(classes) > 1:
            review.append(dict(image_id=im['id'], annotation_id='', reason='multiple damage classes in image', filename=im['file_name'], split=splits[i]))
        with Image.open(SOURCE / im['file_name']) as original:
            original = original.convert('RGB'); W, H = original.size
            for ann in anns:
                x, y, w, h = map(float, ann['bbox'])
                left, top = max(0, math.floor(x-PADDING*w)), max(0, math.floor(y-PADDING*h))
                right, bottom = min(W, math.ceil(x+w+PADDING*w)), min(H, math.ceil(y+h+PADDING*h))
                if right <= left or bottom <= top:
                    invalid.append((ann['id'], 'empty crop')); continue
                crop = original.crop((left, top, right, bottom))
                crop = ImageOps.pad(crop, (SIZE, SIZE), method=Image.Resampling.LANCZOS, color=(0, 0, 0))
                label = categories[ann['category_id']]; rel = f'crops/{ann["id"]}.png'
                crop.save(OUT / rel)
                crop_rows.append(dict(annotation_id=ann['id'], image_id=im['id'], filename=im['file_name'], scene_id=groups[i], split=splits[i], label=label, class_id=CLASS_NAMES.index(label), crop=rel, bbox=json.dumps(ann['bbox']), crop_bounds=json.dumps([left, top, right, bottom]), bbox_fraction=round(w*h/(W*H), 6)))
                if w*h/(W*H) < .01 or x < 0 or y < 0 or x+w > W or y+h > H:
                    review.append(dict(image_id=im['id'], annotation_id=ann['id'], reason='small or boundary-crossing box', filename=im['file_name'], split=splits[i]))
    save_csv(OUT/'images.csv', image_rows, ['image_id','filename','source_name','sha256','scene_id','split','labels'])
    save_csv(OUT/'objects.csv', crop_rows, ['annotation_id','image_id','filename','scene_id','split','label','class_id','crop','bbox','crop_bounds','bbox_fraction'])
    save_csv(OUT/'review_candidates.csv', review, ['image_id','annotation_id','reason','filename','split'])
    save_csv(OUT/'excluded_annotations.csv', [dict(annotation_id=a, reason=b) for a,b in invalid], ['annotation_id','reason'])
    save_csv(OUT/'near_duplicate_pairs.csv', [dict(image_a=images[i]['file_name'],image_b=images[j]['file_name'],distance=d,split_a=splits[i],split_b=splits[j]) for i,j,d in near_edges], ['image_a','image_b','distance','split_a','split_b'])
    before = collections.Counter(categories[a['category_id']] for a in coco['annotations'] if categories.get(a['category_id']) in CLASS_NAMES)
    after = {s: dict(collections.Counter(r['label'] for r in crop_rows if r['split']==s)) for s in split_names}
    multi_images = {im['image_id'] for im in image_rows if len(im['labels'].split('|')) > 1}
    report = dict(seed=SEED, padding_per_side=PADDING, resize='224x224 aspect-preserving black letterbox', original_images=len(images), original_annotations=dict(before), usable_objects_by_split=after, images_by_split=dict(collections.Counter(splits)), scene_groups=len(unique_groups), largest_scene_group=max(collections.Counter(groups).values()), timestamped_images=len(times), temporal_edges=temporal_edges, phash_threshold=PHASH_DISTANCE, near_duplicate_pairs=len(near_edges), near_pairs_cross_split=sum(splits[i]!=splits[j] for i,j,_ in near_edges), exact_hash_cross_split=sum(len({splits[i] for i,d in enumerate(digests) if d==digest})>1 for digest in set(digests)), group_cross_split=sum(len({splits[i] for i,g in enumerate(groups) if g==group})>1 for group in set(groups)), multi_class_images=len(multi_images), objects_from_multiclass_images=sum(r['image_id'] in multi_images for r in crop_rows), excluded_annotations=len(invalid), limitations='Heuristic names, 30-second timestamps, exact hashes and perceptual hashes cannot establish all scene relationships. Review camera/session metadata and flagged pairs before training.')
    (OUT/'summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    # First eight deterministic samples per class, with source ids for traceability.
    previews = Image.new('RGB', (4*224, 5*2*250), 'white'); draw = ImageDraw.Draw(previews)
    for c, label in enumerate(CLASS_NAMES):
        selected = [r for r in crop_rows if r['label']==label][:8]
        for k, row in enumerate(selected):
            x, y = (k%4)*224, (c*2+k//4)*250
            with Image.open(OUT/row['crop']) as crop: previews.paste(crop, (x,y))
            draw.text((x+2,y+226), f'{label}  annotation {row["annotation_id"]}', fill='black')
    previews.save(OUT/'crop_previews.jpg', quality=90)
    print(json.dumps(report, indent=2))


if __name__ == '__main__': main()
