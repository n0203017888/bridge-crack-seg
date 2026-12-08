"""Convert dacl10k (FiftyOne export) into a compact binary crack-segmentation cache.

For every labelled image (train + validation) writes
    <out>/images/<name>.jpg   image resized so that the long side is <= LONG
    <out>/masks/<name>.png    0 = background, 1 = Crack, 255 = ignore (ACrack / alligator crack)
and <out>/index.json listing name, split, has_crack.

dacl10k is CC BY-NC 4.0: research use only, weights trained on it must not ship commercially.
"""
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, cv2

LONG = 1024


def work(args):
    src, out, x = args
    name = x['name']
    im = cv2.imdecode(np.fromfile(os.path.join(src, x['filepath']), dtype=np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        return None
    h, w = im.shape[:2]
    s = min(1.0, LONG / max(h, w))
    nh, nw = round(h * s), round(w * s)
    if s < 1:
        im = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA)
    m = np.zeros((nh, nw), np.uint8)
    polys = x['semseg_ground_truth_filled']['polylines']
    for label, val in (('ACrack', 255), ('Crack', 1)):  # Crack drawn last so it wins over ignore
        for p in polys:
            if p['label'] != label:
                continue
            for ring in p['points']:
                pts = np.round(np.array(ring) * [nw, nh]).astype(np.int32)
                if len(pts) >= 3:
                    cv2.fillPoly(m, [pts], val)
    cv2.imencode('.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(os.path.join(out, 'images', name + '.jpg'))
    cv2.imencode('.png', m)[1].tofile(os.path.join(out, 'masks', name + '.png'))
    return dict(name=name, split=x['tags'][0], has_crack=bool((m == 1).any()))


if __name__ == '__main__':
    src, out = sys.argv[1], sys.argv[2]
    os.makedirs(os.path.join(out, 'images'), exist_ok=True)
    os.makedirs(os.path.join(out, 'masks'), exist_ok=True)
    samples = json.load(open(os.path.join(src, 'samples.json'), encoding='utf-8'))['samples']
    todo = [(src, out, x) for x in samples if x.get('semseg_ground_truth_filled') is not None]
    with ProcessPoolExecutor(12) as ex:
        idx = [r for r in ex.map(work, todo, chunksize=32) if r]
    json.dump(idx, open(os.path.join(out, 'index.json'), 'w'))
    for sp in ('train', 'validation'):
        mem = [r for r in idx if r['split'] == sp]
        print(sp, len(mem), 'with crack', sum(r['has_crack'] for r in mem))
