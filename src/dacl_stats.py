"""Statistics of the local dacl10k FiftyOne export (Voxel51/dacl10k) for the report: split sizes, image sizes,
images / polygons per class, crack images per split.
usage: python -I src/dacl_stats.py public_data/dacl10k public_data/dacl10k_crack"""
import json, os, sys, collections

src, crack = sys.argv[1], sys.argv[2]
samples = json.load(open(os.path.join(src, 'samples.json'), encoding='utf-8'))['samples']
print('samples', len(samples))
print('tags', dict(collections.Counter(x['tags'][0] if x.get('tags') else None for x in samples)))
lab = [x for x in samples if x.get('semseg_ground_truth_filled') is not None]
print('labelled', len(lab), dict(collections.Counter(x['tags'][0] for x in lab)))

sizes = collections.Counter()
for x in lab:
    md = x.get('metadata') or {}
    sizes[(md.get('width'), md.get('height'))] += 1
print('distinct sizes', len(sizes))
for k, v in sizes.most_common(12):
    print('  size', k, v)
longs = sorted(max(w, h) for (w, h), v in sizes.items() for _ in range(v) if w and h)
if longs:
    print('long side min/median/max', longs[0], longs[len(longs) // 2], longs[-1])

img_cnt, poly_cnt = collections.Counter(), collections.Counter()
for x in lab:
    seen = set()
    for p in x['semseg_ground_truth_filled']['polylines']:
        poly_cnt[p['label']] += 1
        seen.add(p['label'])
    for s in seen:
        img_cnt[s] += 1
print('classes', len(img_cnt))
for k, v in img_cnt.most_common():
    print(f'  {k:15s} images {v:5d} ({v / len(lab) * 100:5.1f}%)  polygons {poly_cnt[k]}')

idx = json.load(open(os.path.join(crack, 'index.json')))
for sp in ('train', 'validation'):
    mem = [r for r in idx if r['split'] == sp]
    print('crack index', sp, len(mem), 'has_crack', sum(r['has_crack'] for r in mem))
print('crack index total', len(idx), 'has_crack', sum(r['has_crack'] for r in idx))
