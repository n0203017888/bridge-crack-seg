"""Own train/val/test split of all labelled dacl10k images (official train + validation pooled; the official
testdev set has no public labels). Stratified on has_crack (crack images ~25%), seed 0.
Within each stratum the names are shuffled once and cut as [test | val | train], so with the same seed a larger test
fraction contains the smaller split's test (and val) images.
usage: python src/make_dacl_split.py [TRAIN VAL TEST]   (percent, default 80 10 10)
  -> public_data/dacl10k_crack/split_<TRAIN>_<VAL>_<TEST>.json   e.g. split_80_10_10.json, split_70_10_20.json
"""
import json, os, random, sys
import crackseg as c

if __name__ == '__main__':
    pct = [int(x) for x in sys.argv[1:4]] if len(sys.argv) > 1 else [80, 10, 10]
    assert len(pct) == 3 and sum(pct) == 100, pct
    out = os.path.join(c.DACL, 'split_{}_{}_{}.json'.format(*pct))
    assert not os.path.exists(out), f'{out} exists; delete it on purpose to re-split'
    idx = json.load(open(os.path.join(c.DACL, 'index.json')))
    rng = random.Random(0); sp = dict(train=[], val=[], test=[])
    for has in (True, False):
        names = sorted(r['name'] for r in idx if r['has_crack'] == has); rng.shuffle(names)
        kt = round(pct[2] / 100 * len(names)); kv = round(pct[1] / 100 * len(names))
        sp['test'] += names[:kt]; sp['val'] += names[kt:kt + kv]; sp['train'] += names[kt + kv:]
    for v in sp.values():
        v.sort()
    hc = {r['name']: r['has_crack'] for r in idx}
    counts = {s: dict(n=len(v), crack=sum(hc[n] for n in v)) for s, v in sp.items()}
    json.dump(dict(seed=0, stratified_on='has_crack', source='official train + validation', percent=pct, counts=counts, **sp),
              open(out, 'w'), indent=0)
    print(counts, '->', out)
