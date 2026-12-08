"""Probability-averaging ensemble of saved maps (runs/preds/<tag>/, save_preds.py). No training, no threshold tuned on own data.
Writes the averaged maps to runs/preds/<out>/ (same png format), per-image stats at every threshold in c.THRS
(stats_<thr>.json, the cache compare_paired.py reads) and eval.json (fixed 0.5 headline + sweep for reference).
usage: python src/ensemble_preds.py <out_tag> <tag1> <tag2> [<tag3> ...]
"""
import json, os, sys, time
import numpy as np, cv2
import crackseg as c

if __name__ == '__main__':
    c.be_polite(1)
    out, tags = sys.argv[1], sys.argv[2:]
    d = os.path.join(c.ROOT, 'runs', 'preds', out); os.makedirs(d, exist_ok=True)
    sp = json.load(open(os.path.join(c.OWN, 'splits.json')))['splits']
    names = sp['ft_train'] + sp['ft_val'] + sp['test']
    rd = lambda t, n: c.imread(os.path.join(c.ROOT, 'runs', 'preds', t, n + '.png'), cv2.IMREAD_GRAYSCALE).astype(np.float32)
    per = {t: [] for t in c.THRS}; t0 = time.time()
    for n in names:
        q = np.round(np.mean([rd(t, n) for t in tags], 0)).astype(np.uint8)
        cv2.imencode('.png', q)[1].tofile(os.path.join(d, n + '.png'))
        _, m = c.load_own(n); p = q.astype(np.float32) / 255
        for t in c.THRS:
            per[t].append(c.image_stats(p, m, t))
    for t in c.THRS:
        json.dump(per[t], open(os.path.join(d, f'stats_{t}.json'), 'w'))
    res = dict(tags=tags, n=len(names), at_0_5={k: round(v, 4) for k, v in c.summarize(per[0.5]).items()},
               sweep={str(t): {k: round(v, 4) for k, v in c.summarize(per[t]).items()} for t in c.THRS})
    json.dump(res, open(os.path.join(d, 'eval.json'), 'w'), indent=1)
    json.dump(dict(kind='ensemble_mean', tags=tags, n=len(names)), open(os.path.join(d, 'info.json'), 'w'))
    a = res['at_0_5']
    print(f"{out} = mean({', '.join(tags)})  {time.time() - t0:.0f}s")
    print(f"  @0.5 tolF1 {a['tol_f1']:.4f} tolP {a['tol_prec']:.4f} tolR {a['tol_rec']:.4f} IoU {a['iou']:.4f} "
          f"regRec {a['region_recall']:.4f} false/img {a['false_regions_per_img']:.2f}")
    print('  sweep tolF1:', {t: v['tol_f1'] for t, v in res['sweep'].items()})
