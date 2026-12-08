"""Paired comparison of models on the own dacl10k 80/10/10 test split, from the per-image stats in each <run>/eval_dacl_test.json
(eval_dacl_test.py). Pooled metrics as crackseg.summarize; 95% CI of each pairwise difference by a paired bootstrap over test images.
usage: python src/compare_dacl_test.py <run_dir> <run_dir> [...] [--thr 0.5|val] [--boot 10000]
"""
import argparse, itertools, json, os
import numpy as np
from compare_paired import pooled

KEYS = ['tol_f1', 'tol_prec', 'tol_rec', 'iou', 'region_recall', 'false_regions_per_img']

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('runs', nargs='+')
    ap.add_argument('--thr', default='0.5', choices=['0.5', 'val']); ap.add_argument('--boot', type=int, default=10000)
    a = ap.parse_args()
    tag = 'at_0_5' if a.thr == '0.5' else 'at_val_thr'
    R = {os.path.basename(os.path.normpath(r)): json.load(open(os.path.join(r, 'eval_dacl_test.json'))) for r in a.runs}
    n = {k: v['n'] for k, v in R.items()}; assert len(set(n.values())) == 1, n
    cols = list(next(iter(R.values()))[tag]['per_image'][0])
    X = {k: np.array([[s[c] for c in cols] for s in v[tag]['per_image']]) for k, v in R.items()}
    g = {k: x[:, cols.index('g')] for k, x in X.items()}
    assert all((v == next(iter(g.values()))).all() for v in g.values()), 'runs were not evaluated on the same test images'
    idx = np.random.default_rng(0).integers(0, len(next(iter(X.values()))), (a.boot, len(next(iter(X.values())))))
    full = {k: pooled(x.sum(0), cols) for k, x in X.items()}; B = {k: pooled(x[idx].sum(1), cols) for k, x in X.items()}
    print(f'dacl10k 80/10/10 test, {n[next(iter(n))]} images, thr {a.thr}')
    for k in R:
        print(f"  {k:22s} thr {R[k][tag]['thr']}  " + '  '.join(f'{m} {float(full[k][m]):.4f}' for m in KEYS))
    out = {}
    for p, q in itertools.combinations(R, 2):
        print(f'  {q} - {p}:')
        for m in KEYS:
            d = B[q][m] - B[p][m]; lo, hi = np.percentile(d, [2.5, 97.5])
            out[f'{q}-{p}:{m}'] = dict(diff=float(full[q][m] - full[p][m]), lo=float(lo), hi=float(hi))
            print(f'    {m:22s} {float(full[q][m] - full[p][m]):+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]' + ('  *' if lo > 0 or hi < 0 else ''))
    json.dump(dict(thr=a.thr, runs=a.runs, diffs=out), open(os.path.join(os.path.dirname(os.path.normpath(a.runs[0])), f'compare_dacl_test_{a.thr}.json'), 'w'), indent=1)
