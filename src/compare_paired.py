"""Paired comparison of models on all 172 own images from saved probability maps (runs/preds/<tag>/, save_preds.py).
Metrics are pooled over images exactly like crackseg.summarize; the CI is a paired bootstrap over images
(resample the 172 images with replacement, same resample for both models).
usage: python src/compare_paired.py <tagA> <tagB> [--thr 0.5] [--boot 10000]
  -> prints overall metrics, per-image wins and 95% CIs of B - A; writes runs/preds/compare_<A>_vs_<B>.json
"""
import argparse, json, os
import numpy as np, cv2
import crackseg as c

KEYS = ['tol_f1', 'tol_prec', 'tol_rec', 'iou', 'region_recall', 'false_regions_per_img']


def stats(tag, names, thr):
    path = os.path.join(c.ROOT, 'runs', 'preds', tag, f'stats_{thr}.json')
    if os.path.exists(path):
        return json.load(open(path))
    out = []
    for n in names:
        _, m = c.load_own(n)
        p = c.imread(os.path.join(c.ROOT, 'runs', 'preds', tag, n + '.png'), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255
        out.append(c.image_stats(p, m, thr))
    json.dump(out, open(path, 'w'))
    return out


def pooled(counts, cols):
    """counts: (..., n_keys) summed arrays -> dict of metric arrays (vectorised summarize)."""
    g = lambda k: counts[..., cols.index(k)].astype(np.float64)
    f = lambda a, b: 2 * a * b / np.maximum(a + b, 1e-9)
    tp, p, gt = g('tp'), g('p'), g('g')
    tpr, trc = g('p_near') / np.maximum(p, 1), g('g_near') / np.maximum(gt, 1)
    return dict(tol_f1=f(tpr, trc), tol_prec=tpr, tol_rec=trc, iou=tp / np.maximum(p + gt - tp, 1),
                region_recall=g('g_hit') / np.maximum(g('g_reg'), 1), false_regions_per_img=g('p_false') / g('n'))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('a'); ap.add_argument('b')
    ap.add_argument('--thr', type=float, default=0.5); ap.add_argument('--boot', type=int, default=10000)
    a = ap.parse_args()
    c.be_polite(1)
    sp = json.load(open(os.path.join(c.OWN, 'splits.json')))['splits']
    names = sp['ft_train'] + sp['ft_val'] + sp['test']
    S = {t: stats(t, names, a.thr) for t in (a.a, a.b)}
    cols = list(S[a.a][0])
    X = {t: np.array([[s[k] for k in cols] for s in S[t]]) for t in S}       # (n_img, n_keys)
    full = {t: {k: float(v) for k, v in pooled(X[t].sum(0), cols).items()} for t in S}
    per = {t: pooled(X[t], cols)['tol_f1'] for t in S}                       # per-image tolerant F1
    has = X[a.a][:, cols.index('g')] > 0
    d = per[a.b] - per[a.a]
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(names), (a.boot, len(names)))
    BA, BB = pooled(X[a.a][idx].sum(1), cols), pooled(X[a.b][idx].sum(1), cols)
    ci = {k: dict(diff=full[a.b][k] - full[a.a][k], lo=float(np.percentile(BB[k] - BA[k], 2.5)),
                  hi=float(np.percentile(BB[k] - BA[k], 97.5)), p_b_better=float(np.mean(BB[k] - BA[k] > 0))) for k in KEYS}
    res = dict(a=a.a, b=a.b, thr=a.thr, n=len(names), boot=a.boot, overall=full, diff_b_minus_a=ci,
               per_image_tol_f1=dict(b_better=int((d > 0.05).sum()), a_better=int((d < -0.05).sum()), similar=int((abs(d) <= 0.05).sum()),
                                     a_zero=int(((per[a.a] == 0) & has).sum()), b_zero=int(((per[a.b] == 0) & has).sum()),
                                     a_mean=float(per[a.a][has].mean()), b_mean=float(per[a.b][has].mean())))
    json.dump(res, open(os.path.join(c.ROOT, 'runs', 'preds', f'compare_{a.a}_vs_{a.b}.json'), 'w'), indent=1)
    print(f'{a.b} - {a.a}  (thr {a.thr}, {len(names)} images, paired bootstrap {a.boot})')
    for k in KEYS:
        r = ci[k]
        print(f'  {k:22s} A {full[a.a][k]:.4f}  B {full[a.b][k]:.4f}  diff {r["diff"]:+.4f}  95% CI [{r["lo"]:+.4f}, {r["hi"]:+.4f}]  P(B>A) {r["p_b_better"]:.3f}')
    print('  per-image tol F1:', res['per_image_tol_f1'])
