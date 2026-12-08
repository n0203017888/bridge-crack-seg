"""Frozen DINOv3 + M2F (uf0) vs last 6 ViT blocks unfrozen (uf6), 70/10/20 split, 1582 test images, h-flip TTA,
both scored by eval_dacl_test.py. Paired bootstrap over images (10000).
usage: python src/compare_uf0_uf6.py"""
import json, os
import numpy as np
import crackseg as c
from compare_paired import pooled

R = os.path.join(c.ROOT, 'runs')
A = json.load(open(os.path.join(R, 'dino_m2f_dacl712', 'eval_dacl_test.json')))
B = json.load(open(os.path.join(R, 'dino_m2f_dacl712_uf6', 'eval_dacl_test.json')))
cols = list(A['at_0_5']['per_image'][0])
mat = lambda s: np.array([[x[k] for k in cols] for x in s])
KEYS = ('tol_f1', 'tol_prec', 'tol_rec', 'region_recall', 'iou', 'false_regions_per_img')
print(f"uf0 epoch {A['epoch']} val thr {A['val_thr']} | uf6 epoch {B['epoch']} val thr {B['val_thr']}")
for tag in ('at_0_5', 'at_val_thr'):
    XA, XB = mat(A[tag]['per_image']), mat(B[tag]['per_image'])
    assert (XA[:, cols.index('g')] == XB[:, cols.index('g')]).all()        # same images, same order
    crack = XA[:, cols.index('g')] > 0
    for sub, m in (('all', np.ones(len(XA), bool)), ('crack imgs', crack), ('crack-free', ~crack)):
        a, b = XA[m], XB[m]; ii = np.random.default_rng(0).integers(0, len(a), (10000, len(a)))
        fa, fb = pooled(a.sum(0), cols), pooled(b.sum(0), cols)
        ba, bb = pooled(a[ii].sum(1), cols), pooled(b[ii].sum(1), cols)
        print(f"{tag} (thr uf0 {A[tag]['thr']} / uf6 {B[tag]['thr']})  {sub} n={m.sum()}")
        for k in (KEYS if sub != 'crack-free' else ('false_regions_per_img',)):
            lo, hi = np.percentile(bb[k] - ba[k], [2.5, 97.5])
            print(f"  {k:22s} {float(fa[k]):.4f} -> {float(fb[k]):.4f}  diff {float(fb[k] - fa[k]):+.4f} [{lo:+.4f}, {hi:+.4f}]"
                  + ('  *' if lo > 0 or hi < 0 else ''))
    fa_img = lambda X: (X[~crack, cols.index('p_false')] > 0).mean()
    print(f"  crack-free images with any false alarm: {fa_img(XA):.1%} -> {fa_img(XB):.1%}")
    # per-image tolerant F1 on crack images: how many got better / worse
    fA, fB = pooled(XA[crack], cols)['tol_f1'], pooled(XB[crack], cols)['tol_f1']
    d = fB - fA
    print(f"  crack images: better by >0.05 {int((d > 0.05).sum())}, worse by >0.05 {int((d < -0.05).sum())}, within 0.05 {int((abs(d) <= 0.05).sum())}")
