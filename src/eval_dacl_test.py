"""Evaluate a model trained on an own dacl10k split (make_dacl_split.py; --data dacl811 = 80/10/10, dacl712 = 70/10/20)
on that split's held-out test images (the split file is taken from the checkpoint's 'data').
The test split is used only here: not for training, epoch selection or threshold choice.
Reported at the fixed threshold 0.5 and at the threshold picked on the val split (stored in best.pt), on
  all test images (crack + crack-free, ~25% / 75%), the crack-image subset, and false regions on the crack-free subset.
95% CI: bootstrap over test images (10000 resamples).
usage: python src/eval_dacl_test.py dino|sam3ft <ckpt>   -> <ckpt dir>/eval_dacl_test.json
"""
import json, os, sys, time
import numpy as np, torch
import crackseg as c
from compare_paired import pooled

KEYS = ['tol_f1', 'tol_prec', 'tol_rec', 'f1', 'iou', 'region_recall', 'false_regions_per_img']


def ci(stats, boot=10000):
    cols = list(stats[0]); X = np.array([[s[k] for k in cols] for s in stats])
    idx = np.random.default_rng(0).integers(0, len(X), (boot, len(X)))
    B = pooled(X[idx].sum(1), cols)
    return {k: [round(float(np.percentile(B[k], 2.5)), 4), round(float(np.percentile(B[k], 97.5)), 4)] for k in ('tol_f1', 'tol_prec', 'tol_rec')}


if __name__ == '__main__':
    c.be_polite(16)
    kind, arg = sys.argv[1:3]
    if kind == 'dino':
        import dino_m2f as d
    elif kind == 'sam3ft':
        import sam3_ft as d
    else:
        raise ValueError(kind)
    ck = torch.load(arg, map_location='cpu'); vthr = float(ck.get('thr', 0.5)); ck.setdefault('head', kind)
    assert ck.get('data') in c.DACL_SPLITS, f"checkpoint was trained with data={ck.get('data')}, not an own dacl10k split"
    model = d.load(arg).eval(); del ck['model']
    names = json.load(open(os.path.join(c.DACL, c.DACL_SPLITS[ck['data']])))['test']
    per = {t: [] for t in c.THRS}; t0 = time.time()
    with torch.no_grad():
        for n in names:
            im, m = c.load_dacl(n)
            p = c.predict(model, im, d.WIN, d.STRIDE)
            for t in c.THRS:
                per[t].append(c.image_stats(p, m, t))
    r4 = lambda s: {k: round(v, 4) for k, v in c.summarize(s).items() if k in KEYS}
    res = dict(ckpt=arg, head=ck['head'], epoch=ck.get('epoch'), val_thr=vthr, n=len(names), sec=round(time.time() - t0))
    for tag, t in (('at_0_5', 0.5), ('at_val_thr', vthr)):
        s = per[t]; crack = [x for x in s if x['g'] > 0]; free = [x for x in s if x['g'] == 0]
        res[tag] = dict(thr=t, all=r4(s), all_ci95=ci(s), crack_images=r4(crack), n_crack=len(crack), n_free=len(free),
                        free_false_regions_per_img=round(sum(x['p_false'] for x in free) / max(len(free), 1), 4),
                        free_images_with_false_alarm=round(sum(x['p_false'] > 0 for x in free) / max(len(free), 1), 4),
                        per_image=s)
    res['sweep_tol_f1'] = {str(t): round(c.summarize(per[t])['tol_f1'], 4) for t in c.THRS}
    json.dump(res, open(os.path.join(os.path.dirname(arg), 'eval_dacl_test.json'), 'w'), indent=1)
    print(f"{arg}  head {ck['head']}  epoch {ck.get('epoch')}  {len(names)} test images  {res['sec']}s")
    for tag in ('at_0_5', 'at_val_thr'):
        x = res[tag]; a = x['all']; k = x['crack_images']
        print(f"  thr {x['thr']}: all tolF1 {a['tol_f1']:.4f} {x['all_ci95']['tol_f1']} tolP {a['tol_prec']:.4f} tolR {a['tol_rec']:.4f} "
              f"IoU {a['iou']:.4f} regRec {a['region_recall']:.4f} | crack imgs ({x['n_crack']}) tolF1 {k['tol_f1']:.4f} "
              f"| crack-free ({x['n_free']}) false/img {x['free_false_regions_per_img']:.2f}, with any false alarm {x['free_images_with_false_alarm']:.1%}")
    print('  sweep tolF1:', res['sweep_tol_f1'])
