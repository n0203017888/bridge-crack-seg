"""Test-time augmentation (TTA) for a model trained on an own dacl10k split (make_dacl_split.py, --data dacl811/dacl712).
Each image is predicted once per view; the variants average subsets of these views:
  none   identity only
  h      identity + horizontal flip   (= crackseg.predict: the protocol of training-time validation and eval_dacl_test.py)
  d4     all 8 flips / 90-degree rotations
  ms     h at scales 0.75, 1, 1.25    (mean within a scale, then mean over scales)
  d4ms   d4 at scale 1 + h at 0.75 and 1.25
Variant and threshold are chosen on the val split only. The test split is reported for every variant at 0.5 and at its own
val threshold, with paired-bootstrap 95% CIs of the difference to 'h' (the current protocol).
cost = forward passes relative to 'none', area-weighted for the scales (inference time grows about in proportion).
usage: python src/eval_tta.py dino|sam3ft <ckpt> [--limit N]   -> <ckpt dir>/eval_tta.json   (--limit: quick check only)
"""
import argparse, json, os, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, cv2, torch
import torch.nn.functional as F
import crackseg as c
from compare_paired import pooled
from eval_dacl_test import ci

VIEWS = {1.0: tuple(range(8)), 0.75: (0, 4), 1.25: (0, 4)}       # dihedral view k: h-flip if k >= 4, then rot90 by k % 4
VARIANTS = {'none': {1.0: (0,)}, 'h': {1.0: (0, 4)}, 'd4': {1.0: tuple(range(8))},
            'ms': {0.75: (0, 4), 1.0: (0, 4), 1.25: (0, 4)}, 'd4ms': {0.75: (0, 4), 1.0: tuple(range(8)), 1.25: (0, 4)}}
COST = {v: round(sum(s * s * len(ks) for s, ks in d.items()), 2) for v, d in VARIANTS.items()}
KEYS = ['tol_f1', 'tol_prec', 'tol_rec', 'f1', 'iou', 'region_recall', 'false_regions_per_img']


def fwd(x, k):
    x = x.flip(-1) if k >= 4 else x
    return torch.rot90(x, k % 4, (-2, -1))


def inv(y, k):
    y = torch.rot90(y, -(k % 4), (-2, -1))
    return y.flip(-1) if k >= 4 else y


@torch.no_grad()
def predict_views(model, im, ks, win, stride):
    """Sliding-window probability maps, one per view in ks -> (len(ks), h, w) on the GPU.
    Windows, padding and blending weights as crackseg.predict; the views of one window run as one batch."""
    h, w = im.shape[:2]
    x = torch.from_numpy(((im[:, :, ::-1].astype(np.float32) - c.MEAN) / c.STD).transpose(2, 0, 1).copy()).cuda()[None]
    ph, pw = max(win - h, 0), max(win - w, 0)
    if ph or pw:                                   # reflect as crackseg.predict; replicate only where reflect is impossible
        x = F.pad(x, (0, pw, 0, ph), mode='reflect' if ph < h and pw < w else 'replicate')
    H, W = x.shape[-2:]
    ys = sorted(set(list(range(0, H - win, stride)) + [H - win])); xs = sorted(set(list(range(0, W - win, stride)) + [W - win]))
    ramp = torch.minimum(torch.arange(1, win + 1), torch.arange(win, 0, -1)).float().clamp(max=96).cuda()
    wgt = ramp[:, None] * ramp[None]
    acc = torch.zeros(len(ks), H, W, device='cuda'); cnt = torch.zeros(H, W, device='cuda')
    for y in ys:
        for xx in xs:
            t = x[:, :, y:y + win, xx:xx + win]
            with torch.autocast('cuda', dtype=torch.bfloat16):
                o = torch.sigmoid(model(torch.cat([fwd(t, k) for k in ks])).float())
            acc[:, y:y + win, xx:xx + win] += torch.stack([inv(o[i], k) for i, k in enumerate(ks)]) * wgt
            cnt[y:y + win, xx:xx + win] += wgt
    return (acc / cnt)[:, :h, :w]


def variant_maps(model, im, win, stride):
    h, w = im.shape[:2]; P = {}
    for s, ks in VIEWS.items():
        ims = im if s == 1 else cv2.resize(im, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        p = predict_views(model, ims, ks, win, stride)
        if s != 1:
            p = F.interpolate(p[None], size=(h, w), mode='bilinear', align_corners=False)[0]
        P[s] = dict(zip(ks, p))
    return {v: (sum(sum(P[s][k] for k in ks) / len(ks) for s, ks in d.items()) / len(d)).cpu().numpy() for v, d in VARIANTS.items()}


def run(model, names, win, stride, thrs_of):
    """-> per[v][thr] = list of image_stats (in name order), GPU seconds. Stats run on CPU threads while the GPU moves on."""
    per = {v: {t: [] for t in thrs_of[v]} for v in VARIANTS}; gpu = 0; pending = []
    stat = lambda maps, m: {v: {t: c.image_stats(maps[v], m, t) for t in thrs_of[v]} for v in VARIANTS}
    with ThreadPoolExecutor(4) as ex:
        for i, n in enumerate(names):
            im, m = c.load_dacl(n)
            t0 = time.time(); maps = variant_maps(model, im, win, stride); gpu += time.time() - t0
            pending.append(ex.submit(stat, maps, m))
            if len(pending) >= 8 or i == len(names) - 1:
                for f in pending:
                    r = f.result()
                    for v in VARIANTS:
                        for t in thrs_of[v]:
                            per[v][t].append(r[v][t])
                pending = []
            if (i + 1) % 100 == 0:
                print(f'  {i + 1}/{len(names)}  {gpu / (i + 1):.2f} s/img on GPU', flush=True)
    return per, gpu


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('kind', choices=['dino', 'sam3ft']); ap.add_argument('ckpt')
    ap.add_argument('--limit', type=int, default=0); ap.add_argument('--boot', type=int, default=10000)
    ap.add_argument('--vram_gb', type=float, default=24)
    a = ap.parse_args()
    c.be_polite(a.vram_gb)
    if a.kind == 'dino':
        import dino_m2f as d
    else:
        import sam3_ft as d
    ck = torch.load(a.ckpt, map_location='cpu'); data = ck.get('data')
    assert data in c.DACL_SPLITS, f'checkpoint was trained with data={data}, not an own dacl10k split'
    sp = json.load(open(os.path.join(c.DACL, c.DACL_SPLITS[data])))
    sub = lambda ns: ns[::max(1, len(ns) // a.limit)][:a.limit] if a.limit else ns      # --limit: evenly spaced subset
    val, test = sub(sp['val']), sub(sp['test'])
    model = d.load(a.ckpt).eval(); t_all = time.time()
    res = dict(ckpt=a.ckpt, kind=a.kind, data=data, epoch=ck.get('epoch'), train_val_thr=ck.get('thr'), n_val=len(val),
               n_test=len(test), limit=a.limit, views=VARIANTS, cost=COST)
    del ck

    print(f'val: {len(val)} images, {len(VARIANTS)} variants x {len(c.THRS)} thresholds', flush=True)
    pv, gv = run(model, val, d.WIN, d.STRIDE, {v: c.THRS for v in VARIANTS})
    sv = {v: {t: c.summarize(s) for t, s in pv[v].items()} for v in VARIANTS}
    vthr = {v: max(sv[v], key=lambda t: sv[v][t]['tol_f1']) for v in VARIANTS}
    best = max(VARIANTS, key=lambda v: sv[v][vthr[v]]['tol_f1'])
    res['val'] = {v: dict(thr=vthr[v], tol_f1=round(sv[v][vthr[v]]['tol_f1'], 4), tol_f1_at_0_5=round(sv[v][0.5]['tol_f1'], 4),
                          sweep_tol_f1={str(t): round(x['tol_f1'], 4) for t, x in sv[v].items()}) for v in VARIANTS}
    res['val_best_variant'] = best; res['val_gpu_s_per_img'] = round(gv / len(val), 3)
    for v in VARIANTS:
        print(f"  val {v:5s} cost {COST[v]:5.2f}  thr {vthr[v]}  tolF1 {sv[v][vthr[v]]['tol_f1']:.4f}  (at 0.5: {sv[v][0.5]['tol_f1']:.4f})", flush=True)
    print(f'  chosen on val: {best}', flush=True)

    print(f'test: {len(test)} images', flush=True)
    pt, gt = run(model, test, d.WIN, d.STRIDE, {v: sorted({0.5, vthr[v]}) for v in VARIANTS})
    res['test_gpu_s_per_img'] = round(gt / len(test), 3)
    r4 = lambda s: {k: round(x, 4) for k, x in c.summarize(s).items() if k in KEYS}
    cols = list(pt['h'][0.5][0]); rng = np.random.default_rng(0)
    idx = rng.integers(0, len(test), (a.boot, len(test)))
    res['test'] = {}; res['diff_vs_h'] = {}
    for tag in ('at_0_5', 'at_val_thr'):
        thr = lambda v: 0.5 if tag == 'at_0_5' else vthr[v]
        X = {v: np.array([[s[k] for k in cols] for s in pt[v][thr(v)]]) for v in VARIANTS}
        B = {v: pooled(X[v][idx].sum(1), cols) for v in VARIANTS}; full = {v: pooled(X[v].sum(0), cols) for v in VARIANTS}
        for v in VARIANTS:
            s = pt[v][thr(v)]; crack = [x for x in s if x['g'] > 0]; free = [x for x in s if x['g'] == 0]
            res['test'].setdefault(v, {})[tag] = dict(
                thr=thr(v), all=r4(s), all_ci95=ci(s, a.boot), crack_images=r4(crack) if crack else None, n_crack=len(crack), n_free=len(free),
                free_false_regions_per_img=round(sum(x['p_false'] for x in free) / max(len(free), 1), 4),
                free_images_with_false_alarm=round(sum(x['p_false'] > 0 for x in free) / max(len(free), 1), 4), per_image=s)
            if v != 'h':
                dd = {}
                for k in ('tol_f1', 'tol_prec', 'tol_rec', 'false_regions_per_img'):
                    lo, hi = np.percentile(B[v][k] - B['h'][k], [2.5, 97.5])
                    dd[k] = dict(diff=round(float(full[v][k] - full['h'][k]), 4), lo=round(float(lo), 4), hi=round(float(hi), 4))
                res['diff_vs_h'].setdefault(v, {})[tag] = dd
    res['test_names'] = test; res['sec'] = round(time.time() - t_all)
    out = os.path.join(os.path.dirname(a.ckpt), 'eval_tta_limit.json' if a.limit else 'eval_tta.json')
    json.dump(res, open(out, 'w'), indent=1)
    for tag in ('at_0_5', 'at_val_thr'):
        print(f'test {tag}:')
        for v in VARIANTS:
            x = res['test'][v][tag]; al = x['all']; dv = res['diff_vs_h'].get(v, {}).get(tag)
            print(f"  {v:5s} cost {COST[v]:5.2f} thr {x['thr']}  tolF1 {al['tol_f1']:.4f} {x['all_ci95']['tol_f1']}  P {al['tol_prec']:.4f}  R {al['tol_rec']:.4f}"
                  f"  false/img {al['false_regions_per_img']:.2f}" + (f"  vs h {dv['tol_f1']['diff']:+.4f} [{dv['tol_f1']['lo']:+.4f}, {dv['tol_f1']['hi']:+.4f}]" if dv else ''))
    print(f"-> {out}  ({res['sec']} s; GPU {res['val_gpu_s_per_img']} / {res['test_gpu_s_per_img']} s per val / test image for all views)")
