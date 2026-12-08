"""Background removal as post-processing: drop each predicted crack segment (connected component at thr 0.5) that lies
mostly outside the SAM 3 foreground mask (fg prob >= 0.5, grown by DIL px). Compared with the plain crack prediction.
usage: python src/fg_eval.py <crack_tag> <fg_tag> [<fg_tag> ...] [--viz <fg_tag>]     (maps from runs/preds/)
       -> runs/fg/eval_<crack_tag>.json, runs/fg/viz_<crack_tag>_<fg_tag>/ (with --viz)
Safety = share of crack-label pixels inside the grown foreground (labels outside would be lost by the filter).
"""
import argparse, json, os
import numpy as np, cv2
import crackseg as c
from viz_triptych import H, panel

DIL, FG_THR, KEEP, THR, BG_HEAVY = 15, 0.5, 0.5, 0.5, 0.6
OUT = os.path.join(c.ROOT, 'runs', 'fg')
rd = lambda t, n: c.imread(os.path.join(c.ROOT, 'runs', 'preds', t, n + '.png'), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255


def region_filter(p, fd):
    k, lab, st, _ = cv2.connectedComponentsWithStats(p.astype(np.uint8), connectivity=8)
    inside = np.bincount(lab[p & fd], minlength=k)
    keep = inside / np.maximum(st[:, cv2.CC_STAT_AREA], 1) >= KEEP
    keep[0] = False
    return keep[lab]


def viz(im, m, f, fd, p, kept, name, tag, path):
    a = im.copy(); a[~f] = (a[~f] * 0.35).astype(np.uint8)
    cs, _ = cv2.findContours(f.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(a, cs, -1, (255, 255, 0), 3)
    a[m > 0] = (0.4 * a[m > 0] + 0.6 * np.array([0, 255, 0])).astype(np.uint8)
    b = im.copy()
    b[kept] = (0.4 * b[kept] + 0.6 * np.array([0, 0, 255])).astype(np.uint8)
    rem = p & ~kept
    b[rem] = (0.3 * b[rem] + 0.7 * np.array([255, 0, 255])).astype(np.uint8)
    gap = np.full((H, 8, 3), 255, np.uint8)
    row = np.hstack([panel(a, f'{name}  foreground ({tag}) + crack label'), gap,
                     panel(b, f'kept (red) / removed (magenta): {int(rem.sum())} px')])
    cv2.imencode('.jpg', row, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(path)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('crack'); ap.add_argument('fg', nargs='+'); ap.add_argument('--viz')
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.viz:
        vdir = os.path.join(OUT, f'viz_{a.crack}_{a.viz}'); os.makedirs(vdir, exist_ok=True)
    sp = json.load(open(os.path.join(c.OWN, 'splits.json')))['splits']
    names = sp['ft_train'] + sp['ft_val'] + sp['test']
    K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * DIL + 1, 2 * DIL + 1))
    base = []; R = {t: dict(region=[], pixel=[], fg_frac=[], g_in=0, g=0, lost_regions=0, regions=0, removed=0, pred=0) for t in a.fg}
    per_image = []
    for n in names:
        im, m = c.load_own(n)
        g = m == 1
        prob = rd(a.crack, n); p = prob >= THR
        base.append(c.image_stats(prob, m, THR))
        ng, lg = cv2.connectedComponents(g.astype(np.uint8), connectivity=8)
        row = dict(name=n)
        for t in a.fg:
            f = rd(t, n) >= FG_THR
            fd = cv2.dilate(f.astype(np.uint8), K) > 0
            kept = region_filter(p, fd)
            T = R[t]
            T['region'].append(c.image_stats(kept.astype(np.float32), m, THR))
            T['pixel'].append(c.image_stats((p & fd).astype(np.float32), m, THR))
            T['fg_frac'].append(float(f.mean()))
            T['g_in'] += int((g & fd).sum()); T['g'] += int(g.sum())
            inside = np.bincount(lg[g & fd], minlength=ng); area = np.bincount(lg.ravel(), minlength=ng)
            T['lost_regions'] += int(sum(inside[i] < 0.5 * area[i] for i in range(1, ng))); T['regions'] += ng - 1
            T['removed'] += int((p & ~kept).sum()); T['pred'] += int(p.sum())
            row[t] = dict(fg_frac=round(float(f.mean()), 3), removed_px=int((p & ~kept).sum()), label_out_px=int((g & ~fd).sum()))
            if t == a.viz:
                viz(im, m, f, fd, p, kept, n, t, os.path.join(vdir, n + '.jpg'))
        per_image.append(row)
    S = lambda st: {k: round(v, 4) for k, v in c.summarize(st).items()}
    res = dict(crack=a.crack, dil=DIL, fg_thr=FG_THR, keep=KEEP, thr=THR, n=len(names), baseline=S(base), fg={}, per_image=per_image)
    for t in a.fg:
        T = R[t]
        heavy = [i for i, v in enumerate(T['fg_frac']) if v < BG_HEAVY]
        res['fg'][t] = dict(label_px_kept=round(T['g_in'] / T['g'], 4), label_regions_lost=T['lost_regions'], label_regions=T['regions'],
                            pred_px_removed=round(T['removed'] / T['pred'], 4), mean_fg_frac=round(float(np.mean(T['fg_frac'])), 3),
                            region=S(T['region']), pixel=S(T['pixel']), n_bg_heavy=len(heavy),
                            bg_heavy_baseline=S([base[i] for i in heavy]) if heavy else None,
                            bg_heavy_region=S([T['region'][i] for i in heavy]) if heavy else None)
    json.dump(res, open(os.path.join(OUT, f'eval_{a.crack}.json'), 'w'), indent=1)
    f = lambda d: f"tolP {d['tol_prec']:.3f} tolR {d['tol_rec']:.3f} tolF1 {d['tol_f1']:.3f} regRec {d['region_recall']:.3f} false/img {d['false_regions_per_img']:.2f}"
    print(f'{a.crack} baseline        :', f(res['baseline']))
    for t, r in res['fg'].items():
        print(f"\n[{t}] fg area {r['mean_fg_frac']:.0%} | label px kept {r['label_px_kept']:.2%} | label regions lost {r['label_regions_lost']}/{r['label_regions']} | pred px removed {r['pred_px_removed']:.1%}")
        print('   region filter :', f(r['region']))
        print('   pixel filter  :', f(r['pixel']))
        if r['n_bg_heavy']:
            print(f"   bg-heavy ({r['n_bg_heavy']} imgs, fg<{BG_HEAVY:.0%}) baseline:", f(r['bg_heavy_baseline']))
            print(f"   bg-heavy ({r['n_bg_heavy']} imgs) region filter :", f(r['bg_heavy_region']))
