"""Per-image figures for ONE model on all 172 own images: photo | label | prediction vs label (thr 0.5, tol 5 px).
Reads saved probability maps runs/preds/<tag>/ (save_preds.py); no model is run.
Files are named <tol F1>_<image>.jpg so sorting by name in a file browser goes from worst to best.
Colours as in fig_zs_vs_ft.py: green = hit (within 5 px of a label), red = false alarm, yellow = missed label; masks thickened 2 px for display.
usage: python src/fig_single.py <pred_tag> "<panel title>" <out_dir_name>
  e.g. python src/fig_single.py sam3_zs_concrete "SAM 3 zero-shot(\"concrete crack\")" sam3_zs_concrete
"""
import csv, json, os, sys
import numpy as np, cv2
import crackseg as c
from fig_zs_vs_ft import rd, paint, panel, legend, K, THR, HIT, FALSE, MISS, LABEL


def figure(tag, title, n):
    im, m = c.load_own(n)
    rgb = np.ascontiguousarray(im[:, :, ::-1]); g = m == 1
    gd = cv2.dilate(g.astype(np.uint8), K) > 0
    p = rd(tag, n) >= THR; pd = cv2.dilate(p.astype(np.uint8), K) > 0
    st = c.summarize([c.image_stats(p.astype(np.float32), m, THR)])
    pans = [panel(rgb, f'{n}  原圖'), panel(paint(rgb, [(g, LABEL)]), '人工標註(裂縫)', f'{int(g.sum())} px'),
            panel(paint(rgb, [(g & ~pd, MISS), (p & ~gd, FALSE), (p & gd, HIT)]), title,
                  f"P {st['tol_prec']:.2f}  R {st['tol_rec']:.2f}  F1 {st['tol_f1']:.2f}")]
    gap = np.full((pans[0].shape[0], 10, 3), 255, np.uint8)
    row = np.hstack([pans[0], gap, pans[1], gap, pans[2]])
    return np.vstack([row, legend(row.shape[1])]), st, int(g.sum())


if __name__ == '__main__':
    c.be_polite(1)
    tag, title, name = sys.argv[1:4]
    out = os.path.join(c.ROOT, 'runs', 'figs', name); os.makedirs(out, exist_ok=True)
    sp = json.load(open(os.path.join(c.OWN, 'splits.json')))['splits']
    rows = []
    for n in sp['ft_train'] + sp['ft_val'] + sp['test']:
        fig, st, gpx = figure(tag, title, n)
        cv2.imencode('.jpg', fig[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(os.path.join(out, f"{st['tol_f1']:.2f}_{n}.jpg"))
        rows.append(dict(name=n, label_px=gpx, tol_prec=round(st['tol_prec'], 4), tol_rec=round(st['tol_rec'], 4),
                         tol_f1=round(st['tol_f1'], 4), false_regions=int(st['false_regions_per_img'])))
    rows.sort(key=lambda r: r['tol_f1'])
    with open(os.path.join(out, 'per_image.csv'), 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    f1 = np.array([r['tol_f1'] for r in rows])
    print(len(rows), 'figures ->', out)
    print(f'  F1 = 0: {(f1 == 0).sum()}   0 < F1 < 0.3: {((f1 > 0) & (f1 < 0.3)).sum()}   0.3-0.6: {((f1 >= 0.3) & (f1 < 0.6)).sum()}   >= 0.6: {(f1 >= 0.6).sum()}')
