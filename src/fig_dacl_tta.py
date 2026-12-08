"""Figures: DINOv3 + M2F (70/10/20 split) with d4 TTA (8 flips/rotations) on its dacl10k test images, thr 0.5, tol 5 px.
Only images where crack is labelled or predicted are drawn; crack-free images with no prediction are skipped.
  runs/figs/<out>/crack/<F1>_<name>.jpg        labelled-crack test images (sorted worst -> best by file name)
  runs/figs/<out>/false_alarm/<n>_<name>.jpg   crack-free test images with predicted crack (n = false regions >= 30 px)
  runs/figs/<out>/per_image.csv
  <run dir>/preds_test_d4/<name>.png           probability maps (uint8, prob x 255) for reuse
Panels: photo | label (sky blue) | prediction (blue = hit within 5 px of a label, vermillion = false alarm, yellow = missed
label, dark grey = ignore area: dacl10k ACrack / alligator crack, mask value 255, not scored); colour-blind safe colours
(see fig_zs_vs_ft.py); masks thickened 2 px for display only.
If <run dir>/preds_test_d4/<name>.png exists it is reused (uint8 / 255 >= 0.5 is exactly prob >= 0.5), else the model is run.
usage: python src/fig_dacl_tta.py <run dir with best.pt + eval_tta.json> <out dir name>
"""
import csv, json, os, sys
import numpy as np, cv2, torch
from PIL import Image, ImageDraw, ImageFont
import crackseg as c
import dino_m2f as d
from eval_tta import predict_views
from fig_zs_vs_ft import paint, panel, K, THR, HIT, FALSE, MISS, LABEL, FONT

TITLE = 'DINOv3 + M2F + TTA(8 方向)'
IGN = (40, 40, 40)               # dark grey: stays distinct from the other colours under colour-blind simulation


def legend(width):
    out = Image.new('RGB', (width, 44), (252, 252, 251)); dr = ImageDraw.Draw(out); f = ImageFont.truetype(FONT, 20); x = 12
    for col, txt in [(LABEL, '人工標註(裂縫)'), (HIT, '命中(距標註 5 px 內)'), (FALSE, '誤報'), (MISS, '漏抓的標註'),
                     (IGN, '忽略區:龜裂 ACrack,不計分')]:
        dr.rectangle([x, 12, x + 20, 32], fill=col); dr.text((x + 28, 9), txt, font=f, fill=(11, 11, 11))
        x += 28 + int(dr.textlength(txt, font=f)) + 36
    dr.text((x + 8, 9), '(遮罩為了顯示加粗 2 px;門檻 0.5)', font=f, fill=(137, 135, 129))
    return np.asarray(out)

if __name__ == '__main__':
    run, name = sys.argv[1:3]
    c.be_polite(24)
    r = json.load(open(os.path.join(run, 'eval_tta.json')))
    st0 = dict(zip(r['test_names'], r['test']['d4']['at_0_5']['per_image']))
    crack = [n for n, s in st0.items() if s['g'] > 0]; fa = [n for n, s in st0.items() if s['g'] == 0 and s['p_false'] > 0]
    out = os.path.join(c.ROOT, 'runs', 'figs', name); pdir = os.path.join(run, 'preds_test_d4')
    for sub in ('crack', 'false_alarm'):
        os.makedirs(os.path.join(out, sub), exist_ok=True)
    os.makedirs(pdir, exist_ok=True)
    model = None
    rows = []
    for i, n in enumerate(crack + fa):
        im, m = c.load_dacl(n); pp = os.path.join(pdir, n + '.png')
        if os.path.exists(pp):
            prob = c.imread(pp, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255
        else:
            model = model or d.load(os.path.join(run, 'best.pt')).eval()
            prob = predict_views(model, im, tuple(range(8)), d.WIN, d.STRIDE).mean(0).cpu().numpy()
            cv2.imencode('.png', np.round(prob * 255).astype(np.uint8))[1].tofile(pp)
        rgb = np.ascontiguousarray(im[:, :, ::-1]); g = m == 1; ig = m == 255; pa = prob >= THR; p = pa & ~ig   # p = scored prediction
        gd = cv2.dilate(g.astype(np.uint8), K) > 0; pd = cv2.dilate(p.astype(np.uint8), K) > 0
        s = c.image_stats(prob, m, THR); sm = c.summarize([s])
        sub = f"P {sm['tol_prec']:.2f}  R {sm['tol_rec']:.2f}  F1 {sm['tol_f1']:.2f}" if s['g'] else f"誤報 {s['p_false']} 處"
        lab = ('無裂縫' if not s['g'] else f'{int(g.sum())} px') + ('(含龜裂忽略區)' if ig.any() else '')
        pans = [panel(rgb, f'{n}  原圖'), panel(paint(rgb, [(ig, IGN), (g, LABEL)]), '人工標註(裂縫)', lab),
                panel(paint(rgb, [(pa & ig, IGN), (g & ~pd, MISS), (p & ~gd, FALSE), (p & gd, HIT)]), TITLE, sub)]
        gap = np.full((pans[0].shape[0], 10, 3), 255, np.uint8)
        row = np.hstack([pans[0], gap, pans[1], gap, pans[2]]); fig = np.vstack([row, legend(row.shape[1])])
        fn = os.path.join(out, 'crack', f"{sm['tol_f1']:.2f}_{n}.jpg") if s['g'] else os.path.join(out, 'false_alarm', f"{s['p_false']:02d}_{n}.jpg")
        cv2.imencode('.jpg', fig[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(fn)
        rows.append(dict(name=n, kind='crack' if s['g'] else 'false_alarm', label_px=s['g'], pred_px=s['p'], ignore_px=int(ig.sum()),
                         pred_in_ignore_px=int((pa & ig).sum()), tol_prec=round(sm['tol_prec'], 4),
                         tol_rec=round(sm['tol_rec'], 4), tol_f1=round(sm['tol_f1'], 4), false_regions=s['p_false'],
                         same_as_eval=all(s[k] == st0[n][k] for k in ('p_false', 'g_reg'))))
        if (i + 1) % 100 == 0:
            print(f'  {i + 1}/{len(crack) + len(fa)}', flush=True)
    rows.sort(key=lambda x: (x['kind'], x['tol_f1']))
    with open(os.path.join(out, 'per_image.csv'), 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    f1 = np.array([x['tol_f1'] for x in rows if x['kind'] == 'crack'])
    print(f"{len(crack)} crack + {len(fa)} false-alarm figures -> {out}")
    print(f'  crack images: F1 = 0: {(f1 == 0).sum()}   0 < F1 < 0.3: {((f1 > 0) & (f1 < 0.3)).sum()}   0.3-0.6: {((f1 >= 0.3) & (f1 < 0.6)).sum()}   >= 0.6: {(f1 >= 0.6).sum()}')
    print(f"  region counts match eval_tta.json: {sum(x['same_as_eval'] for x in rows)}/{len(rows)}")
