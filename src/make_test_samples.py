"""5 dacl10k test images (70/10/20 split, labelled crack) with label and prediction of the uf6 model (deploy/crack_infer.py).
Picks crack images with >= 3000 labelled px at the 90/80/70/60/50th percentile of per-image tolerant F1 (thr 0.6),
so the set is typical-to-good, not only the best. For each image NN_<name>_ writes
    原圖.jpg       input image (copied byte for byte from the dacl10k cache, long side <= 1024)
    標註.jpg       label overlay (crack blue, ACrack ignore area orange if present)
    預測.jpg       prediction overlay, same style
    標註遮罩.png   label mask   0 = background, 255 = crack, 128 = ACrack (ignored in training / evaluation)
    遮罩.png       prediction mask 0 / 255
plus 說明.csv. Needs deploy/crack_uf6.pt (src/export_deploy.py).
usage: python src/make_test_samples.py   -> runs/figs/uf6_test_samples/"""
import csv, json, os, shutil, sys
import numpy as np, cv2
import crackseg as c
from compare_paired import pooled
sys.path.insert(0, os.path.join(c.ROOT, 'deploy'))
import crack_infer as ci

OUT = os.path.join(c.ROOT, 'runs', 'figs', 'uf6_test_samples')
ORANGE = np.array((230, 159, 0), np.float32)   # Okabe-Ito orange, colour-blind safe next to the blue
r = json.load(open(os.path.join(c.ROOT, 'runs', 'dino_m2f_dacl712_uf6', 'eval_dacl_test.json')))
names = json.load(open(os.path.join(c.DACL, c.DACL_SPLITS['dacl712'])))['test']
per = r['at_val_thr']['per_image']; cols = list(per[0])
stat = lambda s: {k: float(v[0]) for k, v in pooled(np.array([s[k] for k in cols])[None], cols).items()}
cand = sorted(((n, s, stat(s)) for n, s in zip(names, per) if s['g'] >= 3000), key=lambda x: x[2]['tol_f1'])
pick = [cand[min(len(cand) - 1, int(q * len(cand)))] for q in (0.9, 0.8, 0.7, 0.6, 0.5)]


def save(path, im):
    cv2.imencode(os.path.splitext(path)[1], im, [cv2.IMWRITE_JPEG_QUALITY, 92] if path.endswith('.jpg') else [])[1].tofile(path)


os.makedirs(OUT, exist_ok=True)
seg = ci.CrackSegmenter()
rows = []
for i, (n, s, m) in enumerate(pick, 1):
    pre = os.path.join(OUT, f'{i:02d}_{n}_')
    src = os.path.join(c.DACL, 'images', n + '.jpg')
    shutil.copyfile(src, pre + '原圖.jpg')
    rgb = ci.read_rgb(open(src, 'rb').read())
    p = seg.predict(rgb)
    save(pre + '預測.jpg', seg.overlay(rgb, p['mask'])[:, :, ::-1])
    save(pre + '遮罩.png', p['mask'].astype(np.uint8) * 255)
    lab = c.imread(os.path.join(c.DACL, 'masks', n + '.png'), cv2.IMREAD_UNCHANGED)
    crack, ign = lab == 1, lab == 255
    vis = seg.overlay(rgb, crack)
    if ign.any():
        vis = np.where(ign[..., None], (0.25 * rgb + 0.75 * ORANGE).astype(np.uint8), vis)
    save(pre + '標註.jpg', vis[:, :, ::-1])
    lm = np.zeros(lab.shape, np.uint8); lm[crack] = 255; lm[ign] = 128
    save(pre + '標註遮罩.png', lm)
    rows.append(dict(編號=i, 影像=n, 寬=rgb.shape[1], 高=rgb.shape[0], 標註裂縫px=s['g'], 預測裂縫px=p['crack_pixels'],
                     容許Precision=round(m['tol_prec'], 3), 容許Recall=round(m['tol_rec'], 3), 容許F1=round(m['tol_f1'], 3),
                     F1百分位=f'{(cand.index((n, s, m)) + 1) / len(cand):.0%}', 推論秒數=p['seconds']))
    print(rows[-1], flush=True)
with open(os.path.join(OUT, '說明.csv'), 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f'{len(cand)} candidate crack images; ->', OUT)
