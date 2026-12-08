"""Figures: SAM 3 zero-shot ("concrete crack") vs SAM 3 + dacl10k fine-tune on all 172 own images (thr 0.5, tol 5 px).
Reads the saved probability maps in runs/preds/<tag>/ (save_preds.py); no model is run.
  runs/figs/sam3_zs_vs_ft/all/<name>.jpg   2x2 panel per image: photo | label / zero-shot | fine-tuned
  runs/figs/sam3_zs_vs_ft/selected/        a few representative images (see pick())
  runs/figs/sam3_zs_vs_ft/per_image.csv    per-image tolerant P/R/F1 of both models
  runs/figs/sam3_zs_vs_ft/metrics.png      overall metrics bar chart
Colours in prediction panels: green = hit (within 5 px of a label), red = false alarm, yellow = missed label.
Masks are thickened by 2 px for display only (thin cracks vanish when a 2048 px photo is shown at ~1000 px).
usage: python src/fig_zs_vs_ft.py
"""
import csv, json, os, shutil
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
import crackseg as c

A, B = 'sam3_zs_concrete', 'sam3_dacl'
NAME = {A: 'SAM 3 zero-shot(文字提示 "concrete crack")', B: 'SAM 3 + dacl10k fine-tune'}
SUMMARY = {A: os.path.join(c.ROOT, 'runs', 'sam3_zeroshot', 'eval_all172_concrete-crack_tol5.json'),
           B: os.path.join(c.ROOT, 'runs', 'sam3_dacl', 'eval_all172.json')}
OUT = os.path.join(c.ROOT, 'runs', 'figs', 'sam3_zs_vs_ft')
THR, PW, BAR = 0.5, 960, 48
FONT = 'C:/Windows/Fonts/msjh.ttc'; FONTB = 'C:/Windows/Fonts/msjhbd.ttc'
# RGB, colour-blind safe (Okabe-Ito): hit blue / missed yellow / false vermillion stay apart under protan, deutan and tritan
# simulation (old green / red / orange did not: hit vs false was nearly identical for deuteranopes)
HIT, FALSE, MISS, LABEL = (0, 114, 178), (213, 94, 0), (240, 228, 66), (86, 180, 233)
K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * c.TOL_PX + 1, 2 * c.TOL_PX + 1))
THICK = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


def rd(tag, n):
    return c.imread(os.path.join(c.ROOT, 'runs', 'preds', tag, n + '.png'), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255


def paint(rgb, layers):
    o = rgb.copy()
    for m, col in layers:
        m = cv2.dilate(m.astype(np.uint8), THICK) > 0
        o[m] = (0.25 * o[m] + 0.75 * np.array(col)).astype(np.uint8)
    return o


def panel(rgb, title, sub=''):
    s = PW / rgb.shape[1]
    im = Image.fromarray(cv2.resize(rgb, (PW, round(rgb.shape[0] * s)), interpolation=cv2.INTER_AREA))
    out = Image.new('RGB', (PW, im.height + BAR), (252, 252, 251)); out.paste(im, (0, BAR))
    d = ImageDraw.Draw(out)
    d.text((12, 9), title, font=ImageFont.truetype(FONTB, 22), fill=(11, 11, 11))
    if sub:
        f = ImageFont.truetype(FONT, 20); w = d.textlength(sub, font=f)
        d.text((PW - w - 12, 11), sub, font=f, fill=(82, 81, 78))
    return np.asarray(out)


def legend(width):
    out = Image.new('RGB', (width, 44), (252, 252, 251)); d = ImageDraw.Draw(out); f = ImageFont.truetype(FONT, 20); x = 12
    for col, txt in [(LABEL, '人工標註'), (HIT, '命中(距標註 5 px 內)'), (FALSE, '誤報'), (MISS, '漏抓的標註')]:
        d.rectangle([x, 12, x + 20, 32], fill=col); d.text((x + 28, 9), txt, font=f, fill=(11, 11, 11))
        x += 28 + int(d.textlength(txt, font=f)) + 36
    d.text((x + 8, 9), '(遮罩為了顯示加粗 2 px;門檻 0.5)', font=f, fill=(137, 135, 129))
    return np.asarray(out)


def figure(n):
    im, m = c.load_own(n)
    rgb = np.ascontiguousarray(im[:, :, ::-1]); g = m == 1
    gd = cv2.dilate(g.astype(np.uint8), K) > 0
    row, sc = {}, {}
    pans = []
    for t in (A, B):
        p = rd(t, n) >= THR
        pd = cv2.dilate(p.astype(np.uint8), K) > 0
        st = c.summarize([c.image_stats(p.astype(np.float32), m, THR)])
        sc[t] = st
        pans.append(panel(paint(rgb, [(g & ~pd, MISS), (p & ~gd, FALSE), (p & gd, HIT)]), NAME[t],
                          f"P {st['tol_prec']:.2f}  R {st['tol_rec']:.2f}  F1 {st['tol_f1']:.2f}"))
    top = [panel(rgb, f'{n}  原圖'), panel(paint(rgb, [(g, LABEL)]), '人工標註(裂縫)', f'{int(g.sum())} px')]
    gap = lambda h: np.full((h, 10, 3), 255, np.uint8)
    r1 = np.hstack([top[0], gap(top[0].shape[0]), top[1]]); r2 = np.hstack([pans[0], gap(pans[0].shape[0]), pans[1]])
    fig = np.vstack([r1, np.full((10, r1.shape[1], 3), 255, np.uint8), r2, legend(r1.shape[1])])
    return fig, sc, int(g.sum())


def pick(rows):
    """representative images, each with a reasonable amount of labelled crack."""
    ok = [r for r in rows if r['label_px'] >= 3000]
    d = lambda r: r['ft_f1'] - r['zs_f1']
    sel = {}
    for r in sorted(ok, key=d, reverse=True)[:3]:
        sel[r['name']] = 'fine-tune 明顯較好'
    for r in sorted(ok, key=lambda r: min(r['ft_f1'], r['zs_f1']), reverse=True)[:1]:
        sel.setdefault(r['name'], '兩者都不錯')
    for r in sorted(ok, key=lambda r: r['zs_false'], reverse=True)[:1]:
        sel.setdefault(r['name'], 'zero-shot 誤報最多')
    for r in sorted(ok, key=d)[:1]:
        sel.setdefault(r['name'], 'zero-shot 反而較好')
    for r in sorted(ok, key=lambda r: max(r['ft_f1'], r['zs_f1']))[:1]:
        sel.setdefault(r['name'], '兩者都失敗')
    return sel


def metrics_chart(path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font_manager.fontManager.addfont(FONT); plt.rcParams['font.family'] = font_manager.FontProperties(fname=FONT).get_name()
    S = {t: json.load(open(SUMMARY[t]))['at_0_5'] for t in (A, B)}
    keys = [('tol_f1', '容許 F1'), ('tol_prec', '容許 Precision'), ('tol_rec', '容許 Recall'), ('region_recall', '裂縫區域召回率'), ('iou', '嚴格像素 IoU')]
    col = {A: '#eb6834', B: '#2a78d6'}; lab = {A: 'SAM 3 zero-shot', B: 'SAM 3 + dacl10k fine-tune'}
    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=150); fig.patch.set_facecolor('#fcfcfb'); ax.set_facecolor('#fcfcfb')
    x = np.arange(len(keys)); w = 0.36
    for i, t in enumerate((A, B)):
        v = [S[t][k] for k, _ in keys]
        bars = ax.bar(x + (i - 0.5) * (w + 0.02), v, w, color=col[t], label=lab[t], zorder=3)
        for b, val in zip(bars, v):
            ax.text(b.get_x() + b.get_width() / 2, val + 0.012, f'{val:.3f}', ha='center', va='bottom', fontsize=9.5, color='#52514e')
    ax.set_xticks(x, [n for _, n in keys], fontsize=11, color='#0b0b0b'); ax.set_ylim(0, 0.7)
    ax.tick_params(axis='y', colors='#898781', labelsize=9); ax.tick_params(axis='x', length=0)
    ax.grid(axis='y', color='#e1e0d9', linewidth=0.8, zorder=0)
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_color('#c3c2b7')
    ax.legend(frameon=False, fontsize=10.5, loc='upper right')
    ax.set_title('自家 172 張橋梁照片(門檻 0.5、容許誤差 5 px)', fontsize=13, color='#0b0b0b', loc='left', pad=12)
    fig.text(0.01, 0.01, f"每張圖平均誤報區域數:zero-shot {S[A]['false_regions_per_img']:.2f},fine-tune {S[B]['false_regions_per_img']:.2f}",
             fontsize=9.5, color='#52514e')
    fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(path, facecolor=fig.get_facecolor()); plt.close(fig)


if __name__ == '__main__':
    c.be_polite(1)
    os.makedirs(os.path.join(OUT, 'all'), exist_ok=True)
    sp = json.load(open(os.path.join(c.OWN, 'splits.json')))['splits']
    names = sp['ft_train'] + sp['ft_val'] + sp['test']
    rows = []
    for n in names:
        fig, sc, gpx = figure(n)
        cv2.imencode('.jpg', fig[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(os.path.join(OUT, 'all', n + '.jpg'))
        rows.append(dict(name=n, label_px=gpx, zs_p=sc[A]['tol_prec'], zs_r=sc[A]['tol_rec'], zs_f1=sc[A]['tol_f1'], zs_false=sc[A]['false_regions_per_img'],
                         ft_p=sc[B]['tol_prec'], ft_r=sc[B]['tol_rec'], ft_f1=sc[B]['tol_f1'], ft_false=sc[B]['false_regions_per_img']))
    with open(os.path.join(OUT, 'per_image.csv'), 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader()
        w.writerows([{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in rows])
    sel = pick(rows)
    sd = os.path.join(OUT, 'selected')
    if os.path.isdir(sd):
        shutil.rmtree(sd)
    os.makedirs(sd)
    for i, (n, why) in enumerate(sel.items(), 1):
        shutil.copy(os.path.join(OUT, 'all', n + '.jpg'), os.path.join(sd, f'{i}_{why}_{n}.jpg'))
    metrics_chart(os.path.join(OUT, 'metrics.png'))
    print(len(rows), 'figures ->', OUT)
    for n, why in sel.items():
        r = next(r for r in rows if r['name'] == n)
        print(f"  {why:12s} {n:10s} label {r['label_px']:6d}px  zs F1 {r['zs_f1']:.2f} (false {r['zs_false']:.0f})  ft F1 {r['ft_f1']:.2f}")
