"""Build a local review page for one model's far false positives: predicted crack pixels (prob >= 0.5) more than
20 px from any crack label, fragments within 15 px merged into one item. Crops come from the original full-resolution
photo. Nothing is uploaded: open review/fp_<tag>/index.html in a browser; decisions are kept in the browser
(localStorage) and can be exported to JSON / CSV.
usage: python src/make_review.py <tag>      (reads runs/preds/<tag>)
"""
import datetime, json, os, sys
import numpy as np, cv2
import crackseg as c
import fp_analysis as fa

PAD, MIN_SIDE, MERGE, DISP, MAX_UP, MIN_AREA = 48, 224, 15, 560, 3.0, 30
FAR = fa.ZN.index('rebar_rust')                       # zones >= this index are > 20 px from any crack label
BGR = dict(item=(0, 0, 255), pred=(0, 230, 255), crack=(0, 220, 0), spalling=(255, 160, 0), rebar_rust=(0, 140, 255),
           honeycomb=(255, 0, 255))


def ellipse(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def contour(img, mask, color, th):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(img, cs, -1, color, th, cv2.LINE_AA)


def save_jpg(path, img, q=90):
    cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, q])[1].tofile(path)


def build(tag):
    out = os.path.join(c.ROOT, 'review', 'fp_' + tag)
    os.makedirs(os.path.join(out, 'img'), exist_ok=True)
    sp = json.load(open(os.path.join(c.OWN, 'splits.json')))['splits']
    names = sorted(sp['ft_train'] + sp['ft_val'] + sp['test'], key=lambda n: int(n.split('_')[1]))
    items = []
    for n in names:
        _, m = c.load_own(n)
        g = m == 1
        dm = fa.defect_masks(n, m.shape)
        z = fa.zone_map(g, dm)
        p = c.imread(os.path.join(c.ROOT, 'runs', 'preds', tag, n + '.png'), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255
        pb = p >= fa.THR
        far = pb & (z >= FAR)
        k, lab, st, _ = cv2.connectedComponentsWithStats(far.astype(np.uint8), connectivity=8)
        keep = np.isin(lab, [i for i in range(1, k) if st[i, cv2.CC_STAT_AREA] >= MIN_AREA])
        if not keep.any():
            continue
        k2, lab2 = cv2.connectedComponents(cv2.dilate(keep.astype(np.uint8), ellipse(MERGE)), connectivity=8)
        kp, labp = cv2.connectedComponents(pb.astype(np.uint8), connectivity=8)
        hit_comp = np.zeros(kp, bool); hit_comp[np.unique(labp[pb & (z == 0)])] = True
        orig = c.imread(os.path.join(c.OWN, 'images', n + '.jpg'))
        H, W = m.shape; s = orig.shape[1] / W
        ctx_w = 640
        save_jpg(os.path.join(out, 'img', f'{n}_ctx.jpg'), cv2.resize(orig, (ctx_w, round(orig.shape[0] * ctx_w / orig.shape[1])), interpolation=cv2.INTER_AREA), 85)
        per_img = []
        for j in range(1, k2):
            sel = keep & (lab2 == j)
            if not sel.any():
                continue
            ys, xs = np.nonzero(sel)
            bx0, bx1, by0, by1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
            x0, x1, y0, y1 = bx0 - PAD, bx1 + PAD, by0 - PAD, by1 + PAD
            if x1 - x0 < MIN_SIDE: cx = (x0 + x1) // 2; x0, x1 = cx - MIN_SIDE // 2, cx + MIN_SIDE // 2
            if y1 - y0 < MIN_SIDE: cy = (y0 + y1) // 2; y0, y1 = cy - MIN_SIDE // 2, cy + MIN_SIDE // 2
            x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
            X0, Y0, X1, Y1 = round(x0 * s), round(y0 * s), round(x1 * s), round(y1 * s)
            crop = orig[Y0:Y1, X0:X1]
            d = min(MAX_UP, DISP / max(crop.shape[:2]))
            size = (max(1, round(crop.shape[1] * d)), max(1, round(crop.shape[0] * d)))
            raw = cv2.resize(crop, size, interpolation=cv2.INTER_AREA if d < 1 else cv2.INTER_CUBIC)
            rs = lambda a: cv2.resize(a[y0:y1, x0:x1].astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
            ovl = raw.copy()
            for L in ('spalling', 'honeycomb', 'rebar_rust'):
                contour(ovl, rs(dm[L]), BGR[L], 2)
            contour(ovl, rs(g), BGR['crack'], 2)
            contour(ovl, rs(pb & ~sel), BGR['pred'], 1)
            contour(ovl, rs(sel), BGR['item'], 2)
            iid = f'{n}_{len(per_img) + 1:02d}'
            save_jpg(os.path.join(out, 'img', iid + '_raw.jpg'), raw)
            save_jpg(os.path.join(out, 'img', iid + '_ovl.jpg'), ovl)
            zc = np.bincount(z[sel], minlength=len(fa.ZN))[FAR:]
            per_img.append(dict(
                id=iid, name=n, area=int(sel.sum()), mean_prob=round(float(p[sel].mean()), 3),
                zone=fa.ZN[FAR + int(np.argmax(zc))], zone_frac={fa.ZN[FAR + i]: round(float(v / zc.sum()), 3) for i, v in enumerate(zc) if v},
                extends=bool(hit_comp[np.unique(labp[sel])].any()),
                box=[round(bx0 / W, 4), round(by0 / H, 4), round(bx1 / W, 4), round(by1 / H, 4)],
                crop_px=[X1 - X0, Y1 - Y0], img_px=[orig.shape[1], orig.shape[0]]))
        for i, it in enumerate(per_img):
            it['k'], it['k_of'] = i + 1, len(per_img)
        items += per_img
        print(n, len(per_img), 'items', flush=True)
    meta = dict(tag=tag, built=datetime.datetime.now().strftime('%Y-%m-%d %H:%M'), n_images=len(names),
                n_images_with_items=len({it['name'] for it in items}), thr=fa.THR, far_px=fa.NEAR, merge_px=MERGE, min_area=MIN_AREA)
    tpl = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'review_template.html'), encoding='utf-8').read()
    data = json.dumps(dict(meta=meta, items=items), ensure_ascii=False).replace('</', '<\\/')
    open(os.path.join(out, 'index.html'), 'w', encoding='utf-8').write(tpl.replace('/*__DATA__*/null', data))
    json.dump(dict(meta=meta, items=items), open(os.path.join(out, 'items.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=0)
    print(len(items), 'items from', meta['n_images_with_items'], 'images ->', os.path.join(out, 'index.html'))


if __name__ == '__main__':
    build(sys.argv[1])
