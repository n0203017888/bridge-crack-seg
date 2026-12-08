"""False-positive analysis: where the crack predictions that miss the crack label fall, using the other defect labels
(spalling / rebar_rust / honeycomb) in bridge_crack_172/json_original. Reads the maps written by save_preds.py.
usage: python src/fp_analysis.py <viz_tag or -> <tag> [<tag> ...]      -> runs/fp_analysis/
Every pixel gets one zone (first match wins); predicted pixels (prob >= 0.5) are counted per zone:
  hit         within TOL_PX (5 px) of the crack label   -> correct under the tolerant metric
  near        5-20 px from the crack label               -> too wide / label offset, not a new object
  rebar_rust, honeycomb, spalling   inside that polygon grown by TOL_PX
  other       everywhere else (joints, edges, stains ... needs a visual check)
"""
import csv, json, os, sys
import numpy as np, cv2
import crackseg as c
from viz_triptych import H, panel, overlay

OTHER = ['rebar_rust', 'honeycomb', 'spalling']          # priority when polygons overlap
ZN = ['hit', 'near'] + OTHER + ['other']
NEAR, THR, MIN_AREA = 20, 0.5, 30
COL = dict(crack=(0, 255, 0), hit=(0, 255, 0), near=(0, 255, 255), rebar_rust=(0, 140, 255), honeycomb=(255, 0, 255),
           spalling=(255, 160, 0), other=(0, 0, 255))     # BGR
OUT = os.path.join(c.ROOT, 'runs', 'fp_analysis')
K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * c.TOL_PX + 1, 2 * c.TOL_PX + 1))


def defect_masks(name, shape):
    j = json.load(open(os.path.join(c.OWN, 'json_original', name + '.json'), encoding='utf-8'))
    hw = (j['imageHeight'], j['imageWidth'])
    ms = {L: np.zeros(hw, np.uint8) for L in OTHER}
    for s in j['shapes']:
        if s['label'] in ms:
            cv2.fillPoly(ms[s['label']], [np.round(np.array(s['points'], np.float64)).astype(np.int32)], 1)
    if hw != shape:                                       # same resizing as load_own applies to the crack mask
        ms = {L: cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST) for L, m in ms.items()}
    return {L: m > 0 for L, m in ms.items()}


def zone_map(g, dm):
    z = np.full(g.shape, ZN.index('other'), np.uint8)
    for L in reversed(OTHER):
        z[cv2.dilate(dm[L].astype(np.uint8), K) > 0] = ZN.index(L)
    z[cv2.distanceTransform((~g).astype(np.uint8), cv2.DIST_L2, 5) <= NEAR] = ZN.index('near')
    z[cv2.dilate(g.astype(np.uint8), K) > 0] = ZN.index('hit')      # identical to the tolerant metric's zone
    return z


def viz(im, m, dm, p, z, name, tag, path):
    lab = im.copy()
    for L in ('spalling', 'honeycomb', 'rebar_rust'):
        lab = overlay(lab, dm[L], COL[L])
    lab = overlay(lab, m > 0, COL['crack'])
    pr = im.copy()
    for i, zn in enumerate(ZN):
        pr = overlay(pr, p & (z == i), COL[zn])
    gap = np.full((H, 8, 3), 255, np.uint8)
    row = np.hstack([panel(lab, f'{name}  labels'), gap, panel(pr, f'{tag} prediction (thr {THR:g})')])
    leg = np.full((70, row.shape[1], 3), 255, np.uint8)
    items = [('crack label / pred hit', 'hit'), ('pred 5-20px from crack', 'near'), ('spalling', 'spalling'),
             ('rebar_rust', 'rebar_rust'), ('honeycomb', 'honeycomb'), ('pred elsewhere', 'other')]
    x = 10
    for txt, k in items:
        cv2.rectangle(leg, (x, 22), (x + 22, 44), COL[k], -1)
        cv2.putText(leg, txt, (x + 30, 41), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
        x += 40 + cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)[0][0] + 20
    cv2.imencode('.jpg', np.vstack([row, leg]), [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(path)


if __name__ == '__main__':
    viz_tag, tags = sys.argv[1], sys.argv[2:]
    os.makedirs(OUT, exist_ok=True)
    vdir = os.path.join(OUT, 'viz_' + viz_tag)
    if viz_tag != '-':
        os.makedirs(vdir, exist_ok=True)
    sp = json.load(open(os.path.join(c.OWN, 'splits.json')))['splits']
    names = sp['ft_train'] + sp['ft_val'] + sp['test']
    nz = len(ZN)
    area = np.zeros(nz, np.int64)
    tot = {t: dict(pix=np.zeros(nz, np.int64), reg=np.zeros(nz, np.int64), g=0, g_near=0) for t in tags}
    rows = []
    for n in names:
        im, m = c.load_own(n)
        g = m == 1
        dm = defect_masks(n, m.shape)
        z = zone_map(g, dm)
        area += np.bincount(z.ravel(), minlength=nz)
        for t in tags:
            prob = c.imread(os.path.join(c.ROOT, 'runs', 'preds', t, n + '.png'), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255
            assert prob.shape == m.shape, (t, n, prob.shape, m.shape)
            p = prob >= THR
            pix = np.bincount(z[p], minlength=nz)
            k, lab, st, _ = cv2.connectedComponentsWithStats(p.astype(np.uint8), connectivity=8)
            hist = np.bincount((lab[p].astype(np.int64) * nz + z[p]), minlength=k * nz).reshape(k, nz)
            reg = np.zeros(nz, np.int64)
            for i in range(1, k):                          # false region = >= 30 px and no pixel within 5 px of the label
                if st[i, cv2.CC_STAT_AREA] >= MIN_AREA and hist[i, 0] == 0:
                    reg[1 + int(np.argmax(hist[i, 1:]))] += 1
            T = tot[t]; T['pix'] += pix; T['reg'] += reg
            T['g'] += int(g.sum()); T['g_near'] += int((g & (cv2.dilate(p.astype(np.uint8), K) > 0)).sum())
            rows.append(dict(model=t, name=n, pred_px=int(p.sum()), **{f'px_{zn}': int(v) for zn, v in zip(ZN, pix)},
                             **{f'falsereg_{zn}': int(v) for zn, v in zip(ZN[1:], reg[1:])}))
            if t == viz_tag:
                viz(im, m, dm, p, z, n, t, os.path.join(vdir, n + '.jpg'))
    f1 = lambda a, b: 2 * a * b / max(a + b, 1e-9)
    bg = area[1:].sum()
    res = dict(n_images=len(names), thr=THR, tol_px=c.TOL_PX, near_px=NEAR,
               area_share_outside_hit={zn: round(float(area[i] / bg), 4) for i, zn in enumerate(ZN) if i}, models={})
    for t in tags:
        T = tot[t]; pix, reg = T['pix'], T['reg']
        P, hit, fp = int(pix.sum()), int(pix[0]), int(pix[1:].sum())
        rec = T['g_near'] / T['g']
        on_def = int(sum(pix[ZN.index(L)] for L in OTHER))
        r = dict(pred_px=P, tol_prec=hit / P, tol_rec=rec, tol_f1=f1(hit / P, rec),
                 fp_share={zn: float(pix[i] / fp) for i, zn in enumerate(ZN) if i},
                 enrichment={zn: float(pix[i] / fp / (area[i] / bg)) for i, zn in enumerate(ZN) if i},
                 false_regions_per_img={zn: float(reg[i] / len(names)) for i, zn in enumerate(ZN) if i},
                 false_regions_per_img_total=float(reg.sum() / len(names)),
                 whatif_no_defect_fp=dict(tol_prec=hit / (P - on_def), tol_f1=f1(hit / (P - on_def), rec)),
                 whatif_no_defect_or_near_fp=dict(tol_prec=hit / (P - on_def - int(pix[1])), tol_f1=f1(hit / (P - on_def - int(pix[1])), rec)))
        res['models'][t] = r
    json.dump(res, open(os.path.join(OUT, 'summary.json'), 'w'), indent=1)
    with open(os.path.join(OUT, 'per_image.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    pc = lambda d: '  '.join(f'{k} {100 * v:5.1f}%' for k, v in d.items())
    print('area share outside hit zone:', pc(res['area_share_outside_hit']))
    for t, r in res['models'].items():
        print(f"\n== {t}: tolP {r['tol_prec']:.3f} tolR {r['tol_rec']:.3f} tolF1 {r['tol_f1']:.3f}  false regions/img {r['false_regions_per_img_total']:.2f}")
        print('  FP pixel share :', pc(r['fp_share']))
        print('  enrichment     :', '  '.join(f'{k} {v:5.2f}x' for k, v in r['enrichment'].items()))
        print('  false reg/img  :', '  '.join(f'{k} {v:.2f}' for k, v in r['false_regions_per_img'].items()))
        print('  what-if no FP on other defects        : tolP {tol_prec:.3f} tolF1 {tol_f1:.3f}'.format(**r['whatif_no_defect_fp']))
        print('  what-if also no FP 5-20 px from crack : tolP {tol_prec:.3f} tolF1 {tol_f1:.3f}'.format(**r['whatif_no_defect_or_near_fp']))
