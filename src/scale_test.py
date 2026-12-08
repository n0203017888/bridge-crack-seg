"""Inference-scale test: enlarge the image before sliding-window inference, score at the original resolution.
usage: python src/scale_test.py <ckpt> [scales...]      (default scales: 0.75 1 1.5 2 2.5)
Scale is applied on top of load_own (long side already capped at 2048). Threshold is tuned on ft_val per scale.
"""
import json, os, sys, time
import cv2, torch
import crackseg as c


def predict_scaled(model, im, s):
    if s == 1:
        return c.predict(model, im)
    h, w = im.shape[:2]
    big = cv2.resize(im, (round(w * s), round(h * s)), interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
    return cv2.resize(c.predict(model, big), (w, h), interpolation=cv2.INTER_AREA if s > 1 else cv2.INTER_LINEAR)


def run(model, names, s, thrs):
    per = {t: [] for t in thrs}
    for n in names:
        im, m = c.load_own(n)
        prob = predict_scaled(model, im, s)
        for t in thrs:
            per[t].append(c.image_stats(prob, m, t))
    return {t: c.summarize(v) for t, v in per.items()}


if __name__ == '__main__':
    c.be_polite(16)
    ckpt = sys.argv[1]
    scales = [float(x) for x in sys.argv[2:]] or [0.75, 1, 1.5, 2, 2.5]
    sp = json.load(open(os.path.join(c.OWN, 'splits.json')))['splits']
    model = c.load_model(ckpt).eval()
    out = {}
    with torch.no_grad():
        for s in scales:
            t0 = time.time()
            rv = run(model, sp['ft_val'], s, c.THRS)
            thr = max(rv, key=lambda k: rv[k]['tol_f1'])
            rt = run(model, sp['test'], s, sorted({0.5, thr}))
            out[s] = dict(thr=thr, ft_val=rv[thr], test_tuned=rt[thr], test_0_5=rt[0.5])
            f = lambda d: f"tolF1 {d['tol_f1']:.3f} IoU {d['iou']:.3f} regRec {d['region_recall']:.3f} false/img {d['false_regions_per_img']:.1f}"
            print(f"scale {s:g} thr {thr} | ft_val {f(rv[thr])} | test@thr {f(rt[thr])} | test@0.5 {f(rt[0.5])} | {time.time() - t0:.0f}s", flush=True)
    json.dump({str(k): v for k, v in out.items()}, open(os.path.join(os.path.dirname(ckpt), 'scale_test.json'), 'w'), indent=1)
