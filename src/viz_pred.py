"""Side-by-side prediction overlays on own test images. Green = label outline, red = prediction.
usage: python src/viz_pred.py out.jpg name:ckpt[:thr] name:ckpt[:thr] ...
"""
import json, os, sys
import numpy as np, cv2, torch
import crackseg as c

if __name__ == '__main__':
    c.be_polite(16)
    out, specs = sys.argv[1], [s.split('|') for s in sys.argv[2:]]
    sp = json.load(open(os.path.join(c.OWN, 'splits.json')))['splits']['test']
    names = [sp[i] for i in np.random.default_rng(3).choice(len(sp), 6, replace=False)]
    models = [(s[0], c.load_model(s[1]).eval(), float(s[2]) if len(s) > 2 else torch.load(s[1], map_location='cpu')['thr']) for s in specs]
    rows = []
    for n in names:
        im, m = c.load_own(n)
        tiles = []
        for label, model, thr in models:
            p = c.predict(model, im) >= thr
            o = im.copy(); o[p] = (0.35 * o[p] + 0.65 * np.array([0, 0, 255])).astype(np.uint8)
            cn, _ = cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE); cv2.drawContours(o, cn, -1, (0, 255, 0), 2)
            o = cv2.resize(o, (640, 480), interpolation=cv2.INTER_AREA)
            cv2.putText(o, f'{label}  {n}', (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
            tiles.append(o)
        rows.append(np.hstack(tiles))
    for i in range(0, len(rows), 3):
        f = out.replace('.jpg', f'_{i // 3}.jpg')
        cv2.imwrite(f, np.vstack(rows[i:i + 3]), [cv2.IMWRITE_JPEG_QUALITY, 88]); print(f)
