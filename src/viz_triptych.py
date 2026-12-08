"""2x2 panels per image: top = [image + label] [label mask], bottom = [image + prediction] [predicted mask].
usage: python src/viz_triptych.py <ckpt> <thr> <out_dir> [split]
"""
import json, os, sys
import numpy as np, cv2
import crackseg as c

H = 720


def panel(im, title):
    s = H / im.shape[0]
    im = cv2.resize(im, (round(im.shape[1] * s), H), interpolation=cv2.INTER_AREA)
    cv2.rectangle(im, (0, 0), (im.shape[1], 40), (0, 0, 0), -1)
    cv2.putText(im, title, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return im


def overlay(im, m, color):
    o = im.copy()
    o[m] = (0.4 * o[m] + 0.6 * np.array(color)).astype(np.uint8)
    return o


if __name__ == '__main__':
    c.be_polite(16)
    ckpt, thr, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
    split = sys.argv[4] if len(sys.argv) > 4 else 'test'
    os.makedirs(out, exist_ok=True)
    names = json.load(open(os.path.join(c.OWN, 'splits.json')))['splits'][split]
    model = c.load_model(ckpt).eval()
    for n in names:
        im, m = c.load_own(n)
        p = c.predict(model, im) >= thr
        bw = lambda x: np.repeat((x * 255).astype(np.uint8)[:, :, None], 3, 2)
        gap = np.full((H, 8, 3), 255, np.uint8)
        top = np.hstack([panel(overlay(im, m > 0, (0, 255, 0)), f'{n}  label'), gap, panel(bw(m > 0), 'label mask')])
        bot = np.hstack([panel(overlay(im, p, (0, 0, 255)), f'prediction (thr {thr:g})'), gap, panel(bw(p), 'predicted mask')])
        row = np.vstack([top, np.full((8, top.shape[1], 3), 255, np.uint8), bot])
        cv2.imencode('.jpg', row, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(os.path.join(out, n + '.jpg'))
    print(len(names), 'images ->', out)
