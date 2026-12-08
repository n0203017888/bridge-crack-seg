"""2x2 panels per image for a fine-tuned SAM 3 checkpoint (same layout as viz_triptych.py).
usage: python src/viz_sam3_ft.py <ckpt> <thr> <out_dir> [title] [split]
"""
import json, os, sys
import numpy as np, cv2
import crackseg as c
import sam3_ft as s
from viz_triptych import H, panel, overlay

if __name__ == '__main__':
    c.be_polite(16)
    ckpt, thr, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
    title = sys.argv[4] if len(sys.argv) > 4 else 'SAM3 fine-tuned'
    split = sys.argv[5] if len(sys.argv) > 5 else 'test'
    os.makedirs(out, exist_ok=True)
    names = json.load(open(os.path.join(c.OWN, 'splits.json')))['splits'][split]
    model = s.load(ckpt).eval()
    bw = lambda x: np.repeat((x * 255).astype(np.uint8)[:, :, None], 3, 2)
    for n in names:
        im, m = c.load_own(n)
        p = c.predict(model, im, s.WIN, s.STRIDE) >= thr
        gap = np.full((H, 8, 3), 255, np.uint8)
        top = np.hstack([panel(overlay(im, m > 0, (0, 255, 0)), f'{n}  label'), gap, panel(bw(m > 0), 'label mask')])
        bot = np.hstack([panel(overlay(im, p, (0, 0, 255)), f'{title} (thr {thr:g})'), gap, panel(bw(p), 'predicted mask')])
        row = np.vstack([top, np.full((8, top.shape[1], 3), 255, np.uint8), bot])
        cv2.imencode('.jpg', row, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(os.path.join(out, n + '.jpg'))
    print(len(names), 'images ->', out)
