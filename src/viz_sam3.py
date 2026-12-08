"""2x2 panels per image for SAM 3 zero-shot (same layout as viz_triptych.py).
usage: python src/viz_sam3.py <thr> <out_dir> [prompt] [mode] [head] [split]
"""
import json, os, sys
import numpy as np, cv2
import crackseg as c
import sam3_zeroshot as z
from viz_triptych import H, panel, overlay

if __name__ == '__main__':
    c.be_polite(16)
    thr, out = float(sys.argv[1]), sys.argv[2]
    prompt, mode, head, split = (sys.argv[3:] + ['crack', 'tile', 'inst', 'test'][len(sys.argv) - 3:])[:4]
    os.makedirs(out, exist_ok=True)
    names = json.load(open(os.path.join(c.OWN, 'splits.json')))['splits'][split]
    sam = z.Sam3('facebook/sam3', prompt, head)
    bw = lambda x: np.repeat((x * 255).astype(np.uint8)[:, :, None], 3, 2)
    for n in names:
        im, m = c.load_own(n)
        p = sam.predict(im, mode) >= thr
        gap = np.full((H, 8, 3), 255, np.uint8)
        top = np.hstack([panel(overlay(im, m > 0, (0, 255, 0)), f'{n}  label'), gap, panel(bw(m > 0), 'label mask')])
        bot = np.hstack([panel(overlay(im, p, (0, 0, 255)), f'SAM3 "{prompt}" {mode}/{head} (thr {thr:g})'), gap, panel(bw(p), 'predicted mask')])
        row = np.vstack([top, np.full((8, top.shape[1], 3), 255, np.uint8), bot])
        cv2.imencode('.jpg', row, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(os.path.join(out, n + '.jpg'))
    print(len(names), 'images ->', out)
