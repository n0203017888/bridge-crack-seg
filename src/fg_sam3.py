"""Foreground (bridge structure) maps from SAM 3 zero-shot text prompts, whole image in one pass (1008 px input).
Both heads are saved: inst = per-pixel max over instances of (score x mask prob), sem = semantic_seg output.
usage: python src/fg_sam3.py "concrete" "bridge" ...   -> runs/preds/fg_<head>_<prompt>/<name>.png (uint8, prob*255)
"""
import json, os, sys, time
import numpy as np, cv2, torch
import torch.nn.functional as F
from PIL import Image
import crackseg as c
from sam3_zeroshot import Sam3

if __name__ == '__main__':
    c.be_polite(16)
    prompts = sys.argv[1:]
    sp = json.load(open(os.path.join(c.OWN, 'splits.json')))['splits']
    names = sp['ft_train'] + sp['ft_val'] + sp['test']
    sam = Sam3('facebook/sam3', prompts[0], 'inst', bs=1)
    for pr in prompts:
        t0 = time.time()
        outs = {h: os.path.join(c.ROOT, 'runs', 'preds', f"fg_{h}_{pr.replace(' ', '-')}") for h in ('inst', 'sem')}
        for d in outs.values():
            os.makedirs(d, exist_ok=True)
        for n in names:
            im, _ = c.load_own(n)
            h, w = im.shape[:2]
            inp = sam.proc(images=[Image.fromarray(np.ascontiguousarray(im[:, :, ::-1]))], text=[pr], return_tensors='pt').to('cuda')
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                o = sam.model(**inp)
            s = o.pred_logits.float().sigmoid()
            if o.presence_logits is not None:
                s = s * o.presence_logits.float().sigmoid()
            maps = dict(inst=(o.pred_masks.float().sigmoid() * s[:, :, None, None]).amax(1), sem=o.semantic_seg.float().sigmoid()[:, 0])
            for hd, p in maps.items():
                q = F.interpolate(p[:, None], size=(h, w), mode='bilinear', align_corners=False)[0, 0].clamp(0, 1).cpu().numpy()
                cv2.imencode('.png', np.round(q * 255).astype(np.uint8))[1].tofile(os.path.join(outs[hd], n + '.png'))
        print(f'{pr!r}: {len(names)} images, {time.time() - t0:.0f}s', flush=True)
