"""SAM 3 zero-shot (text prompt) on own images, scored with the same metrics as crackseg.py.
usage: python src/sam3_zeroshot.py [--model facebook/sam3] [--prompt crack] [--mode tile|whole] [--head inst|sem]
                                   [--split test]
  mode  tile  = 768 px sliding window (each window is resized to the model's 1008 px input)
        whole = the whole image resized to 1008 px in one pass
  head  inst  = per-pixel max over detected instances of (instance score x mask probability)
        sem   = the model's semantic segmentation output
"""
import argparse, json, os
import numpy as np, cv2, torch
import torch.nn.functional as F
import crackseg as c


class Sam3:
    def __init__(self, model_id, prompt, head, bs=4):
        from transformers import Sam3Model, Sam3Processor
        self.proc = Sam3Processor.from_pretrained(model_id)
        self.model = Sam3Model.from_pretrained(model_id).cuda().eval()
        self.prompt, self.head, self.bs = prompt, head, bs

    @torch.no_grad()
    def tiles(self, rgb_list):
        """list of HxWx3 RGB uint8 (same size) -> tensor (n, H, W) of probabilities."""
        from PIL import Image
        h, w = rgb_list[0].shape[:2]
        out = []
        for i in range(0, len(rgb_list), self.bs):
            ims = [Image.fromarray(a) for a in rgb_list[i:i + self.bs]]
            inp = self.proc(images=ims, text=[self.prompt] * len(ims), return_tensors='pt').to('cuda')
            with torch.autocast('cuda', dtype=torch.bfloat16):
                o = self.model(**inp)
            if self.head == 'sem':
                p = o.semantic_seg.float().sigmoid()[:, 0]
            else:
                s = o.pred_logits.float().sigmoid()
                if o.presence_logits is not None:
                    s = s * o.presence_logits.float().sigmoid()
                p = (o.pred_masks.float().sigmoid() * s[:, :, None, None]).amax(1)
            out.append(F.interpolate(p[:, None], size=(h, w), mode='bilinear', align_corners=False)[:, 0])
        return torch.cat(out)

    def predict(self, im, mode, win=768, stride=576):
        """BGR uint8 image -> probability map (h, w) float32."""
        rgb = np.ascontiguousarray(im[:, :, ::-1])
        h, w = rgb.shape[:2]
        if mode == 'whole':
            return self.tiles([rgb])[0].cpu().numpy()
        ph, pw = max(win - h, 0), max(win - w, 0)
        if ph or pw:
            rgb = np.pad(rgb, ((0, ph), (0, pw), (0, 0)), mode='reflect')
        H, W = rgb.shape[:2]
        ys = sorted(set(list(range(0, H - win, stride)) + [H - win])); xs = sorted(set(list(range(0, W - win, stride)) + [W - win]))
        pos = [(y, x) for y in ys for x in xs]
        p = self.tiles([rgb[y:y + win, x:x + win] for y, x in pos])
        ramp = torch.minimum(torch.arange(1, win + 1), torch.arange(win, 0, -1)).float().clamp(max=96).cuda()
        wgt = ramp[:, None] * ramp[None]
        acc = torch.zeros(H, W, device='cuda'); cnt = torch.zeros(H, W, device='cuda')
        for (y, x), q in zip(pos, p):
            acc[y:y + win, x:x + win] += q * wgt; cnt[y:y + win, x:x + win] += wgt
        return (acc / cnt)[:h, :w].cpu().numpy()


def run(sam, names, mode, thrs):
    per = {t: [] for t in thrs}
    for n in names:
        im, m = c.load_own(n)
        prob = sam.predict(im, mode)
        for t in thrs:
            per[t].append(c.image_stats(prob, m, t))
    return {t: c.summarize(v) for t, v in per.items()}


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='facebook/sam3'); ap.add_argument('--prompt', default='crack')
    ap.add_argument('--mode', choices=['tile', 'whole'], default='tile'); ap.add_argument('--head', choices=['inst', 'sem'], default='inst')
    ap.add_argument('--split', default='test'); ap.add_argument('--out', default=os.path.join(c.ROOT, 'runs', 'sam3_zeroshot'))
    ap.add_argument('--bs', type=int, default=4); ap.add_argument('--vram_gb', type=float, default=16)
    a = ap.parse_args()
    c.be_polite(a.vram_gb)
    os.makedirs(a.out, exist_ok=True)
    sp = json.load(open(os.path.join(c.OWN, 'splits.json')))['splits']
    sam = Sam3(a.model, a.prompt, a.head, a.bs)
    # threshold is tuned on ft_val only, then applied unchanged to the test split (same rule as crackseg.py)
    rv = run(sam, sp['ft_val'], a.mode, c.THRS)
    thr = max(rv, key=lambda k: rv[k]['tol_f1'])
    rt = run(sam, sp[a.split], a.mode, [0.5, thr] if thr != 0.5 else [0.5])
    res = dict(model=a.model, prompt=a.prompt, mode=a.mode, head=a.head, split=a.split, n=len(sp[a.split]), thr_from_ft_val=thr,
               ft_val_tol_f1={str(k): round(v['tol_f1'], 4) for k, v in rv.items()},
               at_0_5={k: round(v, 4) for k, v in rt[0.5].items()}, at_tuned={k: round(v, 4) for k, v in rt[thr].items()})
    print(json.dumps(res, indent=1))
    tag = f"{a.mode}_{a.head}_{a.prompt.replace(' ', '-')}"
    json.dump(res, open(os.path.join(a.out, f'eval_{a.split}_{tag}.json'), 'w'), indent=1)
