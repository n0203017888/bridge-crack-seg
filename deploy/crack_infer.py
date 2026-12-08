"""Crack segmentation of bridge photos: DINOv3 ViT-L/16 (last 6 blocks fine-tuned) + Mask2Former, trained on dacl10k
(70/10/20 split; test tolerant F1 0.707 at threshold 0.6, 5 px tolerance).

Self-contained: needs only the weight file crack_uf6.pt and the packages in requirements.txt (no internet, no Hugging Face
token, no code from the training repository). Runs on any NVIDIA GPU with >= 4 GB free; bf16 on Ampere and newer, fp16 on
Turing (RTX 20xx) and older, which give the same result (checked on 30 test images: tolerant F1 0.8083 vs 0.8080).

Command line:
  python crack_infer.py photo1.jpg photo2.jpg --out results/
      writes per photo: <name>_overlay.jpg (photo with cracks painted blue), <name>_mask.png (0 / 255),
      <name>_prob.png (crack probability x 255) and <name>.json (crack pixels, regions with bounding boxes, timing)
  python crack_infer.py --selftest
      checks that this machine reproduces the reference outputs in selftest/ (run it once after installing)
In Python (for example inside the web server; load once, reuse for every request):
  from crack_infer import CrackSegmenter
  seg = CrackSegmenter('crack_uf6.pt')
  r = seg.predict_file('photo.jpg')       # or seg.predict(rgb) with an HxWx3 uint8 RGB array, or seg.predict_bytes(data)
  r['mask'], r['prob'], r['regions'], seg.overlay(rgb, r['mask'])

Processing (identical to the evaluation in the training repository):
  photos with a long side over 2048 px are first shrunk to 2048 px (as the own bridge photos were in evaluation); the
  result is scaled back to the original size. The photo is cut into 512 px windows (stride 384) that are each upsampled
  2x for the ViT; window outputs are blended with ramp weights. With tta=True (default) each window is also run
  mirrored left-right and the two are averaged (about 2x slower, slightly better). crack = probability >= 0.6.
"""
import argparse, glob, io, json, os, sys, threading, time, types
os.environ.setdefault('HF_HUB_OFFLINE', '1')            # everything is in the weight file; never go online
import numpy as np, cv2, torch, torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255
OVERLAY_RGB = (0, 114, 178)                              # blue: stays distinct from concrete greys for colour-blind viewers
MIN_REGION = 30                                          # regions smaller than this (px) are not listed (the mask keeps them)


# ----------------------------------------------------------------------------- model (same layout as training)
def _proj(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 1, bias=False), nn.GroupNorm(32, o), nn.Conv2d(o, o, 3, padding=1, bias=False), nn.GroupNorm(32, o))


class DinoPyramid(nn.Module):
    def __init__(self, chans, backbone, layers, up):
        super().__init__()
        import timm
        self.vit = timm.create_model(backbone, pretrained=False, dynamic_img_size=True)
        self.layers, self.up = list(layers), up
        d = self.vit.embed_dim
        self.channels = list(chans)
        self.s4 = nn.Sequential(nn.ConvTranspose2d(d, d // 2, 2, 2), nn.GroupNorm(32, d // 2), nn.GELU(), nn.ConvTranspose2d(d // 2, d // 4, 2, 2), _proj(d // 4, chans[0]))
        self.s8 = nn.Sequential(nn.ConvTranspose2d(d, d // 2, 2, 2), _proj(d // 2, chans[1]))
        self.s16 = _proj(d, chans[2])
        self.s32 = nn.Sequential(nn.MaxPool2d(2), _proj(d, chans[3]))

    def forward(self, x):
        x = F.interpolate(x, scale_factor=self.up, mode='bilinear', align_corners=False)
        f = self.vit.forward_intermediates(x, indices=self.layers, norm=True, intermediates_only=True)
        return types.SimpleNamespace(feature_maps=(self.s4(f[0]), self.s8(f[1]), self.s16(f[2]), self.s32(f[3])))


class DinoM2F(nn.Module):
    def __init__(self, meta):
        super().__init__()
        from transformers import Mask2FormerConfig, Mask2FormerForUniversalSegmentation
        hf = Mask2FormerForUniversalSegmentation(Mask2FormerConfig(num_labels=2, num_queries=meta['queries']))
        chans = hf.model.pixel_level_module.encoder.channels
        hf.model.pixel_level_module.encoder = DinoPyramid(chans, meta['backbone'], meta['layers'], meta['up'])
        self.hf = hf

    def forward(self, x):
        """(B,3,h,w) ImageNet-normalised -> crack logits (B,h,w)."""
        o = self.hf.model(pixel_values=x, output_hidden_states=True, return_dict=True)
        cls = self.hf.class_predictor(o.transformer_decoder_intermediate_states[-1].transpose(0, 1))
        sc = cls.float().softmax(-1)[..., :2]                                  # drop the no-object column
        mk = F.interpolate(o.masks_queries_logits[-1].float(), size=x.shape[-2:], mode='bilinear', align_corners=False).sigmoid()
        seg = torch.einsum('bqc,bqhw->bchw', sc, mk)
        p = seg[:, 1] / (seg[:, 0] + seg[:, 1]).clamp(min=1e-6)
        return torch.logit(p.clamp(1e-6, 1 - 1e-6))


# ----------------------------------------------------------------------------- inference
class CrackSegmenter:
    def __init__(self, weights=os.path.join(HERE, 'crack_uf6.pt'), device=None, dtype=None):
        ck = torch.load(weights, map_location='cpu', weights_only=True)
        self.meta = ck['meta']
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        if self.device.type == 'cuda':
            bf16 = torch.cuda.get_device_capability(self.device)[0] >= 8      # native bf16 from Ampere (RTX 30xx) on
            self.dtype = dtype or (torch.bfloat16 if bf16 else torch.float16)
        else:
            print('WARNING: no CUDA GPU found, running on the CPU (minutes per photo)', file=sys.stderr)
            self.dtype = None
        model = DinoM2F(self.meta)
        model.load_state_dict(ck['state_dict'], strict=True)
        self.model = model.to(self.device).eval()
        self.thr, self.win, self.stride, self.max_side = self.meta['thr'], self.meta['win'], self.meta['stride'], self.meta['max_side']
        self._lock = threading.Lock()                                          # one prediction at a time on the GPU

    @torch.no_grad()
    def prob_map(self, rgb, tta=True):
        """HxWx3 uint8 RGB (already at working size) -> HxW float32 crack probability."""
        dev, win, stride = self.device, self.win, self.stride
        h, w = rgb.shape[:2]
        x = torch.from_numpy(((rgb.astype(np.float32) - MEAN) / STD).transpose(2, 0, 1).copy()).to(dev)[None]
        ph, pw = max(win - h, 0), max(win - w, 0)
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode='reflect')
        H, W = x.shape[-2:]
        ys = sorted(set(list(range(0, H - win, stride)) + [H - win])); xs = sorted(set(list(range(0, W - win, stride)) + [W - win]))
        ramp = torch.minimum(torch.arange(1, win + 1), torch.arange(win, 0, -1)).float().clamp(max=96).to(dev)
        wgt = ramp[:, None] * ramp[None]
        acc = torch.zeros(H, W, device=dev); cnt = torch.zeros(H, W, device=dev)
        for y in ys:
            for xx in xs:
                t = x[:, :, y:y + win, xx:xx + win]
                with torch.autocast(dev.type, dtype=self.dtype, enabled=self.dtype is not None):
                    p = torch.sigmoid(self.model(t).float())
                    if tta:
                        p = 0.5 * (p + torch.sigmoid(self.model(t.flip(-1)).float()).flip(-1))
                acc[y:y + win, xx:xx + win] += p[0] * wgt; cnt[y:y + win, xx:xx + win] += wgt
        return (acc / cnt)[:h, :w].cpu().numpy()

    def predict(self, rgb, tta=True):
        """HxWx3 uint8 RGB photo -> dict(prob HxW float32, mask HxW bool, regions, crack_pixels, ...) at the photo's size."""
        t0 = time.time()
        h, w = rgb.shape[:2]
        s = min(1.0, self.max_side / max(h, w)) if self.max_side else 1.0
        work = cv2.resize(rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else rgb
        with self._lock:
            prob = self.prob_map(work, tta)
        if s < 1:
            prob = cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR)
        mask = prob >= self.thr
        n, _, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        regions = [dict(x=int(st[i, 0]), y=int(st[i, 1]), w=int(st[i, 2]), h=int(st[i, 3]), pixels=int(st[i, 4]))
                   for i in range(1, n) if st[i, 4] >= MIN_REGION * (1 / s) ** 2]   # 30 px at the working size
        regions.sort(key=lambda r: -r['pixels'])
        return dict(prob=prob, mask=mask, regions=regions, crack_pixels=int(mask.sum()), crack_fraction=float(mask.mean()),
                    height=h, width=w, work_scale=round(s, 4), threshold=self.thr, tta=tta, seconds=round(time.time() - t0, 2))

    def predict_file(self, path, tta=True):
        with open(path, 'rb') as f:
            return self.predict_bytes(f.read(), tta)

    def predict_bytes(self, data, tta=True):
        return self.predict(read_rgb(data), tta)

    @staticmethod
    def overlay(rgb, mask, color=OVERLAY_RGB):
        """photo with crack pixels painted (thickened 2 px so thin cracks stay visible when the photo is shown small)."""
        m = cv2.dilate(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
        o = rgb.copy()
        o[m] = (0.25 * o[m] + 0.75 * np.array(color)).astype(np.uint8)
        return o


def read_rgb(data):
    """image file bytes -> HxWx3 uint8 RGB, rotated upright by its EXIF orientation (phone photos)."""
    from PIL import Image, ImageOps
    with Image.open(io.BytesIO(data)) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert('RGB'))


def save_outputs(seg, rgb, r, out, stem):
    os.makedirs(out, exist_ok=True)
    w = lambda p, a, *k: cv2.imencode(os.path.splitext(p)[1], a, *k)[1].tofile(os.path.join(out, p))
    w(f'{stem}_overlay.jpg', seg.overlay(rgb, r['mask'])[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
    w(f'{stem}_mask.png', r['mask'].astype(np.uint8) * 255)
    w(f'{stem}_prob.png', np.round(r['prob'] * 255).astype(np.uint8))
    info = {k: v for k, v in r.items() if k not in ('prob', 'mask')}
    json.dump(dict(image=stem, **info), open(os.path.join(out, f'{stem}.json'), 'w'), indent=1)


# ----------------------------------------------------------------------------- self-test
def selftest(seg, ref_dir=os.path.join(HERE, 'selftest'), make=False):
    """Compare with reference probability maps made on the training machine (fp16, as on an RTX 2080).
    Pass: pooled mask IoU >= 0.98 over the crack images and mean |prob difference| <= 0.005 on every image."""
    ims = sorted(glob.glob(os.path.join(ref_dir, 'images', '*.png')))
    assert ims, f'no self-test images in {ref_dir}'
    os.makedirs(os.path.join(ref_dir, 'ref'), exist_ok=True)
    dev = seg.device
    print(f"torch {torch.__version__}  CUDA {torch.version.cuda}  device {torch.cuda.get_device_name(dev) if dev.type == 'cuda' else 'cpu'}"
          f"  compute capability {torch.cuda.get_device_capability(dev) if dev.type == 'cuda' else '-'}  dtype {seg.dtype}")
    if dev.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(dev)
    inter = union = 0; ok = True; secs = []
    for p in ims:
        rgb = cv2.imread(p)[:, :, ::-1].copy(); stem = os.path.splitext(os.path.basename(p))[0]
        r = seg.predict(rgb); secs.append(r['seconds'])
        rp = os.path.join(ref_dir, 'ref', stem + '.png')
        if make:
            cv2.imwrite(rp, np.round(r['prob'] * 255).astype(np.uint8)); continue
        ref = cv2.imread(rp, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255
        q = np.round(r['prob'] * 255) / 255                                    # same 8-bit rounding as the reference
        mad = float(np.abs(q - ref).mean()); a, b = q >= seg.thr, ref >= seg.thr
        inter += int((a & b).sum()); union += int((a | b).sum())
        good = mad <= 0.005; ok &= good
        print(f'  {stem:28s} {rgb.shape[1]}x{rgb.shape[0]}  {r["seconds"]:6.2f} s  crack px {int(a.sum()):7d} (ref {int(b.sum()):7d})'
              f'  mean |dprob| {mad:.5f}  {"ok" if good else "DIFFERENT"}')
    if dev.type == 'cuda':
        print(f'peak GPU memory {torch.cuda.max_memory_allocated(dev) / 2**30:.2f} GB')
    if make:
        print(f'reference maps written to {ref_dir}/ref ({np.mean(secs):.2f} s per image)')
        return True
    iou = inter / max(union, 1); ok &= iou >= 0.98
    print(f'mask IoU with reference {iou:.4f} (need >= 0.98)  ->  SELF-TEST {"PASSED" if ok else "FAILED"}')
    return ok


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='crack segmentation of bridge photos')
    ap.add_argument('images', nargs='*'); ap.add_argument('--out', default='results')
    ap.add_argument('--weights', default=os.path.join(HERE, 'crack_uf6.pt'))
    ap.add_argument('--no_tta', action='store_true', help='skip the mirrored pass (about 2x faster)')
    ap.add_argument('--device', default=None, help='cuda (default when available), cuda:1, cpu')
    ap.add_argument('--fp16', action='store_true', help='force fp16 (what an RTX 20xx uses) on a newer GPU')
    ap.add_argument('--selftest', action='store_true'); ap.add_argument('--make_ref', action='store_true', help=argparse.SUPPRESS)
    a = ap.parse_args()
    seg = CrackSegmenter(a.weights, a.device, torch.float16 if a.fp16 else None)
    if a.selftest or a.make_ref:
        sys.exit(0 if selftest(seg, make=a.make_ref) else 1)
    for p in a.images:
        rgb = read_rgb(open(p, 'rb').read()); r = seg.predict(rgb, tta=not a.no_tta)
        save_outputs(seg, rgb, r, a.out, os.path.splitext(os.path.basename(p))[0])
        print(f"{p}: {r['width']}x{r['height']}  {r['seconds']} s  crack px {r['crack_pixels']}  regions {len(r['regions'])}")
