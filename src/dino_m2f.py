"""DINOv3 ViT-L/16 (frozen) + Mask2Former for crack semantic segmentation, trained on dacl10k only.

Same data, crops, validation set, checkpoint rule and metrics as sam3_ft.py, so the two are directly comparable.
  backbone  timm vit_large_patch16_dinov3.lvd1689m, frozen (no gradients, eval mode). Each 512 px crop is upsampled
            2x to 1024 px (64x64 tokens), so the stride-4 mask output is 2 px of the original crop.
            --unfreeze k trains the last k of the 24 blocks (lr --bb_lr, no weight decay on 1-D params); patch embed and
            the final norm stay frozen. k = 0 is exactly the original frozen model. --grad_ckpt recomputes block
            activations in the backward pass to save VRAM.
  pyramid   ViTDet-style simple feature pyramid from blocks 6/12/18/24 -> strides 4/8/16/32 of the 1024 input.
  head m2f     Mask2Former pixel decoder + masked-attention transformer decoder (HF transformers), classes
               {0 background, 1 crack}; crack probability = crack score / (background + crack score), so p >= 0.5 is
               exactly Mask2Former's usual argmax semantic inference.
  head simple  control: the same pyramid, FPN top-down fusion, 1x1 conv, BCE + Dice (crackseg.loss_fn).

usage: python src/dino_m2f.py train --head m2f --out runs/dino_m2f [--epochs 20] [--bs 4] [--unfreeze 0] [--bb_lr 1e-5] [--grad_ckpt]
       python src/dino_m2f.py bench --head m2f [--bs 4] [--unfreeze 0] [--grad_ckpt]
"""
import argparse, contextlib, json, math, os, random, time, types
import numpy as np, torch, torch.nn as nn
import torch.nn.functional as F
import timm
import crackseg as c

BACKBONE = 'vit_large_patch16_dinov3.lvd1689m'
LAYERS = [5, 11, 17, 23]        # 0-based block indices feeding strides 4, 8, 16, 32
UP = 2                          # input upsampling before the ViT
WIN, STRIDE = 512, 384          # inference window = training crop size (same as sam3_ft.py)


def proj(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 1, bias=False), nn.GroupNorm(32, o), nn.Conv2d(o, o, 3, padding=1, bias=False), nn.GroupNorm(32, o))


class DinoPyramid(nn.Module):
    """DINOv3 ViT (frozen except the last `unfreeze` blocks) + trainable simple feature pyramid.
    (B,3,h,w) ImageNet-normalised -> 4 maps at strides 4..32."""

    def __init__(self, chans, pretrained=True, unfreeze=0):
        super().__init__()
        self.vit = timm.create_model(BACKBONE, pretrained=pretrained, dynamic_img_size=True).eval()
        for p in self.vit.parameters():
            p.requires_grad = False
        n = len(self.vit.blocks); assert 0 <= unfreeze <= n
        for b in self.vit.blocks[n - unfreeze:]:
            b.requires_grad_(True)
        self.unfreeze = unfreeze
        d = self.vit.embed_dim
        self.channels = list(chans)
        self.s4 = nn.Sequential(nn.ConvTranspose2d(d, d // 2, 2, 2), nn.GroupNorm(32, d // 2), nn.GELU(), nn.ConvTranspose2d(d // 2, d // 4, 2, 2), proj(d // 4, chans[0]))
        self.s8 = nn.Sequential(nn.ConvTranspose2d(d, d // 2, 2, 2), proj(d // 2, chans[1]))
        self.s16 = proj(d, chans[2])
        self.s32 = nn.Sequential(nn.MaxPool2d(2), proj(d, chans[3]))

    def train(self, mode=True):
        super().train(mode)
        self.vit.eval()                                            # the backbone always stays in eval mode
        return self

    def forward(self, x):
        x = F.interpolate(x, scale_factor=UP, mode='bilinear', align_corners=False)
        # with unfrozen blocks no autograd graph is built before the first of them (nothing earlier requires grad)
        with torch.no_grad() if self.unfreeze == 0 else contextlib.nullcontext():
            f = self.vit.forward_intermediates(x, indices=LAYERS, norm=True, intermediates_only=True)
        return types.SimpleNamespace(feature_maps=(self.s4(f[0]), self.s8(f[1]), self.s16(f[2]), self.s32(f[3])))


class DinoM2F(nn.Module):
    def __init__(self, queries=32, pretrained=True, unfreeze=0):
        super().__init__()
        from transformers import Mask2FormerConfig, Mask2FormerForUniversalSegmentation
        cfg = Mask2FormerConfig(num_labels=2, num_queries=queries)
        hf = Mask2FormerForUniversalSegmentation(cfg)              # built with its default (random Swin) backbone ...
        chans = hf.model.pixel_level_module.encoder.channels
        hf.model.pixel_level_module.encoder = DinoPyramid(chans, pretrained, unfreeze)   # ... which is swapped for DINOv3 + pyramid
        self.hf = hf

    def outputs(self, x):
        o = self.hf.model(pixel_values=x, output_hidden_states=True, return_dict=True)
        cls = [self.hf.class_predictor(d.transpose(0, 1)) for d in o.transformer_decoder_intermediate_states]
        return cls, list(o.masks_queries_logits)

    def loss(self, x, y):
        cls, masks = self.outputs(x)
        ml, cl = [], []
        for t in y:                                                # one mask per class present; ignore pixels in neither
            ms, cs = [(t == 0)], [0]
            if (t == 1).any():
                ms.append(t == 1); cs.append(1)
            ml.append(torch.stack(ms).float()); cl.append(torch.tensor(cs, device=t.device))
        with torch.autocast('cuda', enabled=False):
            cls = [v.float() for v in cls]; masks = [v.float() for v in masks]
            aux = [{'masks_queries_logits': m, 'class_queries_logits': k} for m, k in zip(masks[:-1], cls[:-1])]
            ld = self.hf.get_loss_dict(masks[-1], cls[-1], ml, cl, aux)
            return sum(ld.values())

    def forward(self, x):
        """inference: (B,3,h,w) -> crack logits (B,h,w)."""
        cls, masks = self.outputs(x)
        sc = cls[-1].float().softmax(-1)[..., :2]                  # drop the no-object column
        mk = F.interpolate(masks[-1].float(), size=x.shape[-2:], mode='bilinear', align_corners=False).sigmoid()
        seg = torch.einsum('bqc,bqhw->bchw', sc, mk)
        p = seg[:, 1] / (seg[:, 0] + seg[:, 1]).clamp(min=1e-6)
        return torch.logit(p.clamp(1e-6, 1 - 1e-6))


class DinoSimple(nn.Module):
    """Control head: same frozen backbone and pyramid, FPN fusion, per-pixel crack logit."""

    def __init__(self, ch=256, pretrained=True, unfreeze=0):
        super().__init__()
        self.enc = DinoPyramid([ch] * 4, pretrained, unfreeze)
        self.fuse = nn.ModuleList(nn.Sequential(nn.Conv2d(ch, ch, 3, padding=1, bias=False), nn.GroupNorm(32, ch), nn.ReLU(True)) for _ in range(3))
        self.head = nn.Conv2d(ch, 1, 1)

    def forward(self, x):
        f = self.enc(x).feature_maps
        y = f[3]
        for i in (2, 1, 0):
            y = self.fuse[i](f[i] + F.interpolate(y, size=f[i].shape[-2:], mode='bilinear', align_corners=False))
        return F.interpolate(self.head(y), size=x.shape[-2:], mode='bilinear', align_corners=False)[:, 0]

    def loss(self, x, y):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            out = self(x)
        return c.loss_fn(out.float(), y)


def build(head, pretrained=True, unfreeze=0):
    return DinoM2F(pretrained=pretrained, unfreeze=unfreeze) if head == 'm2f' else DinoSimple(pretrained=pretrained, unfreeze=unfreeze)


def vit_of(model):
    return next(m for m in model.modules() if isinstance(m, DinoPyramid)).vit


def param_groups(model, lr, bb_lr, wd=0.05):
    """head: lr, weight decay on everything (as before); unfrozen ViT blocks: bb_lr, no decay on norms / biases / layer scales."""
    head, bb, bb_1d = [], [], []
    for n, p in model.named_parameters():
        if p.requires_grad:
            (head if '.vit.' not in n else bb if p.ndim >= 2 else bb_1d).append(p)
    g = [dict(params=head, lr=lr, weight_decay=wd)]
    if bb:
        g += [dict(params=bb, lr=bb_lr, weight_decay=wd), dict(params=bb_1d, lr=bb_lr, weight_decay=0.)]
    return g


def trainable_state(model):
    keep = {n for n, p in model.named_parameters() if p.requires_grad}
    return {k: v for k, v in model.state_dict().items() if k in keep}


def load(ckpt):
    ck = torch.load(ckpt, map_location='cpu')
    model = build(ck['head'], unfreeze=ck.get('unfreeze', 0))
    miss = model.load_state_dict(ck['model'], strict=False)
    # frozen ViT comes from timm (unfrozen blocks are in the checkpoint); criterion.empty_weight is a loss buffer rebuilt
    # from the config (only trainable params are saved)
    assert not miss.unexpected_keys and all('.vit.' in k or k.endswith('criterion.empty_weight') for k in miss.missing_keys), miss
    return model.cuda()


def evaluate(model, names, loader, thrs=c.THRS):
    model.eval()
    per = {t: [] for t in thrs}
    for n in names:
        im, m = loader(n)
        prob = c.predict(model, im, WIN, STRIDE)
        for t in thrs:
            per[t].append(c.image_stats(prob, m, t))
    return {t: c.summarize(v) for t, v in per.items()}


def train(a):
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
    ds, val_names, loader = c.build_data(a.data)                  # dacl10k only; own images are never touched here
    dl = torch.utils.data.DataLoader(ds, batch_size=a.bs, shuffle=True, num_workers=a.workers, drop_last=True,
                                     persistent_workers=True, pin_memory=True, worker_init_fn=c.seed_worker)
    model = build(a.head, unfreeze=a.unfreeze).cuda()
    vit_of(model).set_grad_checkpointing(a.grad_ckpt)
    params = [p for p in model.parameters() if p.requires_grad]
    groups = param_groups(model, a.lr, a.bb_lr)
    print(f'trainable params {sum(p.numel() for p in params) / 1e6:.1f} M (ViT: last {a.unfreeze} blocks, '
          f'{sum(p.numel() for g in groups[1:] for p in g["params"]) / 1e6:.1f} M, lr {a.bb_lr})', flush=True)
    opt = torch.optim.AdamW(groups, lr=a.lr, weight_decay=0.05)
    meta = dict(head=a.head, data=a.data, unfreeze=a.unfreeze, bb_lr=a.bb_lr)
    total = a.epochs * len(dl); warm = min(500, total // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s / total, 1))))
    best, log = -1, []
    for ep in range(a.epochs):
        model.train(); t0 = time.time(); tl = 0
        for x, y in dl:
            x = x.cuda(non_blocking=True); y = y.cuda(non_blocking=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = model.loss(x, y)
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step(); tl += loss.item()
        rec = dict(epoch=ep + 1, loss=tl / len(dl), sec=round(time.time() - t0), vram_gb=round(torch.cuda.max_memory_allocated() / 2**30, 1))
        if (ep + 1) % a.val_every == 0 or ep + 1 == a.epochs:
            t1 = time.time(); r = evaluate(model, val_names, loader)
            t = max(r, key=lambda k: r[k]['tol_f1'])
            rec.update(val_sec=round(time.time() - t1), val_thr=t, **{'val_' + k: round(v, 4) for k, v in r[t].items()})
            if r[t]['tol_f1'] > best:
                best = r[t]['tol_f1']
                torch.save({'model': trainable_state(model), **meta, 'thr': t, 'epoch': ep + 1, 'val': r[t]}, os.path.join(a.out, 'best.pt'))
        log.append(rec); print(json.dumps(rec), flush=True)
        json.dump(log, open(os.path.join(a.out, 'log.json'), 'w'), indent=1)
    torch.save({'model': trainable_state(model), **meta}, os.path.join(a.out, 'last.pt'))


def bench(a):
    model = build(a.head, unfreeze=a.unfreeze).cuda().train()
    vit_of(model).set_grad_checkpointing(a.grad_ckpt)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(param_groups(model, 1e-6, 1e-7))
    x = torch.randn(a.bs, 3, c.CROP, c.CROP, device='cuda')
    y = (torch.rand(a.bs, c.CROP, c.CROP, device='cuda') > 0.98).long()
    for i in range(8):
        if i == 3:
            torch.cuda.synchronize(); t0 = time.time()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss = model.loss(x, y)
        opt.zero_grad(); loss.backward(); opt.step()
    torch.cuda.synchronize(); dt = (time.time() - t0) / 5
    model.eval()
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        out = model(x[:1])
    print(f'head {a.head} bs {a.bs} unfreeze {a.unfreeze} ckpt {a.grad_ckpt} | trainable {sum(p.numel() for p in params) / 1e6:.1f} M | {dt:.2f} s/step '
          f'| peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB | loss {loss.item():.3f} | infer out {tuple(out.shape)}', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest='cmd', required=True)
    t = sub.add_parser('train')
    t.add_argument('--head', choices=['m2f', 'simple'], required=True); t.add_argument('--out', required=True)
    t.add_argument('--epochs', type=int, default=20); t.add_argument('--bs', type=int, default=4)
    t.add_argument('--lr', type=float, default=1e-4); t.add_argument('--val_every', type=int, default=2)
    t.add_argument('--workers', type=int, default=4); t.add_argument('--seed', type=int, default=0)
    t.add_argument('--data', choices=['dacl'] + list(c.DACL_SPLITS), default='dacl')   # dacl811 / dacl712 = own 80/10/10 / 70/10/20 split
    t.add_argument('--unfreeze', type=int, default=0); t.add_argument('--bb_lr', type=float, default=1e-5)
    t.add_argument('--grad_ckpt', action='store_true')
    b = sub.add_parser('bench'); b.add_argument('--head', choices=['m2f', 'simple'], default='m2f'); b.add_argument('--bs', type=int, default=4)
    b.add_argument('--unfreeze', type=int, default=0); b.add_argument('--grad_ckpt', action='store_true')
    ap.add_argument('--vram_gb', type=float, default=16)
    a = ap.parse_args()
    c.be_polite(a.vram_gb)
    {'train': train, 'bench': bench}[a.cmd](a)
