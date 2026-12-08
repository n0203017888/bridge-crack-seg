"""Fine-tune SAM 3 for crack segmentation, with the same data, loss and metrics as crackseg.py.

The model is wrapped so that it looks like CrackNet: (B,3,H,W) ImageNet-normalised crop -> (B,H,W) logits.
Each crop is resized to SAM 3's 1008 px input; the output is SAM 3's semantic-segmentation head (288 px) resized back.
Trained: last N ViT blocks + FPN neck + DETR encoder + mask decoder + the "crack" prompt embedding. Text encoder is dropped.

usage: python src/sam3_ft.py train --data {dacl,dacl811,own} --out DIR [--init CKPT] [--epochs N] [--bs 4] [--lr 1e-4] [--vit_blocks 16]
       python src/sam3_ft.py eval --ckpt CKPT [--split test]
       python src/sam3_ft.py bench [--bs 4] [--vit_blocks 16]
"""
import argparse, json, math, os, random, time, types
import numpy as np, torch, torch.nn as nn
import torch.nn.functional as F
import crackseg as c

WIN, STRIDE = 512, 384          # inference window = training crop size, so train and test see the same magnification
SIZE = 1008


class Sam3Seg(nn.Module):
    def __init__(self, vit_blocks=16, prompt='crack', model_id='facebook/sam3'):
        super().__init__()
        from transformers import Sam3Model, Sam3Processor
        m = Sam3Model.from_pretrained(model_id)
        tok = Sam3Processor.from_pretrained(model_id).tokenizer(prompt, padding='max_length', max_length=32, return_tensors='pt')
        with torch.no_grad():
            t = m.get_text_features(input_ids=tok['input_ids'], attention_mask=tok['attention_mask']).pooler_output
        self.prompt = nn.Parameter(t.clone())                      # (1, 32, 256), learnable
        self.register_buffer('prompt_mask', tok['attention_mask'])
        m.text_encoder = None; m.text_projection = None            # not needed any more
        self.m = m
        self.register_buffer('mean', torch.tensor(c.MEAN / 255).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(c.STD / 255).view(1, 3, 1, 1))
        for p in m.parameters():
            p.requires_grad = False
        layers = m.vision_encoder.backbone.layers
        self.groups = {'vit': [p for l in layers[len(layers) - vit_blocks:] for p in l.parameters()] if vit_blocks else [],
                       'head': [p for mod in (m.vision_encoder.neck, m.detr_encoder, m.mask_decoder) for p in mod.parameters()] + [self.prompt]}
        for g in self.groups.values():
            for p in g:
                p.requires_grad = True
        # gradient checkpointing on the trainable ViT blocks: recompute activations in backward instead of storing them
        from torch.utils.checkpoint import checkpoint
        for l in layers[len(layers) - vit_blocks:] if vit_blocks else []:
            l.forward = (lambda f: lambda *a, **k: checkpoint(f, *a, use_reentrant=False, **k) if torch.is_grad_enabled() else f(*a, **k))(l.forward)

    def forward(self, x):
        b, _, h, w = x.shape
        x = ((x * self.std + self.mean) - 0.5) / 0.5               # ImageNet normalisation -> SAM 3 normalisation
        x = F.interpolate(x, size=(SIZE, SIZE), mode='bilinear', align_corners=False)
        o = self.m(pixel_values=x, text_embeds=types.SimpleNamespace(pooler_output=self.prompt.expand(b, -1, -1).to(x.dtype)),
                   attention_mask=self.prompt_mask.expand(b, -1))
        return F.interpolate(o.semantic_seg.float(), size=(h, w), mode='bilinear', align_corners=False)[:, 0]

    def trainable_state(self):
        keep = {n for n, p in self.named_parameters() if p.requires_grad}
        return {k: v for k, v in self.state_dict().items() if k in keep}


def evaluate(model, names, loader, thrs=c.THRS):
    model.eval()
    per = {t: [] for t in thrs}
    for n in names:
        im, m = loader(n)
        prob = c.predict(model, im, WIN, STRIDE)
        for t in thrs:
            per[t].append(c.image_stats(prob, m, t))
    return {t: c.summarize(v) for t, v in per.items()}


def load(ckpt):
    ck = torch.load(ckpt, map_location='cpu')
    model = Sam3Seg(ck['vit_blocks'])
    model.load_state_dict(ck['model'], strict=False)
    return model.cuda()


def train(a):
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
    ds, val_names, loader = c.build_data(a.data)
    if a.val_n and len(val_names) > a.val_n:                       # SAM 3 validation is slow: use a fixed subset
        val_names = random.Random(0).sample(val_names, a.val_n)
    dl = torch.utils.data.DataLoader(ds, batch_size=a.bs, shuffle=True, num_workers=a.workers, drop_last=True,
                                     persistent_workers=True, pin_memory=True, worker_init_fn=c.seed_worker)
    if a.init:
        model = load(a.init); vit_blocks = torch.load(a.init, map_location='cpu')['vit_blocks']
    else:
        model = Sam3Seg(a.vit_blocks).cuda(); vit_blocks = a.vit_blocks
    params = [p for g in model.groups.values() for p in g]
    opt = torch.optim.AdamW([{'params': model.groups['vit'], 'lr': a.lr * 0.1}, {'params': model.groups['head'], 'lr': a.lr}], weight_decay=0.01)
    total = a.epochs * len(dl); warm = min(500, total // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s / total, 1))))
    best, log = -1, []
    for ep in range(a.epochs):
        model.train(); t0 = time.time(); tl = 0
        for x, y in dl:
            x = x.cuda(non_blocking=True); y = y.cuda(non_blocking=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                out = model(x)
            loss = c.loss_fn(out.float(), y)
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step(); tl += loss.item()
        rec = dict(epoch=ep + 1, loss=tl / len(dl), sec=round(time.time() - t0), vram_gb=round(torch.cuda.max_memory_allocated() / 2**30, 1))
        if (ep + 1) % a.val_every == 0 or ep + 1 == a.epochs:
            t1 = time.time(); r = evaluate(model, val_names, loader)
            t = max(r, key=lambda k: r[k]['tol_f1'])
            rec.update(val_sec=round(time.time() - t1), val_thr=t, **{'val_' + k: round(v, 4) for k, v in r[t].items()})
            if r[t]['tol_f1'] > best:
                best = r[t]['tol_f1']
                torch.save({'model': model.trainable_state(), 'vit_blocks': vit_blocks, 'data': a.data, 'thr': t, 'epoch': ep + 1, 'val': r[t]}, os.path.join(a.out, 'best.pt'))
        log.append(rec); print(json.dumps(rec), flush=True)
        json.dump(log, open(os.path.join(a.out, 'log.json'), 'w'), indent=1)
    torch.save({'model': model.trainable_state(), 'vit_blocks': vit_blocks}, os.path.join(a.out, 'last.pt'))


def evaluate_cmd(a):
    sp = json.load(open(os.path.join(c.OWN, 'splits.json')))['splits']
    model = load(a.ckpt)
    rv = evaluate(model, sp['ft_val'], c.load_own)                 # threshold from ft_val only
    thr = max(rv, key=lambda k: rv[k]['tol_f1'])
    rt = evaluate(model, sp[a.split], c.load_own, [0.5, thr] if thr != 0.5 else [0.5])
    res = dict(ckpt=a.ckpt, split=a.split, n=len(sp[a.split]), thr_from_ft_val=thr,
               at_0_5={k: round(v, 4) for k, v in rt[0.5].items()}, at_tuned={k: round(v, 4) for k, v in rt[thr].items()})
    print(json.dumps(res, indent=1))
    json.dump(res, open(os.path.join(os.path.dirname(a.ckpt), f'eval_{a.split}.json'), 'w'), indent=1)


def bench(a):
    model = Sam3Seg(a.vit_blocks).cuda().train()
    n = {k: sum(p.numel() for p in g) / 1e6 for k, g in model.groups.items()}
    params = [p for g in model.groups.values() for p in g]
    opt = torch.optim.AdamW(params, lr=1e-6)
    x = torch.randn(a.bs, 3, c.CROP, c.CROP, device='cuda'); y = (torch.rand(a.bs, c.CROP, c.CROP, device='cuda') > 0.99).long()
    for i in range(6):
        if i == 2:
            torch.cuda.synchronize(); t0 = time.time()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            out = model(x)
        loss = c.loss_fn(out.float(), y); opt.zero_grad(); loss.backward(); opt.step()
    torch.cuda.synchronize()
    print(f'vit_blocks {a.vit_blocks} bs {a.bs} | trainable M {n} | {(time.time() - t0) / 4:.2f} s/step | peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest='cmd', required=True)
    t = sub.add_parser('train')
    t.add_argument('--data', choices=['dacl', 'own'] + list(c.DACL_SPLITS), required=True); t.add_argument('--out', required=True)   # dacl811 / dacl712 = own 80/10/10 / 70/10/20 split
    t.add_argument('--init'); t.add_argument('--epochs', type=int, default=10); t.add_argument('--bs', type=int, default=4)
    t.add_argument('--lr', type=float, default=1e-4); t.add_argument('--val_every', type=int, default=2); t.add_argument('--val_n', type=int, default=0)
    t.add_argument('--workers', type=int, default=4); t.add_argument('--seed', type=int, default=0); t.add_argument('--vit_blocks', type=int, default=16)
    e = sub.add_parser('eval'); e.add_argument('--ckpt', required=True); e.add_argument('--split', default='test')
    b = sub.add_parser('bench'); b.add_argument('--bs', type=int, default=4); b.add_argument('--vit_blocks', type=int, default=16)
    ap.add_argument('--vram_gb', type=float, default=16)
    a = ap.parse_args()
    c.be_polite(a.vram_gb)
    {'train': train, 'eval': evaluate_cmd, 'bench': bench}[a.cmd](a)
