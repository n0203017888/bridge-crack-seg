"""Crack segmentation: train / fine-tune / evaluate.

  pretrain on dacl10k      python src/crackseg.py train --data dacl --out runs/dacl
  fine-tune on own data    python src/crackseg.py train --data own --init runs/dacl/best.pt --out runs/dacl_ft
  evaluate on own test     python src/crackseg.py eval --ckpt runs/dacl_ft/best.pt --split test

Own images are processed with the long side capped at CAP px; training uses random 512 crops,
inference uses overlapping sliding windows, so thin cracks are never lost to whole-image resizing.
"""
import argparse, json, math, os, random, time
import numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as F
import timm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OWN = os.path.join(ROOT, 'bridge_crack_172')
DACL = os.path.join(ROOT, 'public_data', 'dacl10k_crack')
DACL_SPLITS = {'dacl811': 'split_80_10_10.json', 'dacl712': 'split_70_10_20.json'}   # --data kind -> own split file
CAP = 2048          # long-side cap for own images
CROP = 512
TOL_PX = 5          # tolerance of the tolerant metrics, in pixels (0 = old rule, 0.5% of the long side)
MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255
os.environ.setdefault('OMP_NUM_THREADS', '4'); os.environ.setdefault('MKL_NUM_THREADS', '4')
cv2.setNumThreads(0)


def imread(p, flag=cv2.IMREAD_COLOR):
    return cv2.imdecode(np.fromfile(p, dtype=np.uint8), flag)


def load_own(name):
    im = imread(os.path.join(OWN, 'images', name + '.jpg'))
    m = (imread(os.path.join(OWN, 'masks', name + '.png'), cv2.IMREAD_GRAYSCALE) > 0).astype(np.uint8)
    h, w = m.shape
    if max(h, w) > CAP:
        s = CAP / max(h, w)
        im = cv2.resize(im, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        m = cv2.resize(m, (round(w * s), round(h * s)), interpolation=cv2.INTER_NEAREST)
    return im, m


def load_dacl(name):
    return imread(os.path.join(DACL, 'images', name + '.jpg')), imread(os.path.join(DACL, 'masks', name + '.png'), cv2.IMREAD_GRAYSCALE)


# ----------------------------------------------------------------------------- data
class Patches(torch.utils.data.Dataset):
    """Random scaled crops; items = (name, want_positive)."""

    def __init__(self, items, loader, scale, length):
        self.items, self.loader, self.scale, self.length = items, loader, scale, length

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        name, want_pos = self.items[random.randrange(len(self.items))] if self.length != len(self.items) else self.items[i]
        im, m = self.loader(name)
        s = math.exp(random.uniform(math.log(self.scale[0]), math.log(self.scale[1])))
        src = int(round(CROP / s))                      # crop size in source pixels
        h, w = m.shape
        cy, cx = random.randrange(h), random.randrange(w)
        if want_pos:
            ys, xs = np.nonzero(m == 1)
            if len(ys):
                j = random.randrange(len(ys))
                cy = ys[j] + random.randint(-src // 3, src // 3)
                cx = xs[j] + random.randint(-src // 3, src // 3)
        y0 = int(np.clip(cy - src // 2, 0, max(h - src, 0))); x0 = int(np.clip(cx - src // 2, 0, max(w - src, 0)))
        im = im[y0:y0 + src, x0:x0 + src]; m = m[y0:y0 + src, x0:x0 + src]
        ph, pw = src - im.shape[0], src - im.shape[1]
        if ph or pw:                                    # image smaller than crop: reflect-pad image, ignore-pad mask
            im = cv2.copyMakeBorder(im, 0, ph, 0, pw, cv2.BORDER_REFLECT_101)
            m = cv2.copyMakeBorder(m, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=255)
        im = cv2.resize(im, (CROP, CROP), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        m = cv2.resize(m, (CROP, CROP), interpolation=cv2.INTER_NEAREST)
        k = random.randrange(4)
        im, m = np.rot90(im, k), np.rot90(m, k)
        if random.random() < 0.5:
            im, m = im[:, ::-1], m[:, ::-1]
        im = im.astype(np.float32)
        if random.random() < 0.8:                       # brightness / contrast / gamma
            im = (im - 127.5) * random.uniform(0.7, 1.3) + 127.5 + random.uniform(-30, 30)
            im = 255 * np.clip(im / 255, 0, 1) ** random.uniform(0.7, 1.4)
        if random.random() < 0.5:                       # colour cast / desaturation
            g = im.mean(2, keepdims=True); a = random.uniform(0, 1.3)
            im = g + (im - g) * a + np.random.uniform(-10, 10, (1, 1, 3))
        if random.random() < 0.25:
            im = cv2.GaussianBlur(im, (0, 0), random.uniform(0.5, 1.5))
        if random.random() < 0.25:
            q = random.randint(30, 80)
            im = cv2.imdecode(cv2.imencode('.jpg', np.clip(im, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, q])[1], 1).astype(np.float32)
        im = (np.clip(im, 0, 255) - MEAN[::-1]) / STD[::-1]          # BGR order
        im = np.ascontiguousarray(im[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32)  # -> RGB, CHW
        return torch.from_numpy(im), torch.from_numpy(np.ascontiguousarray(m)).long()


def build_data(kind):
    if kind == 'dacl':
        idx = json.load(open(os.path.join(DACL, 'index.json')))
        tr = [r for r in idx if r['split'] == 'train']
        pos = [(r['name'], True) for r in tr if r['has_crack']]
        neg = [(r['name'], False) for r in tr if not r['has_crack']]
        # every crack image appears positively; equally many crops come from crack-free images (hard negatives)
        items = pos * 2 + [(n, False) for n, _ in pos] + neg
        weights = None
        va = [r for r in idx if r['split'] == 'validation']
        rng = random.Random(0)
        val = [r['name'] for r in va if r['has_crack']] + rng.sample([r['name'] for r in va if not r['has_crack']], 150)
        return Patches(items, load_dacl, (0.4, 1.3), 6000), val, load_dacl
    if kind in DACL_SPLITS:                             # own dacl10k splits (make_dacl_split.py); val = the whole val split
        sp = json.load(open(os.path.join(DACL, DACL_SPLITS[kind])))
        hc = {r['name']: r['has_crack'] for r in json.load(open(os.path.join(DACL, 'index.json')))}
        pos = [(n, True) for n in sp['train'] if hc[n]]
        neg = [(n, False) for n in sp['train'] if not hc[n]]
        items = pos * 2 + [(n, False) for n, _ in pos] + neg     # same sampling recipe as 'dacl'
        return Patches(items, load_dacl, (0.4, 1.3), 6000), sp['val'], load_dacl
    sp = json.load(open(os.path.join(OWN, 'splits.json')))['splits']
    items = [(n, True) for n in sp['ft_train']] * 3 + [(n, False) for n in sp['ft_train']]
    return Patches(items, load_own, (0.6, 1.6), 1200), sp['ft_val'], load_own


# ----------------------------------------------------------------------------- model
class Block(nn.Sequential):
    def __init__(self, i, o):
        super().__init__(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))


class CrackNet(nn.Module):
    """ConvNeXt encoder (strides 4..32) + U-Net decoder, with a shallow stride-1/2 stem so thin cracks keep detail."""

    def __init__(self, backbone='convnext_tiny', pretrained=True):
        super().__init__()
        self.enc = timm.create_model(backbone, features_only=True, pretrained=pretrained, drop_path_rate=0.1)
        ch = self.enc.feature_info.channels()
        self.stem1 = Block(3, 24)
        self.stem2 = nn.Sequential(nn.MaxPool2d(2), Block(24, 48))
        d = [256, 128, 96]
        self.up3 = Block(ch[3] + ch[2], d[0]); self.up2 = Block(d[0] + ch[1], d[1]); self.up1 = Block(d[1] + ch[0], d[2])
        self.up0 = Block(d[2] + 48, 48); self.fin = Block(48 + 24, 32)
        self.head = nn.Conv2d(32, 1, 1)

    def forward(self, x):
        s1 = self.stem1(x); s2 = self.stem2(s1)
        f = self.enc(x)
        up = lambda a, b: torch.cat([F.interpolate(a, size=b.shape[-2:], mode='bilinear', align_corners=False), b], 1)
        y = self.up3(up(f[3], f[2])); y = self.up2(up(y, f[1])); y = self.up1(up(y, f[0]))
        y = self.up0(up(y, s2)); y = self.fin(up(y, s1))
        return self.head(y)[:, 0]


def loss_fn(logit, target):
    valid = target != 255
    t = (target == 1).float()
    bce = F.binary_cross_entropy_with_logits(logit, t, reduction='none')
    bce = (bce * valid).sum() / valid.sum().clamp(min=1)
    p = torch.sigmoid(logit) * valid; t = t * valid
    inter = (p * t).sum((1, 2)); den = p.sum((1, 2)) + t.sum((1, 2))
    dice = 1 - ((2 * inter + 1) / (den + 1)).mean()
    return bce + dice


# ----------------------------------------------------------------------------- inference / metrics
@torch.no_grad()
def predict(model, im, win=768, stride=576):
    """Sliding-window probability map for a BGR uint8 image (flip TTA)."""
    h, w = im.shape[:2]
    x = torch.from_numpy(((im[:, :, ::-1].astype(np.float32) - MEAN) / STD).transpose(2, 0, 1).copy()).cuda()[None]
    ph, pw = max(win - h, 0), max(win - w, 0)
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode='reflect')
    H, W = x.shape[-2:]
    ys = sorted(set(list(range(0, H - win, stride)) + [H - win])); xs = sorted(set(list(range(0, W - win, stride)) + [W - win]))
    ramp = torch.minimum(torch.arange(1, win + 1), torch.arange(win, 0, -1)).float().clamp(max=96).cuda()
    wgt = ramp[:, None] * ramp[None]
    acc = torch.zeros(H, W, device='cuda'); cnt = torch.zeros(H, W, device='cuda')
    for y in ys:
        for xx in xs:
            t = x[:, :, y:y + win, xx:xx + win]
            with torch.autocast('cuda', dtype=torch.bfloat16):
                p = torch.sigmoid(model(t).float()) + torch.sigmoid(model(t.flip(-1)).float()).flip(-1)
            acc[y:y + win, xx:xx + win] += p[0] * 0.5 * wgt; cnt[y:y + win, xx:xx + win] += wgt
    return (acc / cnt)[:h, :w].cpu().numpy()


def image_stats(prob, gt, thr):
    """Counts for pixel, tolerance and region metrics. gt: 0/1/255(ignore)."""
    valid = gt != 255
    g = (gt == 1); p = (prob >= thr) & valid
    tol = TOL_PX if TOL_PX else max(2, round(0.005 * max(gt.shape)))   # old rule: 0.5% of long side (8 px at 1600)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1, 2 * tol + 1))
    gd = cv2.dilate(g.astype(np.uint8), k) > 0; pd = cv2.dilate(p.astype(np.uint8), k) > 0
    s = dict(tp=int((p & g).sum()), p=int(p.sum()), g=int(g.sum()), p_near=int((p & gd).sum()), g_near=int((g & pd).sum()))
    n, lab = cv2.connectedComponents(g.astype(np.uint8), connectivity=8)
    s['g_reg'] = n - 1
    s['g_hit'] = sum(1 for i in range(1, n) if (pd & (lab == i)).sum() >= 0.2 * (lab == i).sum())
    n, lab, st, _ = cv2.connectedComponentsWithStats(p.astype(np.uint8), connectivity=8)
    big = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 30]
    s['p_reg'] = len(big)
    s['p_false'] = sum(1 for i in big if not (gd & (lab == i)).any())
    s['n'] = 1
    return s


def summarize(stats):
    t = {k: sum(s[k] for s in stats) for k in stats[0]}
    f = lambda a, b: 2 * a * b / max(a + b, 1e-9)
    pr, rc = t['tp'] / max(t['p'], 1), t['tp'] / max(t['g'], 1)
    tpr, trc = t['p_near'] / max(t['p'], 1), t['g_near'] / max(t['g'], 1)
    return dict(iou=t['tp'] / max(t['p'] + t['g'] - t['tp'], 1), f1=f(pr, rc), prec=pr, rec=rc,
                tol_f1=f(tpr, trc), tol_prec=tpr, tol_rec=trc,
                region_recall=t['g_hit'] / max(t['g_reg'], 1), false_regions_per_img=t['p_false'] / t['n'])


THRS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def evaluate(model, names, loader, thrs=THRS):
    model.eval()
    per = {t: [] for t in thrs}
    for n in names:
        im, m = loader(n)
        prob = predict(model, im)
        for t in thrs:
            per[t].append(image_stats(prob, m, t))
    return {t: summarize(v) for t, v in per.items()}


def load_model(ckpt):
    model = CrackNet(pretrained=False)
    model.load_state_dict(torch.load(ckpt, map_location='cpu')['model'])
    return model.cuda().to(memory_format=torch.channels_last)


# ----------------------------------------------------------------------------- commands
def seed_worker(i):
    s = (torch.initial_seed() + i) % 2**31
    random.seed(s); np.random.seed(s)
    torch.set_num_threads(1)            # one CPU thread per data worker


def be_polite(vram_gb):
    """Keep the desktop usable while training: low CPU priority, few CPU threads, hard VRAM cap."""
    if os.name == 'nt':
        import ctypes
        from ctypes import wintypes
        k32 = ctypes.WinDLL('kernel32', use_last_error=True)
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        k32.SetPriorityClass(k32.GetCurrentProcess(), 0x00004000)  # BELOW_NORMAL, inherited by workers
    else:
        try:
            os.nice(10)                                             # Linux / macOS: lower priority, inherited by workers
        except OSError:
            pass
    torch.set_num_threads(4)
    assert torch.cuda.is_available(), 'CUDA GPU not available - refusing to train on CPU'
    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    torch.cuda.set_per_process_memory_fraction(min(1.0, vram_gb / total))



def train(a):
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
    ds, val_names, loader = build_data(a.data)
    dl = torch.utils.data.DataLoader(ds, batch_size=a.bs, shuffle=True, num_workers=a.workers, drop_last=True,
                                     persistent_workers=True, pin_memory=True, worker_init_fn=seed_worker)
    model = CrackNet(pretrained=not a.init)
    if a.init:
        model.load_state_dict(torch.load(a.init, map_location='cpu')['model'])
    model = model.cuda().to(memory_format=torch.channels_last)
    enc = [p for n, p in model.named_parameters() if n.startswith('enc.')]
    dec = [p for n, p in model.named_parameters() if not n.startswith('enc.')]
    opt = torch.optim.AdamW([{'params': enc, 'lr': a.lr * 0.3}, {'params': dec, 'lr': a.lr}], weight_decay=0.01)
    total = a.epochs * len(dl); warm = min(500, total // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s / total, 1))))
    best, log = -1, []
    for ep in range(a.epochs):
        model.train(); t0 = time.time(); tl = 0
        for x, y in dl:
            x = x.cuda(non_blocking=True).to(memory_format=torch.channels_last); y = y.cuda(non_blocking=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                out = model(x)
            loss = loss_fn(out.float(), y)
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); tl += loss.item()
        rec = dict(epoch=ep + 1, loss=tl / len(dl), sec=round(time.time() - t0))
        if (ep + 1) % a.val_every == 0 or ep + 1 == a.epochs:
            r = evaluate(model, val_names, loader)
            t = max(r, key=lambda k: r[k]['tol_f1'])
            rec.update(val_thr=t, **{'val_' + k: round(v, 4) for k, v in r[t].items()})
            if r[t]['tol_f1'] > best:
                best = r[t]['tol_f1']
                torch.save({'model': model.state_dict(), 'thr': t, 'epoch': ep + 1, 'val': r[t]}, os.path.join(a.out, 'best.pt'))
        log.append(rec); print(json.dumps(rec), flush=True)
        json.dump(log, open(os.path.join(a.out, 'log.json'), 'w'), indent=1)
    torch.save({'model': model.state_dict()}, os.path.join(a.out, 'last.pt'))


def evaluate_cmd(a):
    sp = json.load(open(os.path.join(OWN, 'splits.json')))['splits']
    model = load_model(a.ckpt)
    # threshold is tuned on ft_val only, then applied unchanged to the test split
    rv = evaluate(model, sp['ft_val'], load_own)
    thr = max(rv, key=lambda k: rv[k]['tol_f1'])
    rt = evaluate(model, sp[a.split], load_own, [0.5, thr] if thr != 0.5 else [0.5])
    res = dict(ckpt=a.ckpt, split=a.split, n=len(sp[a.split]), thr_from_ft_val=thr,
               at_0_5={k: round(v, 4) for k, v in rt[0.5].items()}, at_tuned={k: round(v, 4) for k, v in rt[thr].items()})
    print(json.dumps(res, indent=1))
    json.dump(res, open(os.path.join(os.path.dirname(a.ckpt), f'eval_{a.split}.json'), 'w'), indent=1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest='cmd', required=True)
    t = sub.add_parser('train')
    t.add_argument('--data', choices=['dacl', 'own'], required=True); t.add_argument('--out', required=True)
    t.add_argument('--init'); t.add_argument('--epochs', type=int, default=30); t.add_argument('--bs', type=int, default=16)
    t.add_argument('--lr', type=float, default=3e-4); t.add_argument('--val_every', type=int, default=5)
    t.add_argument('--workers', type=int, default=4); t.add_argument('--seed', type=int, default=0)
    e = sub.add_parser('eval'); e.add_argument('--ckpt', required=True); e.add_argument('--split', default='test')
    ap.add_argument('--vram_gb', type=float, default=16)
    a = ap.parse_args()
    be_polite(a.vram_gb)
    train(a) if a.cmd == 'train' else evaluate_cmd(a)
