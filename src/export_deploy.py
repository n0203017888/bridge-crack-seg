"""Build the deployment package in deploy/ from a trained DINOv3 + M2F checkpoint (default: the 6-unfrozen-block model).
  deploy/crack_uf6.pt            full fp32 weights (DINOv3 backbone + fine-tuned blocks + Mask2Former) + settings, so the
                                 server needs neither the training code nor Hugging Face access
  deploy/selftest/images/*.png   a few dacl10k test images (lossless PNG, so every machine decodes identical pixels)
Checks that deploy/crack_infer.py gives exactly the training repository's predictions (crackseg.predict) on them.
Then make the self-test references with:  python deploy/crack_infer.py --make_ref --fp16
usage: python src/export_deploy.py [ckpt]
"""
import json, os, sys
import numpy as np, cv2, torch
import crackseg as c
import dino_m2f as d

CK = sys.argv[1] if len(sys.argv) > 1 else os.path.join(c.ROOT, 'runs', 'dino_m2f_dacl712_uf6', 'best.pt')
OUT = os.path.join(c.ROOT, 'deploy')

if __name__ == '__main__':
    c.be_polite(16)
    ck = torch.load(CK, map_location='cpu')
    model = d.load(CK).eval()
    meta = dict(backbone=d.BACKBONE, layers=d.LAYERS, up=d.UP, queries=32, win=d.WIN, stride=d.STRIDE, thr=float(ck['thr']),
                max_side=c.CAP, unfreeze=ck.get('unfreeze', 0), source=os.path.relpath(CK, c.ROOT), epoch=ck.get('epoch'),
                data=ck.get('data'), val=ck.get('val'))
    ev = os.path.join(os.path.dirname(CK), 'eval_dacl_test.json')
    if os.path.exists(ev):
        r = json.load(open(ev)); meta['test_tol_f1'] = {'0.5': r['at_0_5']['all']['tol_f1'], str(r['val_thr']): r['at_val_thr']['all']['tol_f1']}
    sd = {k: v.detach().float().cpu().contiguous() for k, v in model.state_dict().items()}
    torch.save({'state_dict': sd, 'meta': meta}, os.path.join(OUT, 'crack_uf6.pt'))
    print(f"weights -> deploy/crack_uf6.pt  ({sum(v.numel() for v in sd.values()) / 1e6:.0f} M values, "
          f"{os.path.getsize(os.path.join(OUT, 'crack_uf6.pt')) / 2**30:.2f} GB)  thr {meta['thr']}")

    # self-test images: 3 crack images of different sizes with mid-to-good F1 + 1 crack-free image, all from the test split
    r = json.load(open(ev)); names = json.load(open(os.path.join(c.DACL, c.DACL_SPLITS[ck['data']])))['test']
    from compare_paired import pooled
    cols = list(r['at_val_thr']['per_image'][0])
    f1 = lambda s: float(pooled(np.array([s[k] for k in cols])[None], cols)['tol_f1'][0])
    crack = [(n, s) for n, s in zip(names, r['at_val_thr']['per_image']) if s['g'] > 2000 and 0.6 < f1(s) < 0.9]
    free = [n for n, s in zip(names, r['at_val_thr']['per_image']) if s['g'] == 0 and s['p_false'] == 0]
    sizes = {}
    for n, _ in crack:
        sizes.setdefault(c.load_dacl(n)[0].shape[:2], n)
        if len(sizes) == 3:
            break
    pick = list(sizes.values()) + [free[len(free) // 2]]
    sd_dir = os.path.join(OUT, 'selftest', 'images'); os.makedirs(sd_dir, exist_ok=True)
    sys.path.insert(0, OUT)
    import crack_infer as ci
    seg = ci.CrackSegmenter(os.path.join(OUT, 'crack_uf6.pt'))
    for n in pick:
        im, _ = c.load_dacl(n)
        cv2.imwrite(os.path.join(sd_dir, n + '.png'), im)
        a = c.predict(model, im, d.WIN, d.STRIDE)                       # training repository (bf16 here)
        b = seg.prob_map(np.ascontiguousarray(im[:, :, ::-1]))           # deployment code, same dtype on this GPU
        print(f'  {n:30s} {im.shape[1]}x{im.shape[0]}  max |prob diff| repo vs deploy {np.abs(a - b).max():.2e}')
