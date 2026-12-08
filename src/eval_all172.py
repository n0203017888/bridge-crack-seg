"""Test on ALL 172 own images. Only valid for models that never trained on own data (dacl-only or zero-shot).
No threshold is tuned on own data: the headline number is at the fixed threshold 0.5; the sweep is for reference only.
usage: python src/eval_all172.py convnext <ckpt> | sam3ft <ckpt> | dino <ckpt> | sam3zs <prompt> | nnunet <model_folder> [checkpoint_name]
"""
import json, os, sys, time
import torch
import crackseg as c

if __name__ == '__main__':
    c.be_polite(16)
    kind, arg = sys.argv[1], sys.argv[2]
    sp = json.load(open(os.path.join(c.OWN, 'splits.json')))['splits']
    names = sp['ft_train'] + sp['ft_val'] + sp['test']
    assert len(set(names)) == 172
    if kind == 'convnext':
        model = c.load_model(arg).eval(); pred = lambda im: c.predict(model, im); out = os.path.dirname(arg)
    elif kind == 'sam3ft':
        import sam3_ft as s
        model = s.load(arg).eval(); pred = lambda im: c.predict(model, im, s.WIN, s.STRIDE); out = os.path.dirname(arg)
    elif kind == 'dino':                                     # DINOv3 + Mask2Former / simple head (dino_m2f.py)
        import dino_m2f as d
        model = d.load(arg).eval(); pred = lambda im: c.predict(model, im, d.WIN, d.STRIDE); out = os.path.dirname(arg)
    elif kind == 'nnunet':                                   # arg = trained model folder; run with .venv_nnunet python
        import nnunet_run, numpy as np
        from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
        nn = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=True, perform_everything_on_device=True,
                             device=torch.device('cuda'), verbose=False, allow_tqdm=False)
        nn.initialize_from_trained_model_folder(arg, use_folds=(0,), checkpoint_name=sys.argv[3] if len(sys.argv) > 3 else 'checkpoint_final.pth')
        def pred(im):
            x = np.ascontiguousarray(im[:, :, ::-1].transpose(2, 0, 1)[:, None]).astype(np.float32)   # (3, 1, H, W) RGB
            return np.asarray(nn.predict_single_npy_array(x, {'spacing': (999, 1, 1)}, None, None, True)[1])[1, 0].astype(np.float32)
        out = arg
    else:
        import sam3_zeroshot as z
        sam = z.Sam3('facebook/sam3', arg, 'inst'); pred = lambda im: sam.predict(im, 'tile'); out = os.path.join(c.ROOT, 'runs', 'sam3_zeroshot')
    per = {t: [] for t in c.THRS}; t0 = time.time()
    with torch.no_grad():
        for n in names:
            im, m = c.load_own(n)
            p = pred(im)
            for t in c.THRS:
                per[t].append(c.image_stats(p, m, t))
    res = dict(kind=kind, arg=arg, n=len(names), sec=round(time.time() - t0),
               at_0_5={k: round(v, 4) for k, v in c.summarize(per[0.5]).items()},
               sweep={str(t): {k: round(v, 4) for k, v in c.summarize(per[t]).items()} for t in c.THRS})
    # same images as the earlier 86-image test split, for a like-for-like check
    i0 = len(sp['ft_train']) + len(sp['ft_val'])
    res['at_0_5_old_test86'] = {k: round(v, 4) for k, v in c.summarize(per[0.5][i0:]).items()}
    res['at_0_5_other86'] = {k: round(v, 4) for k, v in c.summarize(per[0.5][:i0]).items()}
    json.dump(res, open(os.path.join(out, 'eval_all172.json'), 'w'), indent=1)
    f = lambda d: f"tolF1 {d['tol_f1']:.3f} IoU {d['iou']:.3f} tolP {d['tol_prec']:.3f} tolR {d['tol_rec']:.3f} regRec {d['region_recall']:.3f} false/img {d['false_regions_per_img']:.1f}"
    print(kind, arg, f"{res['sec']}s")
    print(' all172 @0.5 :', f(res['at_0_5'])); print(' old test86   :', f(res['at_0_5_old_test86'])); print(' other 86     :', f(res['at_0_5_other86']))
    print(' sweep tolF1  :', {t: v['tol_f1'] for t, v in res['sweep'].items()})
