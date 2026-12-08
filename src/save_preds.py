"""Save crack probability maps for all 172 own images (load_own resolution, uint8 png = prob*255) for offline analysis.
usage: python src/save_preds.py <tag> convnext <ckpt> | sam3ft <ckpt> | dino <ckpt> | sam3zs <prompt> | nnunet <model_folder> [checkpoint_name]
       (nnunet kind: run with .venv_nnunet python)   -> runs/preds/<tag>/<name>.png
"""
import json, os, sys, time
import numpy as np, cv2, torch
import crackseg as c


def make_pred(kind, arg, extra=None):
    if kind == 'convnext':
        model = c.load_model(arg).eval(); return lambda im: c.predict(model, im)
    if kind == 'sam3ft':
        import sam3_ft as s
        model = s.load(arg).eval(); return lambda im: c.predict(model, im, s.WIN, s.STRIDE)
    if kind == 'dino':
        import dino_m2f as d
        model = d.load(arg).eval(); return lambda im: c.predict(model, im, d.WIN, d.STRIDE)
    if kind == 'nnunet':
        import nnunet_run
        from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
        nn = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=True, perform_everything_on_device=True,
                             device=torch.device('cuda'), verbose=False, allow_tqdm=False)
        nn.initialize_from_trained_model_folder(arg, use_folds=(0,), checkpoint_name=extra or 'checkpoint_final.pth')
        def pred(im):
            x = np.ascontiguousarray(im[:, :, ::-1].transpose(2, 0, 1)[:, None]).astype(np.float32)
            return np.asarray(nn.predict_single_npy_array(x, {'spacing': (999, 1, 1)}, None, None, True)[1])[1, 0].astype(np.float32)
        return pred
    if kind == 'sam3zs':
        import sam3_zeroshot as z
        sam = z.Sam3('facebook/sam3', arg, 'inst'); return lambda im: sam.predict(im, 'tile')
    raise ValueError(kind)


if __name__ == '__main__':
    c.be_polite(16)
    tag, kind, arg = sys.argv[1:4]
    out = os.path.join(c.ROOT, 'runs', 'preds', tag); os.makedirs(out, exist_ok=True)
    sp = json.load(open(os.path.join(c.OWN, 'splits.json')))['splits']
    names = sp['ft_train'] + sp['ft_val'] + sp['test']
    pred = make_pred(kind, arg, sys.argv[4] if len(sys.argv) > 4 else None)
    t0 = time.time()
    with torch.no_grad():
        for n in names:
            im, _ = c.load_own(n)
            p = np.clip(pred(im), 0, 1)
            cv2.imencode('.png', np.round(p * 255).astype(np.uint8))[1].tofile(os.path.join(out, n + '.png'))
    json.dump(dict(kind=kind, arg=arg, extra=sys.argv[4:], n=len(names), sec=round(time.time() - t0)), open(os.path.join(out, 'info.json'), 'w'))
    print(tag, len(names), 'maps', f'{time.time() - t0:.0f}s ->', out)
