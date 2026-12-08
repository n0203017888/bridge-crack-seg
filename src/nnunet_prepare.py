"""Convert the cached dacl10k crack data to nnU-Net raw format (Dataset501_DaclCrack).
Labels: 0 background, 1 crack, 2 ignore (alligator crack). Fold 0 = dacl train / dacl validation.
"""
import json, os
from multiprocessing.pool import ThreadPool
import numpy as np, cv2
import crackseg as c

NN = os.path.join(c.ROOT, 'nnunet')
RAW = os.path.join(NN, 'raw', 'Dataset501_DaclCrack')


def conv(r):
    im, m = c.load_dacl(r['name'])
    cv2.imwrite(os.path.join(RAW, 'imagesTr', r['name'] + '_0000.png'), im, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    lab = np.where(m == 255, 2, m).astype(np.uint8)
    cv2.imwrite(os.path.join(RAW, 'labelsTr', r['name'] + '.png'), lab)


if __name__ == '__main__':
    cv2.setNumThreads(1)
    for d in ('imagesTr', 'labelsTr'):
        os.makedirs(os.path.join(RAW, d), exist_ok=True)
    for d in ('preprocessed', 'results'):
        os.makedirs(os.path.join(NN, d), exist_ok=True)
    idx = [r for r in json.load(open(os.path.join(c.DACL, 'index.json'))) if r['split'] in ('train', 'validation')]
    with ThreadPool(4) as p:
        p.map(conv, idx, chunksize=32)
    json.dump({'channel_names': {'0': 'R', '1': 'G', '2': 'B'}, 'labels': {'background': 0, 'crack': 1, 'ignore': 2},
               'numTraining': len(idx), 'file_ending': '.png'}, open(os.path.join(RAW, 'dataset.json'), 'w'), indent=1)
    split = [{'train': [r['name'] for r in idx if r['split'] == 'train'], 'val': [r['name'] for r in idx if r['split'] == 'validation']}]
    json.dump(split, open(os.path.join(NN, 'splits_final.json'), 'w'))
    print(len(idx), 'cases;', len(split[0]['train']), 'train /', len(split[0]['val']), 'val ->', RAW)
