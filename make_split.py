"""Group-aware split of bridge_crack_172 into finetune-train / finetune-val / test.

Photos with nearby IDs show the same bridge (often the same member), so images are
grouped into contiguous ID blocks (a new block starts when the ID gap exceeds GAP)
and whole blocks are assigned to one split. Among many random assignments the one
closest to the target sizes with the most similar crack-ratio distribution is kept.
"""
import csv, json, os, random
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'bridge_crack_172')
GAP = 10
TARGET = {'ft_train': 0.40, 'ft_val': 0.10, 'test': 0.50}
TRIALS = 20000

rows = list(csv.DictReader(open(os.path.join(ROOT, 'summary.csv'), encoding='utf-8-sig')))
for r in rows:
    r['id'] = int(r['name'].split('_')[1])
    r['lr'] = np.log10(float(r['crack_pixel_ratio']))
    r['big'] = int(r['width']) > 1600
rows.sort(key=lambda r: r['id'])

groups, cur = [], [rows[0]]
for a, b in zip(rows, rows[1:]):
    if b['id'] - a['id'] > GAP:
        groups.append(cur); cur = []
    cur.append(b)
groups.append(cur)

n = len(rows)
all_lr = np.mean([r['lr'] for r in rows]); all_big = np.mean([r['big'] for r in rows])
keys = list(TARGET)
best = None
rng = random.Random(0)
for _ in range(TRIALS):
    assign = [rng.choices(keys, weights=[TARGET[k] for k in keys])[0] for _ in groups]
    cost = 0.0
    for k in keys:
        mem = [r for g, a in zip(groups, assign) if a == k for r in g]
        if not mem:
            cost = 1e9; break
        cost += 4 * abs(len(mem) / n - TARGET[k])
        cost += abs(np.mean([r['lr'] for r in mem]) - all_lr)
        cost += abs(np.mean([r['big'] for r in mem]) - all_big)
    if best is None or cost < best[0]:
        best = (cost, assign)

split = {k: [] for k in keys}
group_of = {}
for gi, (g, a) in enumerate(zip(groups, best[1])):
    for r in g:
        split[a].append(r['name']); group_of[r['name']] = gi
json.dump({'gap': GAP, 'splits': split, 'group': group_of}, open(os.path.join(ROOT, 'splits.json'), 'w'), indent=1)

print(f'{len(groups)} groups (ID gap > {GAP}), sizes: {sorted((len(g) for g in groups), reverse=True)}')
for k in keys:
    mem = [r for r in rows if r['name'] in set(split[k])]
    print(f"{k:9s} n={len(mem):3d} ({len(mem)/n:.0%})  groups={len(set(group_of[r['name']] for r in mem)):2d}  "
          f"median crack ratio={100*np.median([float(r['crack_pixel_ratio']) for r in mem]):.3f}%  "
          f"hi-res={sum(r['big'] for r in mem)}  id range={mem[0]['id']}..{mem[-1]['id']}")
