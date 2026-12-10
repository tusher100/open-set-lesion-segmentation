# %% [markdown]
# # Paper 4 - notebook 05: Track B, pest damage on other crops inflates disease severity
# Train on the CC0 Kaggle leaf-disease masks (multi-crop; disease vs not disease; leaf area from the excess-green index),
# then run on photos that contain **no disease**: Tuta absoluta tomato (healthy / leaf-miner attack) and soybean
# (healthy / caterpillar / Diabrotica). True disease severity on every one of these photos is 0, so every predicted
# disease pixel is inflation. The question: does pest damage inflate severity more than healthy leaves do, and how much
# does the guard (energy score, pixel or region-pooled, threshold keeps 95% of validation disease pixels) remove?
#
# Recipes: closed, draem2, pdos2 (same as notebook 04), 3 seeds each, plus the 3-seed closed ensemble.
#
# **Settings:** GPU T4 x2, Internet ON. Input: output of `p4_00_data_setup`. About 1.5 h.

# %%
import os, json, glob, time, subprocess, sys
import numpy as np, pandas as pd, cv2
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
import torch

CFG = dict(
    input_root=os.environ.get('P4_INPUT', '/kaggle/input'), work=os.environ.get('P4_WORK', '/kaggle/working'),
    size=(int(os.environ.get('P4_W', 512)), int(os.environ.get('P4_H', 384))),
    epochs=int(os.environ.get('P4_EPOCHS', 60)), seeds=[0, 1, 2], pretrained=os.environ.get('P4_PRETRAINED', '1'),
    max_photos=int(os.environ.get('P4_MAXPHOTOS', 0)),
    recipes=dict(closed=('closed', 0.2, 0.5), draem2=('draem', 1.0, 1.0), pdos2=('pdos', 1.0, 1.0)),
)
OUT = os.path.join(CFG['work'], 'p4-out-trackB'); os.makedirs(OUT, exist_ok=True)
CACHE = os.path.join(os.environ.get('P4_CACHE', '/kaggle/temp'), 'p4-cache-B')
TRAIN = os.path.join(CFG['work'], 'p4_05_btrain.py'); EVAL = os.path.join(CFG['work'], 'p4_05_evalB.py')

def find_root():
    for p in glob.glob(os.path.join(CFG['input_root'], '**', 'meta', 'report.json'), recursive=True):
        r = os.path.dirname(os.path.dirname(p))
        if os.path.isdir(os.path.join(r, 'trackB', 'train', 'img')): return r
    raise FileNotFoundError('p4-data not found: Add Input -> Your Work -> Notebooks -> p4_00_data_setup (its output).')
ROOT = find_root(); NGPU = max(1, torch.cuda.device_count())
print('data:', ROOT, '| GPUs:', NGPU)

# %% [markdown]
# ## 1. Cache the training images: landscape, 512x384, labels 0 background / 1 leaf (excess green) / 2 disease (mask)

# %%
W, H = CFG['size']
def veg_mask(x):
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    v = ((2 * g - r - b) > 0.05).astype(np.uint8)
    return cv2.morphologyEx(v, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)).astype(bool)
bt = pd.read_csv(os.path.join(ROOT, 'splits', 'B_train.csv')); ids = bt.key.tolist()
os.makedirs(CACHE, exist_ok=True)
if not os.path.exists(os.path.join(CACHE, 'cache.json')):
    img = np.lib.format.open_memmap(os.path.join(CACHE, 'img.npy'), 'w+', np.uint8, (len(ids), H, W, 3))
    raw = np.lib.format.open_memmap(os.path.join(CACHE, 'raw.npy'), 'w+', np.uint8, (len(ids), H, W))
    def one(k):
        i = ids[k]
        im = Image.open(os.path.join(ROOT, 'trackB', 'train', 'img', f'{i}.jpg')).convert('RGB')
        mk = Image.open(os.path.join(ROOT, 'trackB', 'train', 'mask', f'{i}.png'))
        if im.size[1] > im.size[0]: im, mk = im.transpose(Image.Transpose.ROTATE_90), mk.transpose(Image.Transpose.ROTATE_90)
        x = np.asarray(im.resize((W, H), Image.BILINEAR)); m = np.asarray(mk.resize((W, H), Image.NEAREST)) > 0
        r_ = np.zeros((H, W), np.uint8); r_[veg_mask(x.astype(np.float32) / 255.0)] = 1; r_[m] = 2
        img[k] = x; raw[k] = r_
    list(ThreadPoolExecutor(8).map(one, range(len(ids)))); img.flush(); raw.flush()
    json.dump(dict(ids=ids, h=H, w=W), open(os.path.join(CACHE, 'cache.json'), 'w'))
R_ = np.load(os.path.join(CACHE, 'raw.npy'), mmap_mode='r')
print('cache ready | mean leaf share', round(float((R_ == 1).mean()), 3), '| mean disease share', round(float((R_ == 2).mean()), 3))

# %%
#WRITEFILE p4_05_btrain.py

# %%
#WRITEFILE p4_05_evalB.py

# %%
prev = os.path.join(OUT, 'synthesis_examples_B.png')
subprocess.run([sys.executable, TRAIN, '--root', ROOT, '--cache', CACHE, '--out', OUT, '--method', 'pdos'],
               env={**os.environ, 'P4_PREVIEW': prev}, check=True)
try:
    from IPython.display import Image as _I, display; display(_I(prev))
except Exception:
    pass

# %% [markdown]
# ## 2. Train 9 runs, evaluate 10 entries, two at a time

# %%
def queue_run(jobs):
    t0 = time.time(); q = [j for j in jobs if not os.path.exists(j[2])]; running = {}
    while q or running:
        for g in range(NGPU):
            if g not in running and q:
                name, cmd, done = q.pop(0); log = open(os.path.join(OUT, f'log_{name}.txt'), 'w')
                running[g] = (name, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env={**os.environ, 'CUDA_VISIBLE_DEVICES': str(g)}), time.time())
                print(f'start {name} on GPU {g} [{(time.time() - t0) / 60:.0f} min]', flush=True)
        for g, (name, p, ts) in list(running.items()):
            if p.poll() is not None:
                print(f'end   {name} code {p.returncode} in {(time.time() - ts) / 60:.1f} min', flush=True)
                if p.returncode != 0: print(open(os.path.join(OUT, f'log_{name}.txt')).read()[-3000:]); raise SystemExit('job failed: ' + name)
                del running[g]
        time.sleep(5)

jobs = []
for s in CFG['seeds']:
    for name, (m, lam, sp) in CFG['recipes'].items():
        d = os.path.join(OUT, f'{name}_s{s}'); os.makedirs(d, exist_ok=True)
        jobs.append((f'{name}_s{s}', [sys.executable, TRAIN, '--root', ROOT, '--cache', CACHE, '--out', d, '--method', m, '--seed', str(s),
                     '--epochs', str(CFG['epochs']), '--lam', str(lam), '--syn_p', str(sp), '--pretrained', CFG['pretrained'], '--workers', '2'],
                     os.path.join(d, 'history.csv')))
queue_run(jobs)
EV = os.path.join(OUT, 'eval'); os.makedirs(EV, exist_ok=True)
runs = {f'{n}_s{s}': [os.path.join(OUT, f'{n}_s{s}')] for n in CFG['recipes'] for s in CFG['seeds']}
runs['ensemble_s-1'] = [os.path.join(OUT, f'closed_s{s}') for s in CFG['seeds']]
queue_run([(f'eval_{k}', [sys.executable, EVAL, '--root', ROOT, '--cache', CACHE, '--out', EV, '--name', k, '--runs', *v,
             '--max_photos', str(CFG['max_photos'])], os.path.join(EV, f'{k}.csv')) for k, v in runs.items()])

# %% [markdown]
# ## 3. Severity inflation on pest-only photos, before and after the guard

# %%
D = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(EV, '*.csv'))])
D['recipe'] = D.name.str.rsplit('_s', n=1).str[0]
J = {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob(os.path.join(EV, '*.json'))}
iou = pd.DataFrame([dict(recipe=k.rsplit('_s', 1)[0], name=k, **{f'disease_iou_{a}': b for a, b in v['disease_iou'].items()}) for k, v in J.items()])
for c in ('sev_raw', 'sev_px', 'sev_rg'): D[c.replace('sev', 'flag')] = D[c] > 0.01     # photo shows >1% disease
per_seed = D.groupby(['recipe', 'name', 'set', 'label'])[['sev_raw', 'sev_px', 'sev_rg', 'flag_raw', 'flag_px', 'flag_rg']].mean().reset_index()
T = per_seed.groupby(['set', 'label', 'recipe'])[['sev_raw', 'sev_px', 'sev_rg', 'flag_raw', 'flag_px', 'flag_rg']].mean()
T.to_csv(os.path.join(OUT, 'trackB_table.csv'))
I = iou.groupby('recipe')[['disease_iou_raw', 'disease_iou_px', 'disease_iou_rg']].mean(); I.to_csv(os.path.join(OUT, 'trackB_known_iou.csv'))
known = D[D.set == 'known_test'].copy(); known['err_raw'] = (known.sev_raw - known.true_sev).abs(); known['err_rg'] = (known.sev_rg - known.true_sev).abs()
K = known.groupby('recipe')[['err_raw', 'err_rg']].mean(); K.columns = ['known_sev_mae_raw', 'known_sev_mae_rg']
pd.set_option('display.width', 220)
print('Mean predicted disease share of leaf area (true = 0) and share of photos flagged >1% disease:')
print((T * 100).round(1).to_string())
print('\nKnown disease test set: disease IoU raw / after pixel guard / after region guard, and severity MAE:')
print(I.join(K).round(3).to_string())
# pest minus healthy inflation (same crop, same model): the part of the inflation caused by pest damage
rowsI = []
for (st, rec), g in per_seed.groupby(['set', 'recipe']):
    h = g[g.label == 'healthy'].set_index('name')
    for lab in sorted(set(g.label) - {'healthy'}):
        p = g[g.label == lab].set_index('name')
        for c in ('sev_raw', 'sev_rg'):
            d = (p[c] - h[c]).dropna()
            rowsI.append(dict(set=st, pest=lab, recipe=rec, measure=c, pest_minus_healthy=d.mean(), sd=d.std()))
P = pd.DataFrame(rowsI); P.to_csv(os.path.join(OUT, 'trackB_pest_excess.csv'), index=False)
print('\nExtra predicted disease on pest photos vs healthy photos of the same crop (percentage points):')
print((P.set_index(['set', 'pest', 'recipe', 'measure'])[['pest_minus_healthy', 'sd']] * 100).round(2).unstack('measure').to_string())

# %%
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
recs = list(CFG['recipes']) + ['ensemble']
groups = [(s, l) for s, l in T.index.droplevel('recipe').unique() if s != 'known_test']
fig, ax = plt.subplots(1, 2, figsize=(14, 4)); w = 0.8 / (2 * len(recs))
for j, rec in enumerate(recs):
    for k, (c, lab) in enumerate((('sev_raw', 'raw'), ('sev_rg', 'guard'))):
        v = [T.loc[(s, l, rec), c] * 100 if (s, l, rec) in T.index else np.nan for s, l in groups]
        ax[0].bar(np.arange(len(groups)) + (2 * j + k) * w, v, w, label=f'{rec} {lab}', alpha=1 if k else 0.45)
        v = [T.loc[(s, l, rec), c.replace('sev', 'flag')] * 100 if (s, l, rec) in T.index else np.nan for s, l in groups]
        ax[1].bar(np.arange(len(groups)) + (2 * j + k) * w, v, w, alpha=1 if k else 0.45)
for a, t in zip(ax, ['predicted disease, % of leaf area (truth 0)', 'photos flagged with >1% disease (%)']):
    a.set_xticks(np.arange(len(groups)) + 0.4); a.set_xticklabels([f'{s}\n{l}' for s, l in groups], fontsize=8); a.set_title(t, fontsize=10)
ax[0].legend(fontsize=6, ncol=2); plt.tight_layout(); plt.savefig(os.path.join(OUT, 'trackB_summary.png'), dpi=80); plt.close()
print(sorted(os.listdir(OUT)))
