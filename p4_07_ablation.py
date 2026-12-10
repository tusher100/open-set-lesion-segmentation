# %% [markdown]
# # Paper 4 - notebook 07: DINOv2 fusion ablation (backbone size, k) and cost
# Notebook 06: DINOv2 ViT-B/14 lesion-novelty + energy fusion + region pooling raised mean AUPRC from 0.902 to 0.962.
# Here: is it robust to the feature model and k, and does the phone-sized ViT-S/14 keep the gain?
# Configs (all on the draem2 checkpoints, 3 splits x 3 seeds): ViT-S/14, ViT-B/14 (k = 1, 3, 10), ViT-L/14, ViT-B/14 with registers.
# Also times the DINOv2 forward pass per leaf on the T4.
#
# **Settings:** GPU T4 x2, Internet ON. Inputs: outputs of `p4_00_data_setup`, `p4_02_g2`, `p4_03_g2b`, `p4_04_splits`. About 1.5 h.

# %%
import os, json, glob, time, subprocess, pickle, sys
import numpy as np, pandas as pd
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
import torch

CFG = dict(
    input_root=os.environ.get('P4_INPUT', '/kaggle/input'), work=os.environ.get('P4_WORK', '/kaggle/working'),
    holds=['miner', 'rust', 'phoma'], size=(int(os.environ.get('P4_W', 1024)), int(os.environ.get('P4_H', 512))),
    epochs=int(os.environ.get('P4_EPOCHS', 60)), seeds=[0, 1, 2], pretrained=os.environ.get('P4_PRETRAINED', '1'),
    recipes=['draem2'],
    configs=dict(S_k3=('vit_small_patch14_dinov2.lvd142m', 3), B_k1=('vit_base_patch14_dinov2.lvd142m', 1), B_k3=('vit_base_patch14_dinov2.lvd142m', 3),
                 B_k10=('vit_base_patch14_dinov2.lvd142m', 10), L_k3=('vit_large_patch14_dinov2.lvd142m', 3), Breg_k3=('vit_base_patch14_reg4_dinov2.lvd142m', 3)),
)
OUT = os.path.join(CFG['work'], 'p4-out-dino-abl'); os.makedirs(OUT, exist_ok=True)
CACHE_ROOT = os.environ.get('P4_CACHE', '/kaggle/temp')
EVAL = os.path.join(CFG['work'], 'p4_06_eval.py')

def find_root():
    for p in glob.glob(os.path.join(CFG['input_root'], '**', 'meta', 'report.json'), recursive=True):
        r = os.path.dirname(os.path.dirname(p))
        if os.path.isdir(os.path.join(r, 'bracol', 'img')): return r
    raise FileNotFoundError('p4-data not found: Add Input -> Your Work -> Notebooks -> p4_00_data_setup (its output).')
def find_runs():
    """hold -> recipe -> seed -> run dir, from the outputs of notebooks 02, 03 and 04"""
    runs = {}
    for p in glob.glob(os.path.join(CFG['input_root'], '**', 'best.pt'), recursive=True):
        d = os.path.dirname(p); name = os.path.basename(d); parent = os.path.basename(os.path.dirname(d))
        if '_s' not in name: continue
        rec, seed = name.rsplit('_s', 1)
        hold = parent if parent in ('rust', 'phoma') else 'miner' if parent in ('p4-out-g2', 'p4-out-g2b') else None
        if hold and rec in CFG['recipes']: runs.setdefault(hold, {}).setdefault(rec, {})[int(seed)] = d
    for h in CFG['holds']:
        for r in CFG['recipes']:
            if len(runs.get(h, {}).get(r, {})) < len(CFG['seeds']):
                raise FileNotFoundError(f'checkpoints missing for {h}/{r}: add the outputs of p4_02_g2, p4_03_g2b and p4_04_splits as inputs')
    return runs
ROOT = find_root(); RUNS = find_runs()
NGPU = max(1, torch.cuda.device_count())
print('data:', ROOT, '| GPUs:', NGPU); print({h: {r: sorted(v) for r, v in d.items()} for h, d in RUNS.items()})

# %%
W, H = CFG['size']
def build_cache(hold):
    cache = os.path.join(CACHE_ROOT, 'p4-cache-' + hold); os.makedirs(cache, exist_ok=True)
    if os.path.exists(os.path.join(cache, 'cache.json')): return cache
    split = pd.read_csv(os.path.join(ROOT, 'splits', f'A_{hold}.csv')); ids = split[split.level == 'pixel'].id.tolist()
    img = np.lib.format.open_memmap(os.path.join(cache, 'img.npy'), 'w+', np.uint8, (len(ids), H, W, 3))
    raw = np.lib.format.open_memmap(os.path.join(cache, 'raw.npy'), 'w+', np.uint8, (len(ids), H, W))
    def one(k):
        i = ids[k]
        img[k] = np.asarray(Image.open(os.path.join(ROOT, 'bracol', 'img', f'{i}.jpg')).convert('RGB').resize((W, H), Image.BILINEAR))
        raw[k] = np.asarray(Image.open(os.path.join(ROOT, 'bracol', 'mask', f'{i}.png')).resize((W, H), Image.NEAREST))
    list(ThreadPoolExecutor(8).map(one, range(len(ids)))); img.flush(); raw.flush()
    json.dump(dict(ids=ids, h=H, w=W), open(os.path.join(cache, 'cache.json'), 'w'))
    return cache
CACHES = {h: build_cache(h) for h in CFG['holds']}
print('cache ready')

# %%
#WRITEFILE p4_06_eval.py

# %% [markdown]
# ## 1. Re-score the draem2 checkpoints with 6 DINOv2 configs (54 jobs), two at a time

# %%
def queue_run(jobs):
    """jobs: list of (name, cmd, done_file). Runs two at a time, one per GPU."""
    t0 = time.time(); q = [j for j in jobs if not os.path.exists(j[2])]; running = {}
    while q or running:
        for g in range(NGPU):
            if g not in running and q:
                name, cmd, done = q.pop(0); log = open(os.path.join(OUT, f'log_{name}.txt'), 'w')
                running[g] = (name, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env={**os.environ, 'CUDA_VISIBLE_DEVICES': str(g)}), time.time())
                print(f'start {name} on GPU {g} [{(time.time() - t0) / 60:.0f} min]', flush=True)
        for g, (name, p, ts) in list(running.items()):
            if p.poll() is not None:
                txt = open(os.path.join(OUT, f'log_{name}.txt')).read()
                print(f'end   {name} code {p.returncode} in {(time.time() - ts) / 60:.1f} min', flush=True)
                if p.returncode != 0: print(txt[-3000:]); raise SystemExit('job failed: ' + name)
                del running[g]
        time.sleep(5)

EVJ, EVDIR = [], {}
for cfg, (dmodel, k) in CFG['configs'].items():
    for hold in CFG['holds']:
        ev = os.path.join(OUT, cfg, hold); os.makedirs(ev, exist_ok=True); EVDIR[(cfg, hold)] = ev
        for s in CFG['seeds']:
            kname = f'draem2_s{s}'
            EVJ.append((f'eval_{cfg}_{hold}_{kname}', [sys.executable, EVAL, '--root', ROOT, '--cache', CACHES[hold], '--out', ev, '--hold', hold,
                        '--name', kname, '--runs', RUNS[hold]['draem2'][s], '--dino', dmodel, '--k', str(k)], os.path.join(ev, f'{kname}.pkl')))
queue_run(EVJ)

# %% [markdown]
# ## 2. Results per held-out stress and pooled over all three

# %%
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
def fpr95(y, s): f, t, _ = roc_curve(y, s); return float(f[np.searchsorted(t, 0.95)])
cat = lambda recs, key: np.concatenate([r[key] for r in recs])
KEEP = ['closed', 'draem2']
rows = []
for (cfg, hold), ev in EVDIR.items():
    for f in sorted(glob.glob(os.path.join(ev, '*.pkl'))):
        k = os.path.basename(f)[:-4]; rec, seed = k.rsplit('_s', 1)
        e = pickle.load(open(f, 'rb'))
        for s in ['knn', 'fusion']:
            for v in ('px', 'rg'):
                key = f'{v}_{s}'; U, K, V = cat(e['test_unk'], key), cat(e['test_known'], key), cat(e['val'], key)
                y = np.r_[np.ones(len(U)), np.zeros(len(K))]; z = np.r_[U, K]; t = np.quantile(V, 0.95)
                dis_u = cat(e['test_unk'], 'sym_pred_dis')
                rows.append(dict(config=cfg, hold=hold, seed=int(seed), score=s, variant=v, auprc=average_precision_score(y, z),
                                 auroc=roc_auc_score(y, z), fpr95=fpr95(y, z), unk_called_guard=float((dis_u & (U <= t)).mean()),
                                 dino_ms=e.get('dino_ms', np.nan)))
R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, 'ablation_runs.csv'), index=False)
cols = ['auprc', 'auroc', 'fpr95', 'unk_called_guard']
per = R.groupby(['config', 'score', 'variant', 'hold'])[cols].mean()
mean = per.groupby(['config', 'score', 'variant'])[cols].mean()
ms = R.groupby('config').dino_ms.mean()
pd.set_option('display.width', 220)
print(per.xs(('fusion', 'rg'), level=('score', 'variant')).auprc.unstack('hold').assign(mean=lambda d: d.mean(1)).round(3).to_string())
print(); print(mean.round(3).to_string()); print(); print('DINOv2 forward ms per leaf (T4, fp16):'); print(ms.round(1).to_string())
per.to_csv(os.path.join(OUT, 'ablation_per_split.csv')); mean.to_csv(os.path.join(OUT, 'ablation_mean.csv'))
print(sorted(os.listdir(OUT)))
