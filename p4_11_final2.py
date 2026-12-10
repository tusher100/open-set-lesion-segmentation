# %% [markdown]
# # Paper 4 - notebook 11: QuickGELU fine-tune, Track B with fusion, severity guard table, Fig. 1 maps
# 1. **QuickGELU fine-tune.** The phone export needs GELU replaced by x*sigmoid(1.702x) (notebook 10). This fine-tunes the
#    leaf-miner draem2 FastViT-T8 checkpoints (3 seeds) for a few epochs with QuickGELU, same recipe, low learning rate, and
#    re-scores them (ViT-S/14 fusion). Control: the same checkpoints with QuickGELU swapped in and no fine-tune.
# 2. **Track B with fusion.** DINOv2 ViT-S/14 bank of disease patches from the Track B training images; the closed and draem2
#    Track B models (3 seeds each) are scored with energy and fusion guards on the Tuta tomato and soybean pest photos.
# 3. **Severity guard table** for Track A, from notebook 09's per-split results.
# 4. **Fig. 1 maps:** original leaf-miner draem2 seed 0, unknown (leaf-miner) test leaves.
#
# **Settings:** GPU T4 x2, Internet ON. Inputs: outputs of `p4_00_data_setup`, `p4_03_g2b`, `p4_05_trackB`, `p4_09_final`. About 1.5 h.

# %%
import os, json, glob, time, subprocess, pickle, sys
import numpy as np, pandas as pd, cv2
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
import torch
CFG = dict(input_root=os.environ.get('P4_INPUT', '/kaggle/input'), work=os.environ.get('P4_WORK', '/kaggle/working'),
           sizeA=(int(os.environ.get('P4_W', 1024)), int(os.environ.get('P4_H', 512))),
           sizeB=(int(os.environ.get('P4_BW', 512)), int(os.environ.get('P4_BH', 384))),
           ft_epochs=int(os.environ.get('P4_FT_EPOCHS', 12)), ft_lr=float(os.environ.get('P4_FT_LR', 1e-4)), seeds=[0, 1, 2],
           dino='vit_small_patch14_dinov2.lvd142m', max_photos=int(os.environ.get('P4_MAXPHOTOS', 0)), dump=8)
OUT = os.path.join(CFG['work'], 'p4-out-final2'); os.makedirs(OUT, exist_ok=True)
CACHE_ROOT = os.environ.get('P4_CACHE', '/kaggle/temp')
TRAIN, EVAL, EVALB = (os.path.join(CFG['work'], f) for f in ('p4_02_train.py', 'p4_06_eval.py', 'p4_11_evalB.py'))
IN = CFG['input_root']

def find_root():
    for p in glob.glob(os.path.join(IN, '**', 'meta', 'report.json'), recursive=True):
        r = os.path.dirname(os.path.dirname(p))
        if os.path.isdir(os.path.join(r, 'bracol', 'img')) and os.path.isdir(os.path.join(r, 'trackB')): return r
    raise FileNotFoundError('p4-data not found: add the output of p4_00_data_setup')
def need(pattern, what):
    hits = sorted(glob.glob(os.path.join(IN, '**', pattern), recursive=True))
    if not hits: raise FileNotFoundError(f'{pattern} not found: add the output of {what}')
    return hits
ROOT = find_root()
A_RUNS = {int(p.split('_s')[-1].split('/')[0]): os.path.dirname(p) for p in need('draem2_s*/best.pt', 'p4_03_g2b') if 'p4-out-g2b' in p}
B_RUNS = {os.path.basename(os.path.dirname(p)): os.path.dirname(p) for p in need('best.pt', 'p4_05_trackB') if 'p4-out-trackB' in p}
B_RUNS = {k: v for k, v in B_RUNS.items() if k.rsplit('_s', 1)[0] in ('closed', 'draem2')}
NB09 = os.path.dirname(need('per_split.csv', 'p4_09_final')[0])
assert sorted(A_RUNS) == CFG['seeds'], A_RUNS
assert len(B_RUNS) == 6, sorted(B_RUNS)
NGPU = max(1, torch.cuda.device_count())
print('data:', ROOT, '| GPUs:', NGPU, '| nb09:', NB09); print('A runs', A_RUNS); print('B runs', sorted(B_RUNS))

# %%
WA, HA = CFG['sizeA']; WB, HB = CFG['sizeB']
def cache_A(hold='miner'):
    cache = os.path.join(CACHE_ROOT, 'p4-cache-' + hold); os.makedirs(cache, exist_ok=True)
    if os.path.exists(os.path.join(cache, 'cache.json')): return cache
    split = pd.read_csv(os.path.join(ROOT, 'splits', f'A_{hold}.csv')); ids = split[split.level == 'pixel'].id.tolist()
    img = np.lib.format.open_memmap(os.path.join(cache, 'img.npy'), 'w+', np.uint8, (len(ids), HA, WA, 3))
    raw = np.lib.format.open_memmap(os.path.join(cache, 'raw.npy'), 'w+', np.uint8, (len(ids), HA, WA))
    def one(k):
        i = ids[k]
        img[k] = np.asarray(Image.open(os.path.join(ROOT, 'bracol', 'img', f'{i}.jpg')).convert('RGB').resize((WA, HA), Image.BILINEAR))
        raw[k] = np.asarray(Image.open(os.path.join(ROOT, 'bracol', 'mask', f'{i}.png')).resize((WA, HA), Image.NEAREST))
    list(ThreadPoolExecutor(8).map(one, range(len(ids)))); img.flush(); raw.flush()
    json.dump(dict(ids=ids, h=HA, w=WA), open(os.path.join(cache, 'cache.json'), 'w')); return cache
def veg_mask(x):
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    v = ((2 * g - r - b) > 0.05).astype(np.uint8)
    return cv2.morphologyEx(v, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)).astype(bool)
def cache_B():
    cache = os.path.join(CACHE_ROOT, 'p4-cache-B'); os.makedirs(cache, exist_ok=True)
    if os.path.exists(os.path.join(cache, 'cache.json')): return cache
    ids = pd.read_csv(os.path.join(ROOT, 'splits', 'B_train.csv')).key.tolist()
    img = np.lib.format.open_memmap(os.path.join(cache, 'img.npy'), 'w+', np.uint8, (len(ids), HB, WB, 3))
    raw = np.lib.format.open_memmap(os.path.join(cache, 'raw.npy'), 'w+', np.uint8, (len(ids), HB, WB))
    def one(k):
        i = ids[k]
        im = Image.open(os.path.join(ROOT, 'trackB', 'train', 'img', f'{i}.jpg')).convert('RGB')
        mk = Image.open(os.path.join(ROOT, 'trackB', 'train', 'mask', f'{i}.png'))
        if im.size[1] > im.size[0]: im, mk = im.transpose(Image.Transpose.ROTATE_90), mk.transpose(Image.Transpose.ROTATE_90)
        x = np.asarray(im.resize((WB, HB), Image.BILINEAR)); m = np.asarray(mk.resize((WB, HB), Image.NEAREST)) > 0
        r_ = np.zeros((HB, WB), np.uint8); r_[veg_mask(x.astype(np.float32) / 255.0)] = 1; r_[m] = 2
        img[k] = x; raw[k] = r_
    list(ThreadPoolExecutor(8).map(one, range(len(ids)))); img.flush(); raw.flush()
    json.dump(dict(ids=ids, h=HB, w=WB), open(os.path.join(cache, 'cache.json'), 'w')); return cache
CA, CB = cache_A(), cache_B()
print('caches ready')

# %%
#WRITEFILE p4_02_train.py

# %%
#WRITEFILE p4_06_eval.py

# %%
#WRITEFILE p4_11_evalB.py

# %% [markdown]
# ## 1. Jobs, two at a time (one per GPU)

# %%
def queue_run(jobs):
    """jobs: (name, cmd, done_file, extra_env)"""
    t0 = time.time(); q = [j for j in jobs if not os.path.exists(j[2])]; running = {}
    while q or running:
        for g in range(NGPU):
            if g not in running and q:
                name, cmd, done, env = q.pop(0); log = open(os.path.join(OUT, f'log_{name}.txt'), 'w')
                running[g] = (name, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env={**os.environ, 'CUDA_VISIBLE_DEVICES': str(g), **env}), time.time())
                print(f'start {name} on GPU {g} [{(time.time() - t0) / 60:.0f} min]', flush=True)
        for g, (name, p, ts) in list(running.items()):
            if p.poll() is not None:
                print(f'end   {name} code {p.returncode} in {(time.time() - ts) / 60:.1f} min', flush=True)
                if p.returncode != 0: print(open(os.path.join(OUT, f'log_{name}.txt')).read()[-3000:]); raise SystemExit('job failed: ' + name)
                del running[g]
        time.sleep(5)
EVA = os.path.join(OUT, 'evalA'); EVB = os.path.join(OUT, 'evalB'); FT = os.path.join(OUT, 'ft')
for d in (EVA, EVB, FT): os.makedirs(d, exist_ok=True)
def evalA(name, run, env):
    return (f'evalA_{name}', [sys.executable, EVAL, '--root', ROOT, '--cache', CA, '--out', EVA, '--hold', 'miner', '--name', name,
            '--encoder', 'fastvit_t8', '--dino', CFG['dino'], '--k', '3', '--runs', run], os.path.join(EVA, f'{name}.pkl'), env)
QG = {'P4_QUICKGELU': '1'}
jobs = []
for s in CFG['seeds']:
    d = os.path.join(FT, f'draem2qg_s{s}'); os.makedirs(d, exist_ok=True)
    jobs.append((f'ft_s{s}', [sys.executable, TRAIN, '--root', ROOT, '--cache', CA, '--out', d, '--hold', 'miner', '--method', 'draem',
                 '--seed', str(s), '--epochs', str(CFG['ft_epochs']), '--lr', str(CFG['ft_lr']), '--pretrained', '0',
                 '--syn_p', '1.0', '--lam', '1.0'], os.path.join(d, 'history.csv'), {**QG, 'P4_INIT': os.path.join(A_RUNS[s], 'best.pt')}))
for rec in ('closed', 'draem2'):
    runs = [B_RUNS[f'{rec}_s{s}'] for s in CFG['seeds']]
    jobs.append((f'evalB_{rec}', [sys.executable, EVALB, '--root', ROOT, '--cache', CB, '--out', EVB, '--name', rec, '--dino', CFG['dino'],
                 '--max_photos', str(CFG['max_photos']), '--runs', *runs], os.path.join(EVB, f'{rec}.csv'), {}))
for s in CFG['seeds']: jobs.append(evalA(f'qgnoft_s{s}', A_RUNS[s], QG))
jobs.append(evalA('orig_s0_dump', A_RUNS[0], {'P4_DUMP': str(CFG['dump'])}))
queue_run(jobs)
queue_run([evalA(f'qgft_s{s}', os.path.join(FT, f'draem2qg_s{s}'), QG) for s in CFG['seeds']])
print(sorted(os.listdir(EVA)), sorted(os.listdir(EVB)))

# %% [markdown]
# ## 2. QuickGELU: original (notebook 09) vs swapped without fine-tune vs fine-tuned. Leaf-miner split, draem2, 3 seeds.

# %%
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
def fpr95(y, s): f, t, _ = roc_curve(y, s); return float(f[np.searchsorted(t, 0.95)])
cat = lambda recs, key: np.concatenate([r[key] for r in recs])
def metrics(e):
    conf = sum(r['conf'] for r in e['test_known']); iou = np.diag(conf) / np.maximum(1, conf.sum(0) + conf.sum(1) - np.diag(conf))
    out = dict(known_mIoU=float(iou[2:].mean()))
    for s in ('energy', 'fusion'):
        key = f'rg_{s}'; U, K, V = cat(e['test_unk'], key), cat(e['test_known'], key), cat(e['val'], key)
        y = np.r_[np.ones(len(U)), np.zeros(len(K))]; z = np.r_[U, K]; t = np.quantile(V, 0.95); dis_u = cat(e['test_unk'], 'sym_pred_dis')
        out.update({f'{s}_auprc': average_precision_score(y, z), f'{s}_auroc': roc_auc_score(y, z), f'{s}_fpr95': fpr95(y, z),
                    f'{s}_unk_called_guard': float((dis_u & (U <= t)).mean())})
    return out
rows = []
for tag in ('qgnoft', 'qgft'):
    for s in CFG['seeds']:
        rows.append(dict(version=tag, seed=s, **metrics(pickle.load(open(os.path.join(EVA, f'{tag}_s{s}.pkl'), 'rb')))))
o = pickle.load(open(os.path.join(EVA, 'orig_s0_dump.pkl'), 'rb')); rows.append(dict(version='orig_rerun', seed=0, **metrics(o)))
nb = pd.read_csv(os.path.join(NB09, 'all_runs.csv'))
nb = nb[(nb.hold == 'miner') & (nb.recipe == 'fastvit-draem2') & (nb.variant == 'rg')]
for s in CFG['seeds']:
    r = dict(version='orig_nb09', seed=s)
    for sc in ('energy', 'fusion'):
        q = nb[(nb.seed == s) & (nb.score == sc)]
        if not len(q): continue
        q = q.iloc[0]
        r.update({'known_mIoU': q.known_mIoU, f'{sc}_auprc': q.auprc, f'{sc}_auroc': q.auroc, f'{sc}_fpr95': q.fpr95, f'{sc}_unk_called_guard': q.unk_called_guard})
    rows.append(r)
QGT = pd.DataFrame(rows); QGT.to_csv(os.path.join(OUT, 'quickgelu_runs.csv'), index=False)
pd.set_option('display.width', 250)
print(QGT.groupby('version').mean(numeric_only=True).drop(columns='seed').round(4).to_string())
for s in CFG['seeds']:
    h = pd.read_csv(os.path.join(FT, f'draem2qg_s{s}', 'history.csv')); print(f'ft s{s}: val lesion mIoU first {h.val_lesion_miou.iloc[0]:.3f} best {h.val_lesion_miou.max():.3f}')

# %% [markdown]
# ## 3. Severity guard (Track A, notebook 09): predicted disease as % of leaf area on unknown-stress test leaves (truth 0 % disease)

# %%
P9 = pd.read_csv(os.path.join(NB09, 'per_split.csv'))
sel = [('fastvit-closed', 'energy', 'px', 'plain model'), ('fastvit-draem2', 'energy', 'rg', 'synthesis + energy guard'),
       ('fastvit-draem2', 'fusion', 'rg', 'synthesis + fusion guard'), ('convnext-closed', 'energy', 'px', 'plain model (ConvNeXt)'),
       ('convnext-draem2', 'fusion', 'rg', 'synthesis + fusion guard (ConvNeXt)')]
rows = []
for rec, sc, v, lab in sel:
    for hold in ('miner', 'rust', 'phoma'):
        q = P9[(P9.hold == hold) & (P9.recipe == rec) & (P9.score == sc) & (P9.variant == v)]
        if not len(q): print('missing in nb09:', hold, rec, sc, v); continue
        q = q.iloc[0]
        rows.append(dict(model=lab, hold=hold, unk_sev_raw=q.unk_leaf_sev_raw * 100, unk_sev_guard=q.unk_leaf_sev_guard * 100,
                         unk_true_symptom_area=q.unk_leaf_true_sev * 100, known_sev_mae_guard=q.known_sev_mae_guard * 100,
                         unk_called_guard=q.unk_called_guard * 100))
SEV = pd.DataFrame(rows); SEV.to_csv(os.path.join(OUT, 'severity_trackA.csv'), index=False)
print(SEV.round(2).to_string())
print(SEV.groupby('model', sort=False).mean(numeric_only=True).round(2).to_string())

# %% [markdown]
# ## 4. Track B with fusion: predicted disease (% of leaf area) on pest-only photos, and pest minus healthy of the same crop

# %%
B = pd.concat([pd.read_csv(os.path.join(EVB, f'{r}.csv')) for r in ('closed', 'draem2')]); B['recipe'] = B.run.str.rsplit('_s', n=1).str[0]
B.to_csv(os.path.join(OUT, 'trackB_fusion_all.csv'), index=False)
TB = B.groupby(['set', 'label', 'recipe'])[['sev_raw', 'sev_energy_rg', 'sev_fusion_rg', 'true_sev']].mean() * 100
TB.to_csv(os.path.join(OUT, 'trackB_fusion_means.csv')); print(TB.round(2).to_string())
rows = []
for st in ('tuta', 'soy'):
    labs = sorted(B[B.set == st].label.unique()); healthy = [l for l in labs if 'health' in l.lower()]
    if not healthy: continue
    for lab in [l for l in labs if l not in healthy]:
        for rec in ('closed', 'draem2'):
            for run in sorted(B[(B.recipe == rec)].run.unique()):
                h = B[(B.set == st) & (B.label == healthy[0]) & (B.run == run)]; p = B[(B.set == st) & (B.label == lab) & (B.run == run)]
                rows.append(dict(set=st, pest=lab, recipe=rec, run=run, **{c: (p[c].mean() - h[c].mean()) * 100 for c in ('sev_raw', 'sev_energy_rg', 'sev_fusion_rg')}))
PX = pd.DataFrame(rows); PX.to_csv(os.path.join(OUT, 'trackB_fusion_pest_excess.csv'), index=False)
print('\npest minus healthy (percentage points), mean and sd over 3 seeds:')
print(PX.groupby(['set', 'pest', 'recipe'])[['sev_raw', 'sev_energy_rg', 'sev_fusion_rg']].agg(['mean', 'std']).round(2).to_string())
for r in ('closed', 'draem2'):
    j = json.load(open(os.path.join(EVB, f'{r}.json'))); print(r, 'known-test disease IoU', {k: round(v, 3) for k, v in j['disease_iou'].items()})

# %% [markdown]
# ## 5. Fig. 1: leaf-miner (unknown) test leaves, original draem2 seed 0

# %%
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
def pool(score, dis):
    n, lab = cv2.connectedComponents(dis.astype(np.uint8), connectivity=8); out = score.copy()
    if n > 1:
        s = np.bincount(lab.ravel(), weights=score.ravel(), minlength=n) / np.maximum(1, np.bincount(lab.ravel(), minlength=n)); out[dis] = s[lab[dis]]
    return out
TH = {s: float(np.quantile(cat(o['val'], f'rg_{s}'), 0.95)) for s in ('energy', 'fusion')}
D = sorted(o['dump'], key=lambda d: -(d['raw'] == 2).sum())[:3]
fig, ax = plt.subplots(len(D), 5, figsize=(17, 2.0 * len(D) + 0.4))
titles = ['Leaf (leaf-miner damage)', 'Plain output: disease', 'Lesion novelty (fused score)', 'Energy guard', 'Fusion guard (ours)']
for r, d in enumerate(D):
    img = d['img']; raw = d['raw']; dis = d['pr'] >= 2; fu = d['fusion'].astype(np.float64); en = d['energy'].astype(np.float64)
    ke = dis & (pool(en, dis) <= TH['energy']); kf = dis & (pool(fu, dis) <= TH['fusion'])
    def over(mask, col):
        x = img.astype(np.float64) / 255.0; c = np.array(col, np.float64); x[mask] = 0.45 * x[mask] + 0.55 * c; return x
    ax[r, 0].imshow(img); ax[r, 0].contour(raw == 2, [0.5], colors='yellow', linewidths=0.6)
    ax[r, 1].imshow(over(dis, (0.85, 0.1, 0.1)))
    fv = np.where(raw >= 1, fu, np.nan).astype(np.float64); ax[r, 2].imshow(img); ax[r, 2].imshow(fv, cmap='magma', alpha=0.75, vmin=np.nanpercentile(fv, 2), vmax=np.nanpercentile(fv, 98))
    for c, k in ((3, ke), (4, kf)):
        x = over(k, (0.85, 0.1, 0.1)); rej = dis & ~k; x[rej] = 0.45 * x[rej] + 0.55 * np.array([0.1, 0.45, 0.95], np.float64); ax[r, c].imshow(x)
    sev = lambda m: 100 * m.sum() / max(1, (raw >= 1).sum())
    ax[r, 1].set_xlabel(f'{sev(dis):.1f}% of leaf called disease', fontsize=8); ax[r, 3].set_xlabel(f'{sev(ke):.1f}% kept as disease', fontsize=8)
    ax[r, 4].set_xlabel(f'{sev(kf):.1f}% kept as disease', fontsize=8)
for c, t in enumerate(titles): ax[0, c].set_title(t, fontsize=10)
for a in ax.ravel(): a.set_xticks([]); a.set_yticks([])
fig.text(0.5, 0.005, 'Yellow outline: leaf-miner damage (truth: 0 % disease). Red: called disease. Blue: rejected as unknown damage. '
         'Guards keep 95 % of real lesion pixels on validation leaves.', ha='center', fontsize=8)
plt.tight_layout(rect=(0, 0.03, 1, 1)); plt.savefig(os.path.join(OUT, 'fig1_examples.png'), dpi=200); plt.savefig(os.path.join(OUT, 'fig1_examples.pdf')); plt.close()
json.dump(dict(thresholds=TH, ids=[d['id'] for d in D]), open(os.path.join(OUT, 'fig1_meta.json'), 'w'))
print('fig1 leaves', [d['id'] for d in D], TH)
print(sorted(os.listdir(OUT)))
