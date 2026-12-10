# %% [markdown]
# # Paper 4 - notebook 09: final scoring with DINOv2 ViT-S/14 (the default after the ablation), both architectures
# Re-scores every closed and draem2 checkpoint (FastViT-T8 from notebooks 02-04, ConvNeXt-T from notebook 08; 3 splits x 3 seeds)
# with energy, knn and fusion, pixel and region-pooled, using ViT-S/14 (k = 3). These are the numbers for the paper's main table.
#
# **Settings:** GPU T4 x2, Internet ON. Inputs: outputs of `p4_00_data_setup`, `p4_02_g2`, `p4_03_g2b`, `p4_04_splits`, `p4_08_convnext`. About 1 h.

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
    recipes=['closed', 'draem2'], dino='vit_small_patch14_dinov2.lvd142m', encoders=dict(fastvit='fastvit_t8', convnext=os.environ.get('P4_CONVNEXT_ENC', 'convnext_tiny')),
)
OUT = os.path.join(CFG['work'], 'p4-out-final'); os.makedirs(OUT, exist_ok=True)
CACHE_ROOT = os.environ.get('P4_CACHE', '/kaggle/temp')
EVAL = os.path.join(CFG['work'], 'p4_06_eval.py')

def find_root():
    for p in glob.glob(os.path.join(CFG['input_root'], '**', 'meta', 'report.json'), recursive=True):
        r = os.path.dirname(os.path.dirname(p))
        if os.path.isdir(os.path.join(r, 'bracol', 'img')): return r
    raise FileNotFoundError('p4-data not found: Add Input -> Your Work -> Notebooks -> p4_00_data_setup (its output).')
def find_runs():
    """arch -> hold -> recipe -> seed -> run dir"""
    runs = {}
    for p in glob.glob(os.path.join(CFG['input_root'], '**', 'best.pt'), recursive=True):
        d = os.path.dirname(p); name = os.path.basename(d); parent = os.path.basename(os.path.dirname(d))
        if '_s' not in name: continue
        rec, seed = name.rsplit('_s', 1)
        arch = 'convnext' if 'p4-out-convnext' in p else 'fastvit'
        if arch == 'convnext': hold = parent if parent in ('miner', 'rust', 'phoma') else None
        else: hold = parent if parent in ('rust', 'phoma') else 'miner' if parent in ('p4-out-g2', 'p4-out-g2b') else None
        if hold and rec in CFG['recipes']: runs.setdefault(arch, {}).setdefault(hold, {}).setdefault(rec, {})[int(seed)] = d
    for a in CFG['encoders']:
        for h in CFG['holds']:
            for r in CFG['recipes']:
                if len(runs.get(a, {}).get(h, {}).get(r, {})) < len(CFG['seeds']):
                    raise FileNotFoundError(f'checkpoints missing for {a}/{h}/{r}: add the outputs of p4_02_g2, p4_03_g2b, p4_04_splits and p4_08_convnext')
    return runs
ROOT = find_root(); RUNS = find_runs()
NGPU = max(1, torch.cuda.device_count())
print('data:', ROOT, '| GPUs:', NGPU); print({a: {h: {r: sorted(v) for r, v in d.items()} for h, d in x.items()} for a, x in RUNS.items()})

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
# ## 1. Re-score 36 checkpoints (2 architectures x 3 splits x 2 recipes x 3 seeds), two at a time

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
for hold in CFG['holds']:
    ev = os.path.join(OUT, hold); os.makedirs(ev, exist_ok=True); EVDIR[hold] = ev
    for arch, enc in CFG['encoders'].items():
        for rec in CFG['recipes']:
            for s in CFG['seeds']:
                k = f'{arch}-{rec}_s{s}'
                EVJ.append((f'eval_{hold}_{k}', [sys.executable, EVAL, '--root', ROOT, '--cache', CACHES[hold], '--out', ev, '--hold', hold,
                            '--name', k, '--encoder', enc, '--dino', CFG['dino'], '--k', '3', '--runs', RUNS[arch][hold][rec][s]],
                            os.path.join(ev, f'{k}.pkl')))
queue_run(EVJ)

# %% [markdown]
# ## 2. Results per held-out stress and pooled over all three

# %%
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
def fpr95(y, s): f, t, _ = roc_curve(y, s); return float(f[np.searchsorted(t, 0.95)])
cat = lambda recs, key: np.concatenate([r[key] for r in recs])
KEEP = ['fastvit-closed', 'fastvit-draem2', 'convnext-closed', 'convnext-draem2']
E, rows = {}, []
for hold, ev in EVDIR.items():
    for f in sorted(glob.glob(os.path.join(ev, '*.pkl'))):
        k = os.path.basename(f)[:-4]; rec, seed = k.rsplit('_s', 1)
        if rec not in KEEP: continue
        e = pickle.load(open(f, 'rb')); E[(hold, k)] = e
        scores = ['energy', 'knn', 'fusion']
        conf = sum(r['conf'] for r in e['test_known']); iou = np.diag(conf) / np.maximum(1, conf.sum(0) + conf.sum(1) - np.diag(conf))
        for s in scores:
            for v in ('px', 'rg'):
                key = f'{v}_{s}'; U, K, V = cat(e['test_unk'], key), cat(e['test_known'], key), cat(e['val'], key)
                y = np.r_[np.ones(len(U)), np.zeros(len(K))]; z = np.r_[U, K]; t = np.quantile(V, 0.95)
                dis_u = cat(e['test_unk'], 'sym_pred_dis'); dk = f'dis{"rg" if v == "rg" else ""}_{s}'
                r = dict(hold=hold, recipe=rec, seed=int(seed), score=s, variant=v, auprc=average_precision_score(y, z),
                         auroc=roc_auc_score(y, z), fpr95=fpr95(y, z), pos_rate=len(U) / len(y), known_mIoU=float(iou[2:].mean()),
                         unk_called=float(dis_u.mean()), unk_called_guard=float((dis_u & (U <= t)).mean()),
                         unk_leaf_sev_raw=float(np.mean([len(x[f'dis_{s}']) / max(1, x['pred_leaf']) for x in e['test_unk']])),
                         unk_leaf_sev_guard=float(np.mean([(x[dk] <= t).sum() / max(1, x['pred_leaf']) for x in e['test_unk']])),
                         unk_leaf_true_sev=float(np.mean([x['sym_px'] / max(1, x['leaf_px']) for x in e['test_unk']])),
                         known_sev_mae_guard=float(np.mean([abs((x[dk] <= t).sum() / max(1, x['pred_leaf']) - x['sym_px'] / max(1, x['leaf_px'])) for x in e['test_known']])))
                if s == 'energy' and v == 'rg':
                    ru = [g['score'] for x in e['test_unk'] for g in x['regions'] if g['sym_frac'] > 0.5]
                    rk = [g['score'] for x in e['test_known'] for g in x['regions'] if g['sym_frac'] > 0.5]
                    if ru and rk: r['region_auprc'] = average_precision_score(np.r_[np.ones(len(ru)), np.zeros(len(rk))], np.r_[ru, rk])
                rows.append(r)
R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, 'all_runs.csv'), index=False)
cols = ['auprc', 'auroc', 'fpr95', 'known_mIoU', 'unk_called', 'unk_called_guard', 'unk_leaf_sev_raw', 'unk_leaf_sev_guard', 'unk_leaf_true_sev', 'known_sev_mae_guard', 'region_auprc', 'pos_rate']
per = R.groupby(['hold', 'recipe', 'score', 'variant'])[cols].mean(); per.to_csv(os.path.join(OUT, 'per_split.csv'))
pooled = per.groupby(['recipe', 'score', 'variant'])[cols].mean().sort_values('auprc', ascending=False); pooled.to_csv(os.path.join(OUT, 'pooled.csv'))
pd.set_option('display.width', 260)
for hold in EVDIR:
    print(f'\n=== unknown = {hold} ==='); print(per.loc[hold].sort_values('auprc', ascending=False)[cols[:8]].round(3).to_string())
print('\n=== mean over the three held-out stresses ==='); print(pooled[cols[:8]].round(3).to_string())

# %% [markdown]
# ## 3. Paired bootstrap per split
# - **primary**: draem2 fusion region vs draem2 energy region
# - knn alone (draem2, region) vs draem2 energy region
# - closed fusion region vs closed energy pixel (the gain available with no synthesis training at all)

# %%
def entry(hold, rec, s, v):
    out = []
    for (h, k), e in E.items():
        if h == hold and k.rsplit('_s', 1)[0] == rec:
            key = f'{v}_{s}'
            out.append(({x['id']: x[key][:1000] for x in e['test_unk']}, {x['id']: x[key][:1000] for x in e['test_known']}))
    return out
def auprc(ent, bu, bk):
    v = []
    for u, kn in ent:
        a = np.concatenate([u[i] for i in bu]); b = np.concatenate([kn[i] for i in bk])
        v.append(average_precision_score(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a, b]))
    return float(np.mean(v))
def boot(hold, A_, B_, n=300):
    uids, kids = list(A_[0][0]), list(A_[0][1]); d0 = auprc(A_, uids, kids) - auprc(B_, uids, kids)
    rng = np.random.RandomState(0); d = []
    for _ in range(n):
        bu = list(rng.choice(uids, len(uids))); bk = list(rng.choice(kids, len(kids))); d.append(auprc(A_, bu, bk) - auprc(B_, bu, bk))
    return dict(diff=round(d0, 4), ci95=[round(float(np.quantile(d, 0.025)), 4), round(float(np.quantile(d, 0.975)), 4)])
claims = {}
for hold in EVDIR:
    for arch in CFG['encoders']:
        claims[f'{hold}/{arch}'] = dict(
            primary_fusion_vs_energy=boot(hold, entry(hold, f'{arch}-draem2', 'fusion', 'rg'), entry(hold, f'{arch}-draem2', 'energy', 'rg')),
            knn_vs_energy=boot(hold, entry(hold, f'{arch}-draem2', 'knn', 'rg'), entry(hold, f'{arch}-draem2', 'energy', 'rg')),
            closed_fusion_rg_vs_closed_energy_px=boot(hold, entry(hold, f'{arch}-closed', 'fusion', 'rg'), entry(hold, f'{arch}-closed', 'energy', 'px')))
json.dump(claims, open(os.path.join(OUT, 'claims.json'), 'w'), indent=1); print(json.dumps(claims, indent=1))

# %%
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sel = [('fastvit-closed', 'energy', 'px'), ('fastvit-draem2', 'energy', 'rg'), ('fastvit-draem2', 'fusion', 'rg'), ('convnext-closed', 'energy', 'px'), ('convnext-draem2', 'energy', 'rg'), ('convnext-draem2', 'fusion', 'rg')]
fig, ax = plt.subplots(1, 2, figsize=(14, 4)); w = 0.13
for j, key in enumerate(sel):
    vals = [per.loc[(h,) + key].auprc - per.loc[(h,) + key].pos_rate if (h,) + key in per.index else np.nan for h in EVDIR]
    ax[0].bar(np.arange(len(EVDIR)) + j * w, vals, w, label='/'.join(key))
    vals = [per.loc[(h,) + key].unk_called_guard if (h,) + key in per.index else np.nan for h in EVDIR]
    ax[1].bar(np.arange(len(EVDIR)) + j * w, vals, w)
for a, t in zip(ax, ['AUPRC above chance (AUPRC - positive rate)', 'unknown-stress pixels still called disease after guard']):
    a.set_xticks(np.arange(len(EVDIR)) + 2.5 * w); a.set_xticklabels([f'unknown = {h}' for h in EVDIR]); a.set_title(t, fontsize=10)
ax[0].legend(fontsize=7); plt.tight_layout(); plt.savefig(os.path.join(OUT, 'final_summary.png'), dpi=80); plt.close()
print(sorted(os.listdir(OUT)))
