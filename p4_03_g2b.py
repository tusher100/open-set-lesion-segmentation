# %% [markdown]
# # Paper 4 - notebook 03: second attempt at G2 (stronger synthesis + region pooling)
# Notebook 02 failed G2: PDOS (AUPRC 0.874) lost to DRAEM-style synthesis (0.894) and the 3-seed closed ensemble (0.892).
# This notebook tries the two changes most likely to help, with the rivals given the same changes so the test stays fair:
#
# 1. **Stronger training** (loss weight 1.0 instead of 0.2, synthetic damage on every photo instead of half):
#    `pdos2`, `draem2`, and `mix2` (each photo gets PDOS or DRAEM damage, 50/50), 3 seeds each.
# 2. **Region pooling** at test time: every pixel of a predicted lesion region gets the region's mean score.
#    Applied to every recipe and score, including the notebook-02 runs (their checkpoints are an input here).
#
# **Rule fixed before seeing results:** our family = {pdos, pdos2, mix2}; rivals = {closed with MSP/entropy/energy,
# 3-seed closed ensemble, draem, draem2}; each entry uses its better variant (pixel or region-pooled).
# G2 passes if our best has higher mean pixel AUPRC than the best rival, the leaf-bootstrap 95% CI of the gap is above 0,
# and its known lesion mIoU is no more than 1 point below the closed baseline.
# Picking the best of three variants on the test split is a mild selection effect; the paper reports all of them.
#
# **Settings:** GPU T4 x2, Internet ON. Inputs: outputs of `p4_00_data_setup` and `p4_02_g2`. About 2.5 h.

# %%
import os, json, glob, time, subprocess, pickle, sys
import numpy as np, pandas as pd
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
import torch

CFG = dict(
    input_root=os.environ.get('P4_INPUT', '/kaggle/input'), work=os.environ.get('P4_WORK', '/kaggle/working'),
    hold='miner', size=(int(os.environ.get('P4_W', 1024)), int(os.environ.get('P4_H', 512))),
    epochs=int(os.environ.get('P4_EPOCHS', 60)), seeds=[0, 1, 2], pretrained=os.environ.get('P4_PRETRAINED', '1'),
    new=dict(pdos2=('pdos', 1.0, 1.0), mix2=('mix', 1.0, 1.0), draem2=('draem', 1.0, 1.0)),   # name: (method, lam, syn_p)
)
OUT = os.path.join(CFG['work'], 'p4-out-g2b'); os.makedirs(OUT, exist_ok=True)
CACHE = os.environ.get('P4_CACHE', '/kaggle/temp/p4-cache-' + CFG['hold'])
TRAIN = os.path.join(CFG['work'], 'p4_02_train.py'); EVAL = os.path.join(CFG['work'], 'p4_03_eval.py')

def find_root():
    for p in glob.glob(os.path.join(CFG['input_root'], '**', 'meta', 'report.json'), recursive=True):
        r = os.path.dirname(os.path.dirname(p))
        if os.path.isdir(os.path.join(r, 'bracol', 'img')): return r
    raise FileNotFoundError('p4-data not found: Add Input -> Your Work -> Notebooks -> p4_00_data_setup (its output).')
def find_g2():
    for p in glob.glob(os.path.join(CFG['input_root'], '**', 'closed_s0', 'best.pt'), recursive=True):
        if 'p4-out-g2b' not in p: return os.path.dirname(os.path.dirname(p))
    raise FileNotFoundError('notebook-02 runs not found: Add Input -> Your Work -> Notebooks -> p4_02_g2 (its output).')
ROOT, G2 = find_root(), find_g2()
NGPU = max(1, torch.cuda.device_count())
print('data:', ROOT, '| notebook-02 runs:', G2, '| GPUs:', NGPU)

# %%
split = pd.read_csv(os.path.join(ROOT, 'splits', f'A_{CFG["hold"]}.csv'))
ids = split[split.level == 'pixel'].id.tolist(); W, H = CFG['size']
os.makedirs(CACHE, exist_ok=True)
if not os.path.exists(os.path.join(CACHE, 'cache.json')):
    img = np.lib.format.open_memmap(os.path.join(CACHE, 'img.npy'), 'w+', np.uint8, (len(ids), H, W, 3))
    raw = np.lib.format.open_memmap(os.path.join(CACHE, 'raw.npy'), 'w+', np.uint8, (len(ids), H, W))
    def one(k):
        i = ids[k]
        img[k] = np.asarray(Image.open(os.path.join(ROOT, 'bracol', 'img', f'{i}.jpg')).convert('RGB').resize((W, H), Image.BILINEAR))
        raw[k] = np.asarray(Image.open(os.path.join(ROOT, 'bracol', 'mask', f'{i}.png')).resize((W, H), Image.NEAREST))
    list(ThreadPoolExecutor(8).map(one, range(len(ids)))); img.flush(); raw.flush()
    json.dump(dict(ids=ids, h=H, w=W), open(os.path.join(CACHE, 'cache.json'), 'w'))
print('cache ready')

# %%
#WRITEFILE p4_02_train.py

# %%
#WRITEFILE p4_03_eval.py

# %% [markdown]
# ## 1. Train the 9 new runs, then evaluate all 19 entries (18 runs + the closed ensemble), two at a time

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

train_jobs = []
for s in CFG['seeds']:
    for name, (m, lam, sp) in CFG['new'].items():
        d = os.path.join(OUT, f'{name}_s{s}'); os.makedirs(d, exist_ok=True)
        train_jobs.append((f'{name}_s{s}', [sys.executable, TRAIN, '--root', ROOT, '--cache', CACHE, '--out', d, '--hold', CFG['hold'],
                           '--method', m, '--seed', str(s), '--epochs', str(CFG['epochs']), '--lam', str(lam), '--syn_p', str(sp),
                           '--pretrained', CFG['pretrained'], '--workers', '2'], os.path.join(d, 'dump.pkl')))
queue_run(train_jobs)

RUNS = {}
for m in ['closed', 'draem', 'pdos']:
    for s in CFG['seeds']: RUNS[f'{m}_s{s}'] = [os.path.join(G2, f'{m}_s{s}')]
for name in CFG['new']:
    for s in CFG['seeds']: RUNS[f'{name}_s{s}'] = [os.path.join(OUT, f'{name}_s{s}')]
RUNS['ensemble_s-1'] = [os.path.join(G2, f'closed_s{s}') for s in CFG['seeds']]
EV = os.path.join(OUT, 'eval'); os.makedirs(EV, exist_ok=True)
queue_run([(f'eval_{k}', [sys.executable, EVAL, '--root', ROOT, '--cache', CACHE, '--out', EV, '--hold', CFG['hold'],
            '--name', k, '--runs', *v], os.path.join(EV, f'{k}.pkl')) for k, v in RUNS.items()])

# %% [markdown]
# ## 2. Results: every recipe x score x (pixel / region-pooled)

# %%
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
def fpr95(y, s): f, t, _ = roc_curve(y, s); return float(f[np.searchsorted(t, 0.95)])
E = {k: pickle.load(open(os.path.join(EV, f'{k}.pkl'), 'rb')) for k in RUNS}
cat = lambda recs, key: np.concatenate([r[key] for r in recs])
rows = []
for k, e in E.items():
    rec, seed = k.rsplit('_s', 1); seed = int(seed)
    scores = ['energy', 'entropy', 'msp'] if rec in ('closed', 'ensemble') else ['energy']
    conf = sum(r['conf'] for r in e['test_known']); iou = np.diag(conf) / np.maximum(1, conf.sum(0) + conf.sum(1) - np.diag(conf))
    for s in scores:
        for v in ('px', 'rg'):
            key = f'{v}_{s}'; U, K, V = cat(e['test_unk'], key), cat(e['test_known'], key), cat(e['val'], key)
            y = np.r_[np.ones(len(U)), np.zeros(len(K))]; z = np.r_[U, K]
            t = np.quantile(V, 0.95)    # guard keeps 95% of validation known-lesion pixels
            dis_u = cat(e['test_unk'], 'sym_pred_dis')
            r = dict(recipe=rec, seed=seed, score=s, variant=v, auprc=average_precision_score(y, z), auroc=roc_auc_score(y, z), fpr95=fpr95(y, z),
                     known_mIoU=float(iou[2:].mean()), miner_called=float(dis_u.mean()), miner_called_guard=float((dis_u & (U <= t)).mean()),
                     miner_sev_raw=float(np.mean([len(x[f'dis_{s}']) / max(1, x['pred_leaf']) for x in e['test_unk']])),
                     miner_sev_guard=float(np.mean([(x[f'dis{"rg" if v == "rg" else ""}_{s}'] <= t).sum() / max(1, x['pred_leaf']) for x in e['test_unk']])),
                     known_sev_mae_guard=float(np.mean([abs((x[f'dis{"rg" if v == "rg" else ""}_{s}'] <= t).sum() / max(1, x['pred_leaf']) - x['sym_px'] / max(1, x['leaf_px'])) for x in e['test_known']])))
            if s == 'energy' and v == 'rg':   # region-level AUPRC: predicted regions mostly on miner vs mostly on known lesion
                ru = [g['score'] for x in e['test_unk'] for g in x['regions'] if g['sym_frac'] > 0.5]
                rk = [g['score'] for x in e['test_known'] for g in x['regions'] if g['sym_frac'] > 0.5]
                if ru and rk: r['region_auprc'] = average_precision_score(np.r_[np.ones(len(ru)), np.zeros(len(rk))], np.r_[ru, rk])
            rows.append(r)
R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, 'all_runs.csv'), index=False)
M = R.groupby(['recipe', 'score', 'variant']).mean(numeric_only=True).drop(columns='seed').sort_values('auprc', ascending=False)
M.to_csv(os.path.join(OUT, 'summary.csv'))
pd.set_option('display.width', 260); print(M.round(3).to_string())

# %% [markdown]
# ## 3. Gate G2 (rule fixed above) with a leaf-level paired bootstrap

# %%
OURS, RIVALS = ['pdos', 'pdos2', 'mix2'], ['closed', 'ensemble', 'draem', 'draem2']
M2 = M.reset_index()
best_ours = M2[M2.recipe.isin(OURS)].iloc[0]; best_rival = M2[M2.recipe.isin(RIVALS)].iloc[0]
def keys(row): return [k for k in E if k.rsplit('_s', 1)[0] == row.recipe]
def per_leaf(k, row, tag):
    key = f'{row.variant}_{row.score}'; return {x['id']: x[key][:1000] for x in E[k][tag]}
def entry(row): return [(per_leaf(k, row, 'test_unk'), per_leaf(k, row, 'test_known')) for k in keys(row)]
A_, B_ = entry(best_ours), entry(best_rival)
uids, kids = list(A_[0][0]), list(A_[0][1])
def auprc(ent, bu, bk):
    v = []
    for u, kn in ent:
        a = np.concatenate([u[i] for i in bu]); b = np.concatenate([kn[i] for i in bk])
        v.append(average_precision_score(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a, b]))
    return float(np.mean(v))
d0 = auprc(A_, uids, kids) - auprc(B_, uids, kids)
rng = np.random.RandomState(0); diffs = []
for b in range(300):
    bu = list(rng.choice(uids, len(uids))); bk = list(rng.choice(kids, len(kids)))
    diffs.append(auprc(A_, bu, bk) - auprc(B_, bu, bk))
ci = [float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))]
miou_closed = R[(R.recipe == 'closed')].known_mIoU.mean()
g2 = dict(best_ours=best_ours[['recipe', 'score', 'variant', 'auprc', 'known_mIoU', 'miner_called_guard']].to_dict(),
          best_rival=best_rival[['recipe', 'score', 'variant', 'auprc', 'miner_called_guard']].to_dict(),
          diff=round(d0, 4), ci95=[round(c, 4) for c in ci], known_mIoU_closed=round(float(miou_closed), 4))
g2['G2_pass'] = bool(ci[0] > 0 and best_ours.known_mIoU >= miou_closed - 0.01)
json.dump(g2, open(os.path.join(OUT, 'g2b.json'), 'w'), indent=1, default=float); print(json.dumps(g2, indent=1, default=float))
print('\nG2 PASS' if g2['G2_pass'] else '\nG2 FAIL (second attempt): go to the plan fallback (benchmark paper)')

# %%
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
top = M2[(M2.score == 'energy') | (M2.recipe.isin(['closed', 'ensemble']))].copy()
top['lab'] = top.recipe + '\n' + top.score + '/' + top.variant
top = top.sort_values('auprc', ascending=False).head(16)
fig, ax = plt.subplots(figsize=(14, 4))
ax.bar(range(len(top)), top.auprc, color=['C3' if r in OURS else 'C0' for r in top.recipe])
ax.set_xticks(range(len(top))); ax.set_xticklabels(top.lab, fontsize=7); ax.set_ylim(top.auprc.min() - 0.03, top.auprc.max() + 0.01)
ax.set_ylabel('pixel AUPRC, miner vs known lesion'); ax.set_title('red = plant-damage synthesis family, blue = rivals (mean of 3 seeds)')
plt.tight_layout(); plt.savefig(os.path.join(OUT, 'g2b_summary.png'), dpi=80); plt.close()
print(sorted(os.listdir(OUT)))
