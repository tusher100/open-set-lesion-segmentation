# %% [markdown]
# # Paper 4 - notebook 02: does plant-damage synthesis beat the alternatives? (gate G2)
# Leaf miner held out (same split as notebook 01). Three training recipes, three seeds each, run two at a time (one per T4):
# - **closed**: CE + Dice (the notebook-01 baseline); post-hoc MSP, max logit, entropy, energy and a 3-seed ensemble are scored on it
# - **draem**: DRAEM-style outliers (Perlin masks filled with augmented texture) + energy loss
# - **pdos**: plant-damage outlier synthesis (holes, chewed edges, serpentine mines, tears, bleached patches) + energy loss
#
# Energy loss = logistic loss on the negative energy of known pixels vs synthetic-outlier pixels (VOS-style), weight 0.2,
# synthesis on half the training photos. No real leaf-miner pixel is ever used for training or model selection.
#
# **G2 passes** if PDOS has higher mean pixel AUPRC (leaf-miner vs known-lesion pixels) than every post-hoc score and
# than DRAEM, with known lesion mIoU no more than 1 point below the closed baseline.
#
# **Settings:** GPU T4 x2, Internet ON (ImageNet weights). Input: output of `p4_00_data_setup`. About 2 h.

# %%
import os, json, glob, time, subprocess, pickle, sys, shutil
import numpy as np, pandas as pd
from PIL import Image
from concurrent.futures import ThreadPoolExecutor

CFG = dict(
    input_root=os.environ.get('P4_INPUT', '/kaggle/input'),
    work=os.environ.get('P4_WORK', '/kaggle/working'),
    hold='miner', size=(int(os.environ.get('P4_W', 1024)), int(os.environ.get('P4_H', 512))),
    epochs=int(os.environ.get('P4_EPOCHS', 60)), seeds=[0, 1, 2], methods=['closed', 'draem', 'pdos'],
    pretrained=os.environ.get('P4_PRETRAINED', '1'),
)
OUT = os.path.join(CFG['work'], 'p4-out-g2'); os.makedirs(OUT, exist_ok=True)
CACHE = os.environ.get('P4_CACHE', '/kaggle/temp/p4-cache-' + CFG['hold'])
TRAIN = os.path.join(CFG['work'], 'p4_02_train.py')

def find_root():
    for p in glob.glob(os.path.join(CFG['input_root'], '**', 'meta', 'report.json'), recursive=True):
        r = os.path.dirname(os.path.dirname(p))
        if os.path.isdir(os.path.join(r, 'bracol', 'img')):
            return r
    raise FileNotFoundError('p4-data not found: Add Input -> Your Work -> Notebooks -> p4_00_data_setup (its output).')
ROOT = find_root()
import torch
NGPU = max(1, torch.cuda.device_count())
print('data:', ROOT, '| GPUs:', NGPU, [torch.cuda.get_device_name(k) for k in range(torch.cuda.device_count())])

# %% [markdown]
# ## 1. Cache the masked leaves once (shared, read-only, by all runs)

# %%
split = pd.read_csv(os.path.join(ROOT, 'splits', f'A_{CFG["hold"]}.csv'))
ids = split[split.level == 'pixel'].id.tolist()
W, H = CFG['size']
os.makedirs(CACHE, exist_ok=True)
if not os.path.exists(os.path.join(CACHE, 'cache.json')):
    img = np.lib.format.open_memmap(os.path.join(CACHE, 'img.npy'), 'w+', np.uint8, (len(ids), H, W, 3))
    raw = np.lib.format.open_memmap(os.path.join(CACHE, 'raw.npy'), 'w+', np.uint8, (len(ids), H, W))
    def one(k):
        i = ids[k]
        img[k] = np.asarray(Image.open(os.path.join(ROOT, 'bracol', 'img', f'{i}.jpg')).convert('RGB').resize((W, H), Image.BILINEAR))
        raw[k] = np.asarray(Image.open(os.path.join(ROOT, 'bracol', 'mask', f'{i}.png')).resize((W, H), Image.NEAREST))
    t = time.time(); list(ThreadPoolExecutor(8).map(one, range(len(ids)))); img.flush(); raw.flush()
    json.dump(dict(ids=ids, h=H, w=W), open(os.path.join(CACHE, 'cache.json'), 'w'))
    print(f'cached {len(ids)} leaves in {time.time() - t:.0f}s')

# %% [markdown]
# ## 2. Training script (one run = one recipe x one seed)

# %%
#WRITEFILE p4_02_train.py

# %% [markdown]
# ## 3. Look at the synthetic damage before training

# %%
prev = os.path.join(OUT, 'synthesis_examples.png')
subprocess.run([sys.executable, TRAIN, '--root', ROOT, '--cache', CACHE, '--out', OUT, '--hold', CFG['hold'], '--method', 'pdos'],
               env={**os.environ, 'P4_PREVIEW': prev}, check=True)
try:
    from IPython.display import Image as _I, display; display(_I(prev))
except Exception:
    pass

# %% [markdown]
# ## 4. Run the 9 trainings, two at a time

# %%
jobs = [(m, s) for s in CFG['seeds'] for m in CFG['methods']]
def run(job, gpu):
    m, s = job; d = os.path.join(OUT, f'{m}_s{s}')
    if os.path.exists(os.path.join(d, 'dump.pkl')): return 0
    os.makedirs(d, exist_ok=True)
    cmd = [sys.executable, TRAIN, '--root', ROOT, '--cache', CACHE, '--out', d, '--hold', CFG['hold'], '--method', m,
           '--seed', str(s), '--epochs', str(CFG['epochs']), '--pretrained', CFG['pretrained'], '--workers', '2']
    with open(os.path.join(d, 'log.txt'), 'w') as f:
        return subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env={**os.environ, 'CUDA_VISIBLE_DEVICES': str(gpu)})
t0 = time.time(); queue = list(jobs); running = {}
while queue or running:
    for g in range(NGPU):
        if g not in running and queue:
            job = queue.pop(0); p = run(job, g)
            if p == 0: print('skip (done):', job); continue
            running[g] = (job, p, time.time()); print(f'start {job} on GPU {g}  [{(time.time() - t0) / 60:.0f} min]', flush=True)
    for g, (job, p, ts) in list(running.items()):
        if p.poll() is not None:
            tail = open(os.path.join(OUT, f'{job[0]}_s{job[1]}', 'log.txt')).read().strip().splitlines()[-1:]
            print(f'end   {job} code {p.returncode} in {(time.time() - ts) / 60:.1f} min | {tail}', flush=True)
            if p.returncode != 0:
                print(open(os.path.join(OUT, f'{job[0]}_s{job[1]}', 'log.txt')).read()[-3000:]); raise SystemExit('run failed')
            del running[g]
    time.sleep(5)
print(f'all runs done in {(time.time() - t0) / 60:.0f} min')

# %% [markdown]
# ## 5. Scores: pixel AUPRC / AUROC / FPR95, known mIoU, and the severity guard

# %%
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
D = {(m, s): pickle.load(open(os.path.join(OUT, f'{m}_s{s}', 'dump.pkl'), 'rb')) for m, s in jobs}
CLASSES = D[jobs[0]]['classes']; C = len(CLASSES)

def lse(l): m = l.max(1, keepdims=True); return (m + np.log(np.exp(l - m).sum(1, keepdims=True)))[:, 0]
def softmax(l): e = np.exp(l - l.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)
def score_fns(l, p=None):
    l = l.astype(np.float32); p = softmax(l) if p is None else p
    return {'msp': 1 - p.max(1), 'maxlogit': -l.max(1), 'entropy': -(p * np.log(np.clip(p, 1e-8, 1))).sum(1), 'energy': -lse(l)}

def gather(dump, tag, grp):
    recs = [r for r in dump['data'][tag] if r['grp'] == grp]
    return np.concatenate([r['logits'] for r in recs]).astype(np.float32), np.concatenate([[r['id']] * len(r['logits']) for r in recs])

def fpr95(y, s):
    f, t, _ = roc_curve(y, s); return float(f[np.searchsorted(t, 0.95)])
def ood_metrics(su, sk):
    y = np.r_[np.ones(len(su)), np.zeros(len(sk))]; s = np.r_[su, sk]
    return dict(auprc=average_precision_score(y, s), auroc=roc_auc_score(y, s), fpr95=fpr95(y, s))

def miou(conf): iou = np.diag(conf) / np.maximum(1, conf.sum(0) + conf.sum(1) - np.diag(conf)); return float(iou[2:].mean())

rows, keep = [], {}
for (m, s), d in D.items():
    Lu, idu = gather(d, 'test_unk', 'symptom'); Lk, idk = gather(d, 'test_known', 'symptom'); Lv, _ = gather(d, 'val', 'symptom')
    SU, SK, SV = score_fns(Lu), score_fns(Lk), score_fns(Lv)
    for sc in (SU if m == 'closed' else ['energy']):
        r = dict(method=m, score=sc, seed=s, known_mIoU=miou(d['data']['test_known_conf']), **ood_metrics(SU[sc], SK[sc]))
        # severity guard: threshold keeps 95% of known-lesion pixels on validation
        t = np.quantile(SV[sc], 0.95)
        dis_u = Lu.argmax(1) >= 2
        r['miner_called_disease'] = float(dis_u.mean())
        r['miner_called_after_guard'] = float((dis_u & (SU[sc] <= t)).mean())
        r['known_lesion_kept_test'] = float(((Lk.argmax(1) >= 2) & (SK[sc] <= t)).mean())
        if sc == 'energy':
            sev = [x for x in d['data']['test_unk'] if x['grp'] == '_sev']
            r['miner_leaf_sev_raw'] = float(np.mean([x['pred_dis'] / max(1, x['pred_leaf']) for x in sev]))
            r['miner_leaf_sev_guard'] = float(np.mean([(x['energy_dis'].astype(np.float32) <= t).sum() / max(1, x['pred_leaf']) for x in sev]))
            sk = [x for x in d['data']['test_known'] if x['grp'] == '_sev']
            r['known_sev_mae_guard'] = float(np.mean([abs((x['energy_dis'].astype(np.float32) <= t).sum() / max(1, x['pred_leaf']) - x['sym_px'] / max(1, x['leaf_px'])) for x in sk]))
        rows.append(r); keep[(m, sc, s)] = (SU[sc], idu, SK[sc], idk)

# 3-seed ensemble of the closed model (mean softmax / mean logits)
cl = [D[('closed', s)] for s in CFG['seeds']]
Lu = [gather(d, 'test_unk', 'symptom')[0] for d in cl]; Lk = [gather(d, 'test_known', 'symptom')[0] for d in cl]; Lv = [gather(d, 'val', 'symptom')[0] for d in cl]
ens = lambda L: score_fns(np.mean(L, 0), np.mean([softmax(l) for l in L], 0))
EU, EK, EV = ens(Lu), ens(Lk), ens(Lv)
idu = gather(cl[0], 'test_unk', 'symptom')[1]; idk = gather(cl[0], 'test_known', 'symptom')[1]
for sc in EU:
    t = np.quantile(EV[sc], 0.95); dis_u = np.mean(Lu, 0).argmax(1) >= 2
    rows.append(dict(method='closed_ensemble', score=sc, seed=-1, known_mIoU=np.nan, **ood_metrics(EU[sc], EK[sc]),
                     miner_called_disease=float(dis_u.mean()), miner_called_after_guard=float((dis_u & (EU[sc] <= t)).mean())))
    keep[('closed_ensemble', sc, -1)] = (EU[sc], idu, EK[sc], idk)
R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, 'runs.csv'), index=False)
cols = ['auprc', 'auroc', 'fpr95', 'known_mIoU', 'miner_called_disease', 'miner_called_after_guard', 'known_lesion_kept_test',
        'miner_leaf_sev_raw', 'miner_leaf_sev_guard', 'known_sev_mae_guard']
S = R.groupby(['method', 'score'])[cols].agg(['mean', 'std'])
S.columns = [f'{a}_{b}' for a, b in S.columns]; S = S.sort_values('auprc_mean', ascending=False)
S.to_csv(os.path.join(OUT, 'summary.csv'))
show = R.groupby(['method', 'score'])[cols].mean().sort_values('auprc', ascending=False)
pd.set_option('display.width', 250); print(show.round(3).to_string())

# %% [markdown]
# ## 6. Gate G2 with a leaf-level paired bootstrap

# %%
def mean_auprc(key_list, unk_sel=None, kn_sel=None):
    v = []
    for k in key_list:
        su, iu, sk, ik = keep[k]
        a = su if unk_sel is None else su[unk_sel[k]]; b = sk if kn_sel is None else sk[kn_sel[k]]
        v.append(average_precision_score(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a, b]))
    return float(np.mean(v))

pd_keys = [('pdos', 'energy', s) for s in CFG['seeds']]
comp = {}
for (m, sc), g in R.groupby(['method', 'score']):
    if m != 'pdos': comp[(m, sc)] = [(m, sc, s) for s in g.seed]
comp_auprc = {k: mean_auprc(v) for k, v in comp.items()}
best_post = max([k for k in comp if k[0].startswith('closed')], key=comp_auprc.get)
rivals = {'best post-hoc': best_post, 'DRAEM': ('draem', 'energy')}
pd_auprc = mean_auprc(pd_keys)
miou_closed = R[(R.method == 'closed') & (R.score == 'energy')].known_mIoU.mean()
miou_pdos = R[(R.method == 'pdos')].known_mIoU.mean()

# bootstrap over test leaves (unknown and known leaves resampled separately); the same capped pixel set (1000 per leaf) gives the point estimate and the CI
rng = np.random.RandomState(0)
def sub_index(keys):
    out = {}
    for k in keys:
        su, iu, sk, ik = keep[k]
        out[k] = ({i: np.nonzero(iu == i)[0][:1000] for i in np.unique(iu)}, {i: np.nonzero(ik == i)[0][:1000] for i in np.unique(ik)})
    return out
uids = np.unique(keep[pd_keys[0]][1]); kids = np.unique(keep[pd_keys[0]][3])
boot = {}
for name, rk in rivals.items():
    keys = pd_keys + comp[rk]; ix = sub_index(keys); diffs = []
    us0 = {k: np.concatenate([ix[k][0][i] for i in uids if i in ix[k][0]]) for k in keys}
    ks0 = {k: np.concatenate([ix[k][1][i] for i in kids if i in ix[k][1]]) for k in keys}
    d0 = mean_auprc(pd_keys, us0, ks0) - mean_auprc(comp[rk], us0, ks0)
    for b in range(300):
        bu = rng.choice(uids, len(uids)); bk = rng.choice(kids, len(kids))
        us = {k: np.concatenate([ix[k][0][i] for i in bu if i in ix[k][0]]) for k in keys}
        ks = {k: np.concatenate([ix[k][1][i] for i in bk if i in ix[k][1]]) for k in keys}
        diffs.append(mean_auprc(pd_keys, us, ks) - mean_auprc(comp[rk], us, ks))
    diffs = np.array(diffs); boot[name] = dict(rival=list(rk), rival_auprc=round(comp_auprc[rk], 4), diff=round(d0, 4),
                                               ci95=[round(float(np.quantile(diffs, 0.025)), 4), round(float(np.quantile(diffs, 0.975)), 4)],
                                               p_pdos_not_better=round(float((diffs <= 0).mean()), 4))
g2 = dict(pdos_auprc=round(pd_auprc, 4), vs=boot,
          known_mIoU_closed=round(float(miou_closed), 4), known_mIoU_pdos=round(float(miou_pdos), 4),
          mIoU_ok=bool(miou_pdos >= miou_closed - 0.01),
          G2_pass=bool(all(v['diff'] > 0 for v in boot.values()) and miou_pdos >= miou_closed - 0.01),
          gpu_minutes=round(sum(d['minutes'] for d in D.values()), 1))
json.dump(g2, open(os.path.join(OUT, 'g2.json'), 'w'), indent=1)
print(json.dumps(g2, indent=1))
if g2['G2_pass']:
    sig = all(v['ci95'][0] > 0 for v in boot.values())
    print(f"\nG2 PASS{' (both gaps significant)' if sig else ' (but not every gap is significant; see ci95)'}: PDOS AUPRC {pd_auprc:.3f}")
elif not g2['mIoU_ok']:
    print('\nG2 FAIL on known mIoU: rerun PDOS with lower lam / syn_p (plan fallback)')
else:
    print('\nG2 FAIL: PDOS does not beat every rival -> plan fallback: report that generic outliers are enough; C1, C3, C4 stand')

# %%
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
lab = [f'{m}\n{s}' for m, s in show.index]
ax[0].bar(range(len(show)), show.auprc, color=['C3' if m == 'pdos' else 'C1' if m == 'draem' else 'C0' for m, _ in show.index])
ax[0].set_xticks(range(len(show))); ax[0].set_xticklabels(lab, fontsize=7); ax[0].set_ylabel('pixel AUPRC (miner vs known lesion)')
for (m, sc), g in R.groupby(['method', 'score']):
    if sc == 'energy' and m in ('closed', 'draem', 'pdos'):
        ax[1].scatter(g.known_mIoU, g.auprc, label=m)
ax[1].set_xlabel('known lesion mIoU'); ax[1].set_ylabel('AUPRC'); ax[1].legend()
plt.tight_layout(); plt.savefig(os.path.join(OUT, 'g2_summary.png'), dpi=80); plt.close()
print(sorted(os.listdir(OUT)))
