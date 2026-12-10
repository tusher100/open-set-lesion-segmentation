# %% [markdown]
# # Paper 4 - notebook 12: paper figures
# Reads the outputs of notebooks 07 (DINOv2 ablation), 09 (main scoring), 11 (severity, Track B with fusion, Fig. 1) and
# draws the paper figures at journal widths (single column 90 mm, double column 190 mm), PNG (300 dpi) and PDF.
# Error bars are the standard deviation over the 3 training seeds.
#
# **Settings:** CPU, Internet ON. Inputs: outputs of `p4_00_data_setup`, `p4_07_ablation`, `p4_09_final`, `p4_11_final2`. About 5 min.

# %%
import os, glob, json, shutil, subprocess, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
IN = os.environ.get('P4_INPUT', '/kaggle/input'); WORK = os.environ.get('P4_WORK', '/kaggle/working')
OUT = os.path.join(WORK, 'p4-figures'); os.makedirs(OUT, exist_ok=True)
def need(pattern, what):
    hits = sorted(glob.glob(os.path.join(IN, '**', pattern), recursive=True))
    if not hits: raise FileNotFoundError(f'{pattern} not found: add the output of {what}')
    return hits[0]
RUNS9 = pd.read_csv(need('p4-out-final/all_runs.csv', 'p4_09_final'))
ABL = pd.read_csv(need('ablation_runs.csv', 'p4_07_ablation'))
F11 = os.path.dirname(need('p4-out-final2/severity_trackA.csv', 'p4_11_final2'))
MM = 1 / 25.4; W1, W2 = 90 * MM, 190 * MM
# Okabe-Ito colour-blind-safe palette
C = dict(plain='#999999', energy='#E69F00', fusion='#0072B2', knn='#56B4E9', truth='#009E73', red='#D55E00')
plt.rcParams.update({'font.size': 7, 'axes.titlesize': 7.5, 'axes.labelsize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5,
                     'legend.fontsize': 6.5, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6,
                     'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
                     'font.family': 'DejaVu Sans', 'pdf.fonttype': 42})
HOLDS = [('miner', 'Leaf miner'), ('rust', 'Rust'), ('phoma', 'Brown leaf spot')]
def save(fig, name):
    fig.savefig(os.path.join(OUT, name + '.png'), dpi=300); fig.savefig(os.path.join(OUT, name + '.pdf')); plt.close(fig)
def seeds(df, hold, rec, score, var, col):
    v = df[(df.hold == hold) & (df.recipe == rec) & (df.score == score) & (df.variant == var)].sort_values('seed')[col].values
    return v
print('inputs ok')

# %% [markdown]
# ## Fig. 1: leaf-miner (unknown) test leaves, original draem2 seed 0 (maps saved by notebook 11)

# %%
import pickle, cv2
o = pickle.load(open(os.path.join(F11, 'evalA', 'orig_s0_dump.pkl'), 'rb'))
cat = lambda recs, key: np.concatenate([r[key] for r in recs])
OUT_FIG1 = OUT
def pool(score, dis):
    n, lab = cv2.connectedComponents(dis.astype(np.uint8), connectivity=8); out = score.copy()
    if n > 1:
        s = np.bincount(lab.ravel(), weights=score.ravel(), minlength=n) / np.maximum(1, np.bincount(lab.ravel(), minlength=n)); out[dis] = s[lab[dis]]
    return out
TH = {s: float(np.quantile(cat(o['val'], f'rg_{s}'), 0.95)) for s in ('energy', 'fusion')}
D = sorted(o['dump'], key=lambda d: -(d['raw'] == 2).sum())[:3]
try:
    fig, ax = plt.subplots(len(D), 5, figsize=(W2, 0.42 * W2 * len(D) / 3 + 0.25))
    titles = ['Leaf (leaf-miner damage)', 'Plain output: disease', 'Lesion novelty (fused score)', 'Energy guard', 'Fusion guard (ours)']
    for r, d in enumerate(D):
        img = d['img']; raw = d['raw']; dis = d['pr'] >= 2; fu = d['fusion'].astype(np.float64); en = d['energy'].astype(np.float64)
        ke = dis & (pool(en, dis) <= TH['energy']); kf = dis & (pool(fu, dis) <= TH['fusion'])
        U8 = lambda x: np.ascontiguousarray(np.clip(np.asarray(x, np.float64) * 255.0, 0, 255).astype(np.uint8))
        base = img.astype(np.float64) / 255.0
        def over(mask, col, x=None):
            x = base.copy() if x is None else x; x[mask] = 0.45 * x[mask] + 0.55 * np.array(col, np.float64); return x
        IM = dict(interpolation='none')
        ax[r, 0].imshow(np.ascontiguousarray(img), **IM); ax[r, 0].contour(raw == 2, [0.5], colors='yellow', linewidths=0.6)
        ax[r, 1].imshow(U8(over(dis, (0.85, 0.1, 0.1))), **IM)
        leafm = raw >= 1; lo, hi = np.percentile(fu[leafm], 2), np.percentile(fu[leafm], 98)
        heat = matplotlib.cm.magma(np.clip((fu - lo) / max(1e-6, hi - lo), 0, 1))[..., :3]
        hx = base.copy(); hx[leafm] = 0.25 * base[leafm] + 0.75 * heat[leafm]; ax[r, 2].imshow(U8(hx), **IM)
        for c, k in ((3, ke), (4, kf)):
            ax[r, c].imshow(U8(over(dis & ~k, (0.1, 0.45, 0.95), over(k, (0.85, 0.1, 0.1)))), **IM)
        sev = lambda m: 100 * m.sum() / max(1, (raw >= 1).sum())
        ax[r, 1].set_xlabel(f'{sev(dis):.1f}% of leaf called disease', fontsize=6.3); ax[r, 3].set_xlabel(f'{sev(ke):.1f}% kept as disease', fontsize=6.3)
        ax[r, 4].set_xlabel(f'{sev(kf):.1f}% kept as disease', fontsize=6.3)
    for c, t in enumerate(titles): ax[0, c].set_title(t, fontsize=7.5)
    for a in ax.ravel():
        a.set_xticks([]); a.set_yticks([])
        for sp in a.spines.values(): sp.set_visible(False)
    fig.text(0.5, 0.0, 'Yellow outline: leaf-miner damage (truth: 0 % disease). Red: called disease. Blue: rejected as unknown damage. '
             'Guards keep 95 % of real lesion pixels on validation leaves.', ha='center', fontsize=6.3)
    plt.tight_layout(rect=(0, 0.03, 1, 1)); plt.savefig(os.path.join(OUT, 'fig1_examples.png'), dpi=300); plt.savefig(os.path.join(OUT, 'fig1_examples.pdf')); plt.close()

except Exception as ex:   # matplotlib image resampling failed on this image: write the panels as an OpenCV mosaic instead
    print('fig1 matplotlib failed:', repr(ex)[:200], '-> OpenCV mosaic'); plt.close('all'); rows = []
    for d in D:
        img = d['img']; raw = d['raw']; dis = d['pr'] >= 2; fu = d['fusion'].astype(np.float64); en = d['energy'].astype(np.float64)
        ke = dis & (pool(en, dis) <= TH['energy']); kf = dis & (pool(fu, dis) <= TH['fusion'])
        def ov(m, col, x=None):
            x = img.copy() if x is None else x; x[m] = (0.45 * x[m] + 0.55 * np.array(col) * 255).astype(np.uint8); return x
        g = img.copy(); cs, _ = cv2.findContours((raw == 2).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(g, cs, -1, (255, 255, 0), 1)
        leafm = raw >= 1; lo, hi = np.percentile(fu[leafm], 2), np.percentile(fu[leafm], 98)
        heat = (matplotlib.cm.magma(np.clip((fu - lo) / max(1e-6, hi - lo), 0, 1))[..., :3] * 255).astype(np.uint8); hx = img.copy(); hx[leafm] = (0.25 * img[leafm] + 0.75 * heat[leafm]).astype(np.uint8)
        pan = [g, ov(dis, (0.85, 0.1, 0.1)), hx] + [ov(dis & ~k, (0.1, 0.45, 0.95), ov(k, (0.85, 0.1, 0.1))) for k in (ke, kf)]
        rows.append(np.concatenate([np.pad(p_, ((4, 4), (4, 4), (0, 0)), constant_values=255) for p_ in pan], 1))
    cv2.imwrite(os.path.join(OUT, 'fig1_examples.png'), cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR))
json.dump(dict(thresholds=TH, ids=[d['id'] for d in D]), open(os.path.join(OUT, 'fig1_meta.json'), 'w'))
print('fig1 leaves', [d['id'] for d in D], TH)

# %% [markdown]
# ## Fig. 3: main result, AUPRC per held-out stress (unknown-damage pixels vs known-lesion pixels)

# %%
SER = [('closed', 'energy', 'px', 'Plain model, energy', C['plain']), ('draem2', 'energy', 'rg', 'Synthesis + energy + pooling', C['energy']),
       ('draem2', 'knn', 'rg', 'DINOv2 lesion novelty (kNN) + pooling', C['knn']), ('draem2', 'fusion', 'rg', 'kNN fused with energy + pooling', C['fusion'])]
fig, axes = plt.subplots(1, 2, figsize=(W2, 52 * MM), sharey=True)
rows3 = []
for ax, (arch, an) in zip(axes, (('fastvit', 'FastViT-T8 (phone model)'), ('convnext', 'ConvNeXt-T'))):
    x = np.arange(len(HOLDS) + 1); w = 0.2
    for j, (rec, sc, var, lab, col) in enumerate(SER):
        per = [seeds(RUNS9, h, f'{arch}-{rec}', sc, var, 'auprc') for h, _ in HOLDS]
        m = [p.mean() for p in per] + [np.mean([p.mean() for p in per])]
        sd = [p.std(ddof=1) if len(p) > 1 else 0 for p in per] + [np.nan]
        ax.bar(x + (j - 1.5) * w, m, w, color=col, label=lab, yerr=sd, error_kw=dict(lw=0.6, capsize=1.5), edgecolor='white', linewidth=0.3)
        for xi, mi, si in zip(x, m, sd): ax.text(xi + (j - 1.5) * w, mi + (0 if np.isnan(si) else si) + 0.004, f'{mi:.2f}', ha='center', va='bottom', fontsize=4.3)
        rows3 += [dict(arch=arch, series=lab, hold=h, mean=mi, sd=s) for (h, _), mi, s in zip(HOLDS + [('mean', '')], m, sd)]
    pos = np.mean([RUNS9[(RUNS9.hold == h) & (RUNS9.recipe == f'{arch}-draem2')].pos_rate.mean() for h, _ in HOLDS])
    ax.axhline(pos, color='k', lw=0.5, ls=':'); ax.text(x[-1] + 0.48, pos, 'chance', fontsize=5, va='bottom', ha='right')
    ax.set_xticks(x); ax.set_xticklabels([n for _, n in HOLDS] + ['Mean']); ax.set_title(an)
    ax.axvline(len(HOLDS) - 0.5, color='k', lw=0.4, alpha=0.4)
axes[0].set_ylabel('AUPRC, unknown vs known lesions'); axes[0].set_ylim(0.6, 1.03)
h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, loc='upper center', ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.9)); save(fig, 'fig3_main_auprc'); pd.DataFrame(rows3).to_csv(os.path.join(OUT, 'fig3_data.csv'), index=False)

# %% [markdown]
# ## Table 2 (full): energy vs kNN vs fusion, region-pooled AUPRC, mean and SD over seeds; paired bootstraps fusion vs kNN

# %%
import pickle
from sklearn.metrics import average_precision_score
T2 = RUNS9[RUNS9.variant == 'rg'].groupby(['recipe', 'score', 'hold']).auprc.agg(['mean', 'std']).unstack('hold')
T2.to_csv(os.path.join(OUT, 'table2_full.csv')); pd.set_option('display.width', 250); print(T2.round(3).to_string())
print(RUNS9[RUNS9.variant == 'rg'].groupby(['recipe', 'score']).agg(auprc=('auprc', 'mean'), auroc=('auroc', 'mean'), fpr95=('fpr95', 'mean'), called_guard=('unk_called_guard', 'mean')).round(3).to_string())
P9DIR = os.path.dirname(need('p4-out-final/all_runs.csv', 'p4_09_final'))
def entry(hold, rec, s, v):
    out = []
    for f in sorted(glob.glob(os.path.join(P9DIR, hold, f'{rec}_s*.pkl'))):
        e = pickle.load(open(f, 'rb')); key = f'{v}_{s}'
        out.append(({x['id']: x[key][:1000] for x in e['test_unk']}, {x['id']: x[key][:1000] for x in e['test_known']}))
    return out
def auprc(ent, bu, bk):
    v = []
    for u, kn in ent:
        a = np.concatenate([u[i] for i in bu]); b = np.concatenate([kn[i] for i in bk])
        v.append(average_precision_score(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a, b]))
    return float(np.mean(v))
def boot(A_, B_, n=300):
    uids, kids = list(A_[0][0]), list(A_[0][1]); d0 = auprc(A_, uids, kids) - auprc(B_, uids, kids)
    rng = np.random.RandomState(0); d = []
    for _ in range(n):
        bu = list(rng.choice(uids, len(uids))); bk = list(rng.choice(kids, len(kids))); d.append(auprc(A_, bu, bk) - auprc(B_, bu, bk))
    return dict(diff=round(d0, 4), ci95=[round(float(np.quantile(d, 0.025)), 4), round(float(np.quantile(d, 0.975)), 4)])
BOOT = {}
for hold, _ in HOLDS:
    if not glob.glob(os.path.join(P9DIR, hold, '*.pkl')): continue
    for arch in ('fastvit', 'convnext'):
        BOOT[f'{hold}/{arch}'] = dict(
            fusion_vs_knn=boot(entry(hold, f'{arch}-draem2', 'fusion', 'rg'), entry(hold, f'{arch}-draem2', 'knn', 'rg')),
            closed_knn_vs_draem2_fusion=boot(entry(hold, f'{arch}-closed', 'knn', 'rg'), entry(hold, f'{arch}-draem2', 'fusion', 'rg')))
json.dump(BOOT, open(os.path.join(OUT, 'boot_fusion_vs_knn.json'), 'w'), indent=1); print(json.dumps(BOOT, indent=1))

# %% [markdown]
# ## Fig. 4: severity inflation on unknown-stress leaves (true disease 0 %) and severity error on known-disease leaves

# %%
# severity error on known-disease leaves WITHOUT any guard (plain closed model), per seed, from notebook 09's per-leaf records
MAE_RAW = {}
for hold, _ in HOLDS:
    v = []
    for f in sorted(glob.glob(os.path.join(P9DIR, hold, 'fastvit-closed_s*.pkl'))):
        e = pickle.load(open(f, 'rb'))
        v.append(np.mean([abs(len(x['dis_energy']) / max(1, x['pred_leaf']) - x['sym_px'] / max(1, x['leaf_px'])) for x in e['test_known']]))
    MAE_RAW[hold] = np.array(v)
print('known-leaf severity error, plain model, no guard (% points):', {h: round(float(v.mean() * 100), 3) for h, v in MAE_RAW.items()},
      'mean', round(float(np.mean([v.mean() for v in MAE_RAW.values()]) * 100), 3))
SER4 = [('closed', 'energy', 'px', 'raw', 'Plain model, no guard', C['plain']), ('draem2', 'energy', 'rg', 'guard', 'Energy guard', C['energy']),
        ('draem2', 'fusion', 'rg', 'guard', 'Fusion guard (ours)', C['fusion'])]
fig, axes = plt.subplots(1, 2, figsize=(W2, 50 * MM))
rows4 = []
for ax, (col, ylab) in zip(axes, (('unk', 'Predicted disease, % of leaf\n(unknown-damage leaves; truth 0)'),
                                  ('known', 'Severity error, % points\n(known-disease leaves)'))):
    x = np.arange(len(HOLDS) + 1); w = 0.26
    for j, (rec, sc, var, kind, lab, cc) in enumerate(SER4):
        if col == 'unk': key = 'unk_leaf_sev_raw' if kind == 'raw' else 'unk_leaf_sev_guard'
        else: key = 'known_sev_mae_guard'
        if col == 'known' and kind == 'raw': per = [MAE_RAW[h] * 100 for h, _ in HOLDS]
        else: per = [seeds(RUNS9, h, f'fastvit-{rec}', sc, var, key) * 100 for h, _ in HOLDS]
        m = [p.mean() for p in per] + [np.mean([p.mean() for p in per])]; sd = [p.std(ddof=1) if len(p) > 1 else 0 for p in per] + [np.nan]
        ax.bar(x + (j - 1) * w, m, w, color=cc, label=lab, yerr=sd, error_kw=dict(lw=0.6, capsize=1.5), edgecolor='white', linewidth=0.3)
        for xi, mi, si in zip(x, m, sd): ax.text(xi + (j - 1) * w, mi + (0 if np.isnan(si) else si), (f'{mi:.2f}' if col == 'known' else f'{mi:.1f}'), ha='center', va='bottom', fontsize=5)
        rows4 += [dict(panel=col, series=lab, hold=h, mean=mi, sd=s) for (h, _), mi, s in zip(HOLDS + [('mean', '')], m, sd)]
    if col == 'unk':
        tru = [seeds(RUNS9, h, 'fastvit-draem2', 'fusion', 'rg', 'unk_leaf_true_sev').mean() * 100 for h, _ in HOLDS]
        ax.scatter(x[:-1], tru, marker='_', s=120, color=C['truth'], zorder=5, label='Unknown-damage area (not disease)')
    ax.set_xticks(x); ax.set_xticklabels([n for _, n in HOLDS] + ['Mean']); ax.set_ylabel(ylab); ax.axvline(len(HOLDS) - 0.5, color='k', lw=0.4, alpha=0.4)
h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, loc='upper center', ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0))
axes[0].set_title('(a) Severity inflation from non-disease damage'); axes[1].set_title('(b) Cost on real disease (FastViT-T8)')
fig.tight_layout(rect=(0, 0, 1, 0.9)); save(fig, 'fig4_severity'); pd.DataFrame(rows4).to_csv(os.path.join(OUT, 'fig4_data.csv'), index=False)

# %% [markdown]
# ## Fig. 5: DINOv2 feature model: AUPRC vs forward time (notebook 07)

# %%
NAME = dict(S_k3='ViT-S/14', B_k1='ViT-B/14, k=1', B_k3='ViT-B/14', B_k10='ViT-B/14, k=10', L_k3='ViT-L/14', Breg_k3='ViT-B/14 + reg.')
a = ABL[(ABL.score == 'fusion') & (ABL.variant == 'rg') & ABL.config.isin(['S_k3', 'B_k3', 'L_k3', 'Breg_k3'])]   # k ablation is reported in the text
g = a.groupby(['config', 'hold']).auprc.mean().groupby('config').mean(); sd = a.groupby(['config', 'seed']).auprc.mean().groupby('config').std()
ms = ABL[ABL.config.isin(g.index)].groupby('config').dino_ms.mean()
fig, ax = plt.subplots(figsize=(W1, 55 * MM))
for cfg in g.index:
    main = cfg in ('S_k3', 'B_k3', 'L_k3', 'Breg_k3')
    ax.errorbar(ms[cfg], g[cfg], yerr=sd.get(cfg, np.nan), fmt='o' if main else 's', ms=4 if main else 3, lw=0.6, capsize=1.5,
                color=C['fusion'] if cfg == 'S_k3' else ('#555555' if main else '#aaaaaa'))
    ax.annotate(NAME.get(cfg, cfg), (ms[cfg], g[cfg]), textcoords='offset points', xytext=(4, 3 if cfg != 'B_k10' else -8), fontsize=5.5)
ax.set_xscale('log'); ax.set_xlabel('DINOv2 forward time per leaf (ms, T4 GPU, FP16, 896 x 448)'); ax.set_ylabel('Mean AUPRC, fusion + pooling')
ax.set_xticks([10, 20, 50, 100, 200]); ax.set_xticklabels(['10', '20', '50', '100', '200'])
fig.tight_layout(); save(fig, 'fig5_dino_size')
pd.DataFrame(dict(auprc=g, sd=sd, ms=ms)).to_csv(os.path.join(OUT, 'fig5_data.csv'))

# %% [markdown]
# ## Fig. 6: synthetic damage examples (generic texture vs plant-specific) and Fig. 1 copy

# %%
#WRITEFILE p4_02_train.py

# %%
ROOT = None
for p in glob.glob(os.path.join(IN, '**', 'meta', 'report.json'), recursive=True):
    r = os.path.dirname(os.path.dirname(p))
    if os.path.isdir(os.path.join(r, 'bracol', 'img')): ROOT = r
TRAIN = os.path.join(WORK, 'p4_02_train.py')
if ROOT and TRAIN:
    from PIL import Image
    cache = '/kaggle/temp/p4-cache-fig' if os.path.isdir('/kaggle') else os.path.join(WORK, 'cache-fig'); os.makedirs(cache, exist_ok=True)
    split = pd.read_csv(os.path.join(ROOT, 'splits', 'A_miner.csv')); ids = split[split.level == 'pixel'].id.tolist(); Wc, Hc = 1024, 512
    if not os.path.exists(os.path.join(cache, 'cache.json')):
        img = np.lib.format.open_memmap(os.path.join(cache, 'img.npy'), 'w+', np.uint8, (len(ids), Hc, Wc, 3))
        raw = np.lib.format.open_memmap(os.path.join(cache, 'raw.npy'), 'w+', np.uint8, (len(ids), Hc, Wc))
        for k, i in enumerate(ids):
            img[k] = np.asarray(Image.open(os.path.join(ROOT, 'bracol', 'img', f'{i}.jpg')).convert('RGB').resize((Wc, Hc), Image.BILINEAR))
            raw[k] = np.asarray(Image.open(os.path.join(ROOT, 'bracol', 'mask', f'{i}.png')).resize((Wc, Hc), Image.NEAREST))
        img.flush(); raw.flush(); json.dump(dict(ids=ids, h=Hc, w=Wc), open(os.path.join(cache, 'cache.json'), 'w'))
    r = subprocess.run([sys.executable, TRAIN, '--root', ROOT, '--cache', cache, '--out', os.path.join(WORK, 'tmp-prev'), '--hold', 'miner', '--pretrained', '0'],
                       env={**os.environ, 'P4_PREVIEW': os.path.join(OUT, 'fig6_synthetic_damage.png')}, capture_output=True, text=True)
    print('fig6:', r.returncode, r.stderr[-500:])
print(sorted(os.listdir(OUT)))
