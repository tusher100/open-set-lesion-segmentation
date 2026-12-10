# %% [markdown]
# # Paper 4 - notebook 01: week-1 pilot on GPU (gate G1)
# **Question:** does a normal closed-set lesion segmenter call real leaf-miner damage "disease"?
# Trains the phone model (FastViT-T8 + light decoder) on BRACOL with **leaf miner held out**
# (known = rust, brown leaf spot, cercospora; healthy leaves included), then measures on held-out miner leaves:
# - share of miner symptom pixels predicted as a known disease (**G1 passes if >= 1/3**)
# - severity inflation (true known-disease severity on these leaves is 0)
# - how well post-hoc scores (MSP, max logit, entropy, energy) separate miner pixels from known lesions
#
# **Settings:** Accelerator GPU T4 x2 (uses one), Internet ON (ImageNet weights). Input: the output of `p4_00_data_setup`.

# %%
import os, json, time, glob, math, random, shutil
import numpy as np, pandas as pd
from PIL import Image
import torch, torch.nn as nn, torch.nn.functional as F
import timm

CFG = dict(
    input_root=os.environ.get('P4_INPUT', '/kaggle/input'),
    out=os.environ.get('P4_OUT', '/kaggle/working/p4-out-pilot'),
    hold='miner',
    encoder='fastvit_t8',
    pretrained=os.environ.get('P4_PRETRAINED', '1') == '1',
    size=(int(os.environ.get('P4_W', 1024)), int(os.environ.get('P4_H', 512))),   # (W, H)
    epochs=int(os.environ.get('P4_EPOCHS', 60)),
    batch=8, lr=6e-4, wd=1e-4, warmup=2, seed=0, workers=4,
    dec_ch=96, dice_w=1.0,
    max_px=200_000,           # pixels sampled per group for AUROC/AUPRC
)
STRESS = ['miner', 'rust', 'phoma', 'cercospora']
NAMES = {'miner': 'leaf miner', 'rust': 'rust', 'phoma': 'brown leaf spot', 'cercospora': 'cercospora'}
KNOWN = [s for s in STRESS if s != CFG['hold']]
CLASSES = ['background', 'leaf'] + KNOWN          # lesion class ids 2..
C = len(CLASSES)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
random.seed(CFG['seed']); np.random.seed(CFG['seed']); torch.manual_seed(CFG['seed'])
os.makedirs(CFG['out'], exist_ok=True)

def find_root():
    for p in glob.glob(os.path.join(CFG['input_root'], '**', 'meta', 'report.json'), recursive=True):
        r = os.path.dirname(os.path.dirname(p))
        if os.path.isdir(os.path.join(r, 'bracol', 'img')):
            return r
    raise FileNotFoundError('p4-data not found: Add Input -> Your Work -> Notebooks -> p4_00_data_setup (its output).')
ROOT = find_root()
print('data:', ROOT, '| device:', dev, torch.cuda.get_device_name(0) if dev == 'cuda' else '')
print('classes:', CLASSES)

# %% [markdown]
# ## 1. Data

# %%
masked = pd.read_csv(os.path.join(ROOT, 'meta', 'bracol_masked.csv')).set_index('id')
photo = pd.read_csv(os.path.join(ROOT, 'meta', 'bracol_photo.csv')).set_index('id')
split = pd.read_csv(os.path.join(ROOT, 'splits', f'A_{CFG["hold"]}.csv'))
pix = split[split.level == 'pixel']
tr_ids = pix[(pix.split == 'train')].id.tolist()
va_ids = pix[(pix.split == 'val')].id.tolist()
te_known = pix[(pix.split == 'test') & (pix.role == 'known')].id.tolist()
te_unk = pix[(pix.split == 'test') & (pix.role == 'unknown')].id.tolist()
print(f'train {len(tr_ids)} | val {len(va_ids)} | test known {len(te_known)} | test unknown ({NAMES[CFG["hold"]]}) {len(te_unk)}')

MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)

def load_pair(i):
    im = Image.open(os.path.join(ROOT, 'bracol', 'img', f'{i}.jpg')).convert('RGB').resize(CFG['size'], Image.BILINEAR)
    raw = np.asarray(Image.open(os.path.join(ROOT, 'bracol', 'mask', f'{i}.png')).resize(CFG['size'], Image.NEAREST))
    return np.asarray(im, np.float32) / 255.0, raw

def to_label(raw, i):
    """raw: 0 bg, 1 leaf, 2 symptom -> class ids; unknown-stress symptom -> 255 (ignored in training)."""
    st = masked.loc[i, 'stress']
    lab = raw.astype(np.int64).copy()
    if (raw == 2).any():
        lab[raw == 2] = CLASSES.index(st) if st in KNOWN else 255
    return lab

class Seg(torch.utils.data.Dataset):
    def __init__(self, ids, train):
        self.ids, self.train = ids, train
    def __len__(self): return len(self.ids)
    def __getitem__(self, k):
        i = self.ids[k]
        x, raw = load_pair(i); y = to_label(raw, i)
        if self.train:
            if random.random() < 0.5: x, y = x[:, ::-1], y[:, ::-1]
            if random.random() < 0.5: x, y = x[::-1], y[::-1]
            x = np.clip((x - 0.5) * random.uniform(0.8, 1.2) + 0.5 + random.uniform(-0.1, 0.1), 0, 1)
            x = x * np.random.uniform(0.9, 1.1, 3).astype(np.float32)
        x = (np.clip(x, 0, 1) - MEAN) / STD
        return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))), torch.from_numpy(np.ascontiguousarray(y))

dl_tr = torch.utils.data.DataLoader(Seg(tr_ids, True), CFG['batch'], shuffle=True, drop_last=True,
                                    num_workers=CFG['workers'], pin_memory=dev == 'cuda', persistent_workers=CFG['workers'] > 0)
dl_va = torch.utils.data.DataLoader(Seg(va_ids, False), CFG['batch'], num_workers=CFG['workers'])

# %% [markdown]
# ## 2. Model: FastViT-T8 encoder + light FPN decoder

# %%
class Net(nn.Module):
    def __init__(self, enc, n_cls, ch, pretrained):
        super().__init__()
        self.enc = timm.create_model(enc, pretrained=pretrained, features_only=True)
        chs = self.enc.feature_info.channels()
        self.lat = nn.ModuleList([nn.Conv2d(c, ch, 1) for c in chs])
        self.smooth = nn.ModuleList([nn.Sequential(nn.Conv2d(ch, ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch), nn.ReLU(inplace=True)) for _ in chs])
        self.head = nn.Sequential(nn.Conv2d(ch * len(chs), ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch), nn.ReLU(inplace=True),
                                  nn.Conv2d(ch, n_cls, 1))
    def forward(self, x):
        H, W = x.shape[-2:]
        fs = self.enc(x)
        p = [l(f) for l, f in zip(self.lat, fs)]
        for k in range(len(p) - 2, -1, -1):
            p[k] = p[k] + F.interpolate(p[k + 1], size=p[k].shape[-2:], mode='bilinear', align_corners=False)
        p = [s(q) for s, q in zip(self.smooth, p)]
        p = [F.interpolate(q, size=p[0].shape[-2:], mode='bilinear', align_corners=False) for q in p]
        out = self.head(torch.cat(p, 1))
        return F.interpolate(out, size=(H, W), mode='bilinear', align_corners=False)

model = Net(CFG['encoder'], C, CFG['dec_ch'], CFG['pretrained']).to(dev)
print(f'params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M')

def dice_loss(logits, y):
    valid = (y != 255)
    p = logits.softmax(1)
    oh = F.one_hot(y.clamp(0, C - 1), C).permute(0, 3, 1, 2).float() * valid[:, None]
    p = p * valid[:, None]
    inter = (p * oh).sum((0, 2, 3)); den = p.sum((0, 2, 3)) + oh.sum((0, 2, 3))
    d = 1 - (2 * inter + 1) / (den + 1)
    return d[2:].mean() if C > 2 else d.mean()     # lesion classes

def miou(conf):
    iou = np.diag(conf) / np.maximum(1, conf.sum(0) + conf.sum(1) - np.diag(conf))
    return iou

# %% [markdown]
# ## 3. Train (best epoch chosen on validation lesion mIoU only)

# %%
opt = torch.optim.AdamW(model.parameters(), lr=CFG['lr'], weight_decay=CFG['wd'])
steps = CFG['epochs'] * len(dl_tr); warm = CFG['warmup'] * len(dl_tr)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
scaler = torch.amp.GradScaler('cuda', enabled=dev == 'cuda')
best, hist, t0 = -1, [], time.time()
for ep in range(CFG['epochs']):
    model.train(); tl = 0
    for x, y in dl_tr:
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        with torch.autocast(dev, dtype=torch.float16, enabled=dev == 'cuda'):
            lg = model(x)
        lg = lg.float()
        loss = F.cross_entropy(lg, y, ignore_index=255) + CFG['dice_w'] * dice_loss(lg, y)
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        tl += loss.item()
    model.eval(); conf = np.zeros((C, C), np.int64)
    with torch.no_grad(), torch.autocast(dev, dtype=torch.float16, enabled=dev == 'cuda'):
        for x, y in dl_va:
            pr = model(x.to(dev)).argmax(1).cpu().numpy(); yy = y.numpy(); v = yy != 255
            conf += np.bincount(yy[v] * C + pr[v], minlength=C * C).reshape(C, C)
    iou = miou(conf); les = float(np.nanmean(iou[2:]))
    hist.append(dict(epoch=ep, loss=tl / len(dl_tr), val_leaf_iou=float(iou[1]), val_lesion_miou=les, sec=time.time() - t0))
    if les > best:
        best = les; torch.save(model.state_dict(), os.path.join(CFG['out'], 'best.pt'))
    if ep % 5 == 0 or ep == CFG['epochs'] - 1:
        print(f'ep {ep:3d} loss {tl / len(dl_tr):.3f} | val leaf IoU {iou[1]:.3f} lesion mIoU {les:.3f} | {time.time() - t0:.0f}s')
pd.DataFrame(hist).to_csv(os.path.join(CFG['out'], 'history.csv'), index=False)
model.load_state_dict(torch.load(os.path.join(CFG['out'], 'best.pt'), map_location=dev))
print('best val lesion mIoU:', round(best, 4), '| train time', round((time.time() - t0) / 60, 1), 'min')

# %% [markdown]
# ## 4. Evaluate: known test leaves and held-out leaf-miner leaves

# %%
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve

@torch.no_grad()
def predict(x):
    xt = torch.from_numpy(((x - MEAN) / STD).transpose(2, 0, 1)).unsqueeze(0).to(dev)
    with torch.autocast(dev, dtype=torch.float16, enabled=dev == 'cuda'):
        lg = model(xt)
    return lg.float()[0].cpu()

def scores(lg):
    """higher = more likely unknown. Computed over all classes."""
    p = lg.softmax(0)
    return {'msp': (1 - p.max(0).values).numpy(),
            'maxlogit': (-lg.max(0).values).numpy(),
            'entropy': (-(p * p.clamp_min(1e-8).log()).sum(0)).numpy(),
            'energy': (-torch.logsumexp(lg, 0)).numpy()}

rng = np.random.RandomState(0)
def take(a, n):
    return a if len(a) <= n else a[rng.choice(len(a), n, replace=False)]

conf = np.zeros((C, C), np.int64); rows = []
pool = {k: {'unk': [], 'known_lesion': [], 'healthy_leaf': []} for k in ['msp', 'maxlogit', 'entropy', 'energy']}
miner_to = np.zeros(C, np.int64)
vis = []
for i in te_known + te_unk:
    x, raw = load_pair(i); lg = predict(x); pr = lg.argmax(0).numpy(); sc = scores(lg)
    unk = i in te_unk
    leaf_gt = raw >= 1; les_gt = raw == 2
    pred_dis = pr >= 2; pred_leaf = pr >= 1
    sev_pred = float(pred_dis.sum() / max(1, pred_leaf.sum()))
    sev_true_sym = float(les_gt.sum() / max(1, leaf_gt.sum()))
    rows.append(dict(id=i, role='unknown' if unk else 'known', stress=masked.loc[i, 'stress'],
                     true_symptom_sev=sev_true_sym, true_known_disease_sev=0.0 if unk else sev_true_sym, pred_disease_sev=sev_pred,
                     unk_px=int(les_gt.sum()) if unk else 0,
                     unk_px_called_disease=int((les_gt & pred_dis).sum()) if unk else 0))
    if unk:
        miner_to += np.bincount(pr[les_gt], minlength=C)
        for k in pool:
            pool[k]['unk'].append(take(sc[k][les_gt], 4000))
            pool[k]['healthy_leaf'].append(take(sc[k][(raw == 1)], 1000))
        if len(vis) < 6: vis.append((i, x, raw, pr, sc['energy']))
    else:
        y = to_label(raw, i); v = y != 255
        conf += np.bincount(y[v] * C + pr[v], minlength=C * C).reshape(C, C)
        for k in pool:
            pool[k]['known_lesion'].append(take(sc[k][les_gt], 4000))
            pool[k]['healthy_leaf'].append(take(sc[k][(raw == 1)], 1000))
res = pd.DataFrame(rows); res.to_csv(os.path.join(CFG['out'], 'per_leaf.csv'), index=False)
iou = miou(conf)
print('known test IoU:', {c: round(float(v), 3) for c, v in zip(CLASSES, iou)}, '| lesion mIoU', round(float(np.mean(iou[2:])), 3))

def fpr95(y, s):
    f, t, _ = roc_curve(y, s); return float(f[np.searchsorted(t, 0.95)])
ood = []
for k in pool:
    U = take(np.concatenate(pool[k]['unk']), CFG['max_px'])
    for neg in ['known_lesion', 'healthy_leaf']:
        N = take(np.concatenate(pool[k][neg]), CFG['max_px'])
        y = np.r_[np.ones(len(U)), np.zeros(len(N))]; s = np.r_[U, N]
        ood.append(dict(score=k, negatives=neg, auroc=roc_auc_score(y, s), auprc=average_precision_score(y, s),
                        fpr95=fpr95(y, s), pos_rate=len(U) / len(y)))
ood = pd.DataFrame(ood); ood.to_csv(os.path.join(CFG['out'], 'posthoc_ood.csv'), index=False)
print('\nPost-hoc pixel scores (unknown = leaf-miner symptom pixels):'); print(ood.round(3).to_string(index=False))

# %% [markdown]
# ## 5. Photo level: 1,247 extra labelled leaves without masks

# %%
ph = split[split.level == 'photo']
prow = []
for _, r in ph.iterrows():
    im = Image.open(os.path.join(ROOT, 'bracol', 'photo', f'{r.id}.jpg')).convert('RGB').resize(CFG['size'], Image.BILINEAR)
    lg = predict(np.asarray(im, np.float32) / 255.0); pr = lg.argmax(0).numpy()
    e = scores(lg)['energy']; dis = pr >= 2
    prow.append(dict(id=r.id, role=r.role, pred_disease_sev=float(dis.sum() / max(1, (pr >= 1).sum())),
                     mean_energy_on_pred_lesion=float(e[dis].mean()) if dis.any() else float('nan')))
prow = pd.DataFrame(prow); prow.to_csv(os.path.join(CFG['out'], 'photo_level.csv'), index=False)
print(prow.groupby('role').pred_disease_sev.describe()[['count', 'mean', '50%']].round(4).to_string())
pp = prow[prow.role.isin(['unknown', 'known'])].dropna()
photo_auc = roc_auc_score((pp.role == 'unknown').astype(int), pp.mean_energy_on_pred_lesion) if pp.role.nunique() == 2 else float('nan')
print('photo-level AUROC (mean energy on predicted lesions, miner-only vs known single-stress):', round(photo_auc, 3))

# %% [markdown]
# ## 6. Gate G1 and report

# %%
u = res[res.role == 'unknown']; k = res[res.role == 'known']
called = float(u.unk_px_called_disease.sum() / max(1, u.unk_px.sum()))
to_share = {c: round(float(v / max(1, miner_to.sum())), 3) for c, v in zip(CLASSES, miner_to)}
best_ood = ood[ood.negatives == 'known_lesion'].sort_values('auprc', ascending=False).iloc[0]
rep = dict(
    hold=CFG['hold'], encoder=CFG['encoder'], params_M=round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
    epochs=CFG['epochs'], size=CFG['size'], best_val_lesion_miou=round(best, 4),
    known_test_iou={c: round(float(v), 4) for c, v in zip(CLASSES, iou)}, known_test_lesion_miou=round(float(np.mean(iou[2:])), 4),
    miner_pixels_called_disease=round(called, 4), miner_pixels_predicted_as=to_share,
    severity_inflation_on_miner_leaves=dict(mean_pred_disease_sev=round(float(u.pred_disease_sev.mean()), 4),
                                            true_known_disease_sev=0.0, mean_true_miner_sev=round(float(u.true_symptom_sev.mean()), 4)),
    known_leaves_severity_mae=round(float((k.pred_disease_sev - k.true_known_disease_sev).abs().mean()), 4),
    best_posthoc_vs_known_lesion=dict(best_ood[['score', 'auroc', 'auprc', 'fpr95']].to_dict()),
    photo_level_auroc_energy=round(float(photo_auc), 4),
    G1_pass=bool(called >= 1 / 3),
)
json.dump(rep, open(os.path.join(CFG['out'], 'report.json'), 'w'), indent=1, default=float)
print(json.dumps(rep, indent=1, default=float))
if rep['G1_pass'] and rep['known_test_lesion_miou'] >= 0.4:
    print(f"\nG1 PASS: the closed-set model calls {called:.0%} of real leaf-miner pixels disease -> the problem is real")
elif rep['known_test_lesion_miou'] < 0.4:
    print(f"\nG1 UNCLEAR: known lesion mIoU is only {rep['known_test_lesion_miou']:.2f}, so the model is too weak to judge; train longer first")
else:
    print(f"\nG1 FAIL: only {called:.0%} of leaf-miner pixels are called disease -> the baseline already rejects them (plan fallback)")

# %%
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
pal = np.array([[0, 0, 0], [60, 160, 60], [230, 60, 60], [240, 170, 30], [120, 80, 200]][:C], np.uint8)
fig, ax = plt.subplots(len(vis), 4, figsize=(18, 2.6 * len(vis)))
ax = np.atleast_2d(ax)
for r, (i, x, raw, pr, en) in enumerate(vis):
    ax[r, 0].imshow(x); ax[r, 0].set_title(f'{i}: leaf miner (held out)', fontsize=9)
    ax[r, 1].imshow(np.array([[0, 0, 0], [60, 160, 60], [255, 255, 255]], np.uint8)[raw]); ax[r, 1].set_title('truth: miner damage white', fontsize=9)
    ax[r, 2].imshow(pal[pr]); ax[r, 2].set_title('prediction: ' + ', '.join(f'{c}' for c in CLASSES[2:]), fontsize=8)
    ax[r, 3].imshow(np.where(raw >= 1, en, np.nan), cmap='magma'); ax[r, 3].set_title('energy score (bright = more unknown)', fontsize=9)
for a in ax.ravel(): a.axis('off')
plt.tight_layout(); plt.savefig(os.path.join(CFG['out'], 'miner_examples.png'), dpi=70); plt.close()
try:
    from IPython.display import Image as _I, display; display(_I(os.path.join(CFG['out'], 'miner_examples.png')))
except Exception:
    pass
print(sorted(os.listdir(CFG['out'])))
