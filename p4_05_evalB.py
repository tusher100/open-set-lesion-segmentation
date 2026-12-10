# Paper 4 - Track B evaluation of one entry (a run dir, or several = ensemble).
# Known test: held-out Kaggle leaf-disease images (disease IoU, severity). Pest-only tests: Tuta tomato and soybean
# photos, where true disease area is taken as 0, so every predicted disease pixel is severity inflation.
import os, json, argparse
import numpy as np, pandas as pd, cv2
import torch, torch.nn as nn, torch.nn.functional as F
import timm
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument('--root'); ap.add_argument('--cache'); ap.add_argument('--out')
ap.add_argument('--runs', nargs='+'); ap.add_argument('--name'); ap.add_argument('--encoder', default='fastvit_t8')
ap.add_argument('--max_photos', type=int, default=0)
A = ap.parse_args()
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
C = 3
meta = json.load(open(os.path.join(A.cache, 'cache.json'))); IDX = {i: k for k, i in enumerate(meta['ids'])}; H, W = meta['h'], meta['w']
IMG = np.load(os.path.join(A.cache, 'img.npy'), mmap_mode='r'); RAW = np.load(os.path.join(A.cache, 'raw.npy'), mmap_mode='r')
bt = pd.read_csv(os.path.join(A.root, 'splits', 'B_train.csv'))
va_ids = bt[bt.split == 'val'].key.tolist(); te_ids = bt[bt.split == 'test'].key.tolist()
MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)

class Net(nn.Module):
    def __init__(self, enc, n_cls, ch):
        super().__init__()
        self.enc = timm.create_model(enc, pretrained=False, features_only=True)
        chs = self.enc.feature_info.channels()
        self.lat = nn.ModuleList([nn.Conv2d(c, ch, 1) for c in chs])
        self.smooth = nn.ModuleList([nn.Sequential(nn.Conv2d(ch, ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch), nn.ReLU(inplace=True)) for _ in chs])
        self.head = nn.Sequential(nn.Conv2d(ch * len(chs), ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch), nn.ReLU(inplace=True), nn.Conv2d(ch, n_cls, 1))
        self.ew = nn.Parameter(torch.tensor(1.0)); self.eb = nn.Parameter(torch.tensor(0.0))
    def forward(self, x):
        H, W = x.shape[-2:]
        fs = self.enc(x); p = [l(f) for l, f in zip(self.lat, fs)]
        for k in range(len(p) - 2, -1, -1):
            p[k] = p[k] + F.interpolate(p[k + 1], size=p[k].shape[-2:], mode='bilinear', align_corners=False)
        p = [s(q) for s, q in zip(self.smooth, p)]
        p = [F.interpolate(q, size=p[0].shape[-2:], mode='bilinear', align_corners=False) for q in p]
        return F.interpolate(self.head(torch.cat(p, 1)), size=(H, W), mode='bilinear', align_corners=False)

models = []
for d in A.runs:
    m = Net(A.encoder, C, 96).to(dev); m.load_state_dict(torch.load(os.path.join(d, 'best.pt'), map_location=dev)); m.eval(); models.append(m)

def veg_mask(x):
    """vegetation (leaf area) from the excess-green index; same rule as the training cache"""
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    v = ((2 * g - r - b) > 0.05).astype(np.uint8)
    v = cv2.morphologyEx(v, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    return v.astype(bool)

def load_photo(p):
    im = Image.open(p).convert('RGB')
    if im.size[1] > im.size[0]: im = im.transpose(Image.Transpose.ROTATE_90)
    return np.asarray(im.resize((W, H), Image.BILINEAR), np.float32) / 255.0

@torch.no_grad()
def infer(x):
    xt = torch.from_numpy(((x - MEAN) / STD).transpose(2, 0, 1)).unsqueeze(0).to(dev)
    L, P = [], []
    for m in models:
        with torch.autocast(dev, dtype=torch.float16, enabled=dev == 'cuda'):
            lg = m(xt).float()[0]
        L.append(lg); P.append(lg.softmax(0))
    lg = torch.stack(L).mean(0); p = torch.stack(P).mean(0)
    return p.argmax(0).cpu().numpy(), (-torch.logsumexp(lg, 0)).cpu().numpy().astype(np.float32)

def pool(score, dis):
    n, lab = cv2.connectedComponents(dis.astype(np.uint8), connectivity=8)
    out = score.copy()
    if n > 1:
        s = np.bincount(lab.ravel(), weights=score.ravel(), minlength=n) / np.maximum(1, np.bincount(lab.ravel(), minlength=n))
        out[dis] = s[lab[dis]]
    return out

# thresholds: keep 95% of validation disease pixels (pixel score and region-pooled score)
vpx, vrg = [], []
for i in va_ids:
    x = np.asarray(IMG[IDX[i]], np.float32) / 255.0; raw = np.array(RAW[IDX[i]]); pr, e = infer(x); dis = pr == 2
    vpx.append(e[raw == 2]); vrg.append(pool(e, dis)[raw == 2])
T = {'px': float(np.quantile(np.concatenate(vpx), 0.95)), 'rg': float(np.quantile(np.concatenate(vrg), 0.95))}

def leaf_numbers(pr, e, leaf):
    dis = pr == 2; rg = pool(e, dis); area = max(1, int((leaf | dis).sum()))
    return dict(sev_raw=dis.sum() / area, sev_px=(dis & (e <= T['px'])).sum() / area, sev_rg=(dis & (rg <= T['rg'])).sum() / area,
                max_region_score=float(rg[dis].min()) if dis.any() else np.nan), dis, rg

rows = []
inter = {k: 0 for k in ('raw', 'px', 'rg')}; union = dict(inter)
for i in te_ids:
    x = np.asarray(IMG[IDX[i]], np.float32) / 255.0; raw = np.array(RAW[IDX[i]]); pr, e = infer(x)
    r, dis, rg = leaf_numbers(pr, e, raw >= 1); gt = raw == 2
    for k, d in (('raw', dis), ('px', dis & (e <= T['px'])), ('rg', dis & (rg <= T['rg']))):
        inter[k] += int((d & gt).sum()); union[k] += int((d | gt).sum())
    rows.append(dict(set='known_test', label='disease', key=i, true_sev=gt.sum() / max(1, int((raw >= 1).sum())), **r))
for name, csv, folder in (('tuta', 'B_tuta.csv', 'tuta'), ('soy', 'B_soy.csv', 'soy')):
    df = pd.read_csv(os.path.join(A.root, 'splits', csv))
    if A.max_photos: df = df.groupby('label').head(A.max_photos)
    for _, q in df.iterrows():
        x = load_photo(os.path.join(A.root, 'trackB', folder, q.key + '.jpg')); pr, e = infer(x)
        r, _, _ = leaf_numbers(pr, e, veg_mask(x))
        rows.append(dict(set=name, label=q.label, key=q.key, true_sev=0.0, **r))
R = pd.DataFrame(rows); R['name'] = A.name
os.makedirs(A.out, exist_ok=True); R.to_csv(os.path.join(A.out, f'{A.name}.csv'), index=False)
json.dump(dict(name=A.name, thresholds=T, disease_iou={k: inter[k] / max(1, union[k]) for k in inter}),
          open(os.path.join(A.out, f'{A.name}.json'), 'w'), indent=1)
print('eval done', A.name, T, flush=True)
