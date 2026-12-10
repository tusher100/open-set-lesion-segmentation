# Paper 4 - full-image evaluation of trained runs, pixel scores and region-pooled scores.
# One call evaluates one "entry": a single run dir, or several dirs averaged as an ensemble (--ens).
import os, sys, json, argparse, zlib, pickle
import numpy as np, pandas as pd, cv2
import torch, torch.nn as nn, torch.nn.functional as F
import timm
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve

ap = argparse.ArgumentParser()
ap.add_argument('--root'); ap.add_argument('--cache'); ap.add_argument('--out')
ap.add_argument('--runs', nargs='+'); ap.add_argument('--name'); ap.add_argument('--hold', default='miner')
ap.add_argument('--encoder', default='fastvit_t8')
A = ap.parse_args()
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
STRESS = ['miner', 'rust', 'phoma', 'cercospora']
KNOWN = [s for s in STRESS if s != A.hold]; CLASSES = ['background', 'leaf'] + KNOWN; C = len(CLASSES)

meta = json.load(open(os.path.join(A.cache, 'cache.json'))); IDX = {i: k for k, i in enumerate(meta['ids'])}
IMG = np.load(os.path.join(A.cache, 'img.npy'), mmap_mode='r'); RAW = np.load(os.path.join(A.cache, 'raw.npy'), mmap_mode='r')
masked = pd.read_csv(os.path.join(A.root, 'meta', 'bracol_masked.csv')).set_index('id')
split = pd.read_csv(os.path.join(A.root, 'splits', f'A_{A.hold}.csv')); pix = split[split.level == 'pixel']
va_ids = pix[pix.split == 'val'].id.tolist()
te_known = pix[(pix.split == 'test') & (pix.role == 'known')].id.tolist()
te_unk = pix[(pix.split == 'test') & (pix.role == 'unknown')].id.tolist()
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

@torch.no_grad()
def infer(i):
    x = (np.asarray(IMG[IDX[i]], np.float32) / 255.0 - MEAN) / STD
    xt = torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0).to(dev)
    L, P = [], []
    for m in models:
        with torch.autocast(dev, dtype=torch.float16, enabled=dev == 'cuda'):
            lg = m(xt).float()[0]
        L.append(lg); P.append(lg.softmax(0))
    lg = torch.stack(L).mean(0); p = torch.stack(P).mean(0)
    pr = p.argmax(0)
    sc = {'energy': -torch.logsumexp(lg, 0), 'entropy': -(p * p.clamp_min(1e-8).log()).sum(0), 'msp': 1 - p.max(0).values}
    return pr.cpu().numpy(), {k: v.cpu().numpy().astype(np.float32) for k, v in sc.items()}

def pool(score, dis):
    """region pooling: every pixel of a predicted-disease connected region gets the region's mean score"""
    n, lab = cv2.connectedComponents(dis.astype(np.uint8), connectivity=8)
    if n <= 1: return score.copy(), lab, np.zeros(0)
    s = np.bincount(lab.ravel(), weights=score.ravel(), minlength=n) / np.maximum(1, np.bincount(lab.ravel(), minlength=n))
    out = score.copy(); out[dis] = s[lab[dis]]
    return out, lab, s

SC = ['energy', 'entropy', 'msp']
def run(ids, unk):
    recs = []
    for i in ids:
        raw = np.array(RAW[IDX[i]]); pr, sc = infer(i); dis = pr >= 2
        r2 = np.random.RandomState(zlib.crc32(str(i).encode()))
        ys, xs = np.nonzero(raw == 2); k = min(len(ys), 3000)
        q = r2.choice(len(ys), k, replace=False) if k else np.zeros(0, int)
        rec = dict(id=i, leaf_px=int((raw >= 1).sum()), sym_px=int((raw == 2).sum()), pred_leaf=int((pr >= 1).sum()))
        y = raw[ys[q], xs[q]]; rec['sym_pred_dis'] = dis[ys[q], xs[q]]
        regions = []
        for s in SC:
            pooled, lab, rs = pool(sc[s], dis)
            rec[f'px_{s}'] = sc[s][ys[q], xs[q]]; rec[f'rg_{s}'] = pooled[ys[q], xs[q]]
            rec[f'dis_{s}'] = sc[s][dis]; rec[f'disrg_{s}'] = pooled[dis]
            if s == 'energy' and len(rs) > 1:
                sym = np.bincount(lab.ravel(), weights=(raw == 2).ravel().astype(np.float64), minlength=len(rs))
                area = np.bincount(lab.ravel(), minlength=len(rs))
                regions = [dict(score=float(rs[j]), area=int(area[j]), sym_frac=float(sym[j] / area[j])) for j in range(1, len(rs))]
        rec['regions'] = regions
        st = masked.loc[i, 'stress']; yl = raw.astype(np.int64)
        if (raw == 2).any(): yl[raw == 2] = CLASSES.index(st) if st in KNOWN else 255
        v = yl != 255
        rec['conf'] = np.bincount(yl[v] * C + pr[v], minlength=C * C).reshape(C, C)
        recs.append(rec)
    return recs

res = dict(name=A.name, runs=A.runs, val=run(va_ids, False), test_known=run(te_known, False), test_unk=run(te_unk, True))
os.makedirs(A.out, exist_ok=True)
pickle.dump(res, open(os.path.join(A.out, f'{A.name}.pkl'), 'wb'))
print('eval done', A.name, flush=True)
