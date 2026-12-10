# Paper 4 - notebook 06 evaluation: segmenter energy + DINOv2 patch-feature distance to the known-lesion memory bank.
# Scores per pixel: energy, knn (1 - mean top-k cosine similarity of the DINOv2 patch to known-lesion training patches),
# and fusion (z(energy) + z(knn), z from validation known-lesion pixels); each also region-pooled.
import os, sys, json, argparse, zlib, pickle
import numpy as np, pandas as pd, cv2
import torch, torch.nn as nn, torch.nn.functional as F
import timm
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve

ap = argparse.ArgumentParser()
ap.add_argument('--root'); ap.add_argument('--cache'); ap.add_argument('--out')
ap.add_argument('--runs', nargs='+'); ap.add_argument('--name'); ap.add_argument('--hold', default='miner')
ap.add_argument('--encoder', default='fastvit_t8')
ap.add_argument('--dino', default=os.environ.get('P4_DINO', 'vit_base_patch14_dinov2.lvd142m')); ap.add_argument('--k', type=int, default=3)
A = ap.parse_args()
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
STRESS = ['miner', 'rust', 'phoma', 'cercospora']
KNOWN = [s for s in STRESS if s != A.hold]; CLASSES = ['background', 'leaf'] + KNOWN; C = len(CLASSES)

meta = json.load(open(os.path.join(A.cache, 'cache.json'))); IDX = {i: k for k, i in enumerate(meta['ids'])}
IMG = np.load(os.path.join(A.cache, 'img.npy'), mmap_mode='r'); RAW = np.load(os.path.join(A.cache, 'raw.npy'), mmap_mode='r')
masked = pd.read_csv(os.path.join(A.root, 'meta', 'bracol_masked.csv')).set_index('id')
split = pd.read_csv(os.path.join(A.root, 'splits', f'A_{A.hold}.csv')); pix = split[split.level == 'pixel']
tr_ids = pix[pix.split == 'train'].id.tolist(); va_ids = pix[pix.split == 'val'].id.tolist()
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


class QuickGELU(nn.Module):
    """x*sigmoid(1.702x): INT8-exportable GELU (used when P4_QUICKGELU=1)"""
    def forward(self, x): return x * torch.sigmoid(1.702 * x)
def quick_gelu(m):
    for name, ch in m.named_children():
        if 'gelu' in type(ch).__name__.lower(): setattr(m, name, QuickGELU())
        else: quick_gelu(ch)
models = []
for d in A.runs:
    m = Net(A.encoder, C, 96)
    if os.environ.get('P4_QUICKGELU') == '1': quick_gelu(m)
    m = m.to(dev); m.load_state_dict(torch.load(os.path.join(d, 'best.pt'), map_location=dev)); m.eval(); models.append(m)

# ---- DINOv2 memory bank of known-lesion patches (training leaves only; no unknown-stress pixel is used)
DW, DH = int(os.environ.get('P4_DW', 896)), int(os.environ.get('P4_DH', 448)); PS = 14
dino = timm.create_model(A.dino, pretrained=os.environ.get('P4_DINO_PRETRAINED', '1') == '1', dynamic_img_size=True).to(dev).eval()
@torch.no_grad()
def dfeat(i):
    x = np.asarray(IMG[IDX[i]], np.float32) / 255.0
    x = cv2.resize(x, (DW, DH), interpolation=cv2.INTER_AREA)
    xt = torch.from_numpy(((x - MEAN) / STD).transpose(2, 0, 1)).unsqueeze(0).to(dev)
    with torch.autocast(dev, dtype=torch.float16, enabled=dev == 'cuda'):
        t = dino.forward_features(xt)[0, dino.num_prefix_tokens:].float()
    return F.normalize(t, dim=1).reshape(DH // PS, DW // PS, -1)
def lab_of(i):
    raw = np.array(RAW[IDX[i]]); st = masked.loc[i, 'stress']; y = raw.astype(np.int64)
    if (raw == 2).any(): y[raw == 2] = CLASSES.index(st) if st in KNOWN else 255
    return y
bank = []
for i in tr_ids:
    y = lab_of(i); f = dfeat(i); gh, gw = f.shape[:2]
    les = cv2.resize(((y >= 2) & (y != 255)).astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA)
    sel = torch.from_numpy(les > 0.5).to(dev)
    if sel.any(): bank.append(f[sel])
BANK = torch.cat(bank).half() if bank else torch.zeros(1, 768, device=dev).half()
@torch.no_grad()
def knn_map(i, out_hw):
    f = dfeat(i); gh, gw, c = f.shape
    sim = (f.reshape(-1, c).half() @ BANK.T).float()
    s = 1 - sim.topk(min(A.k, sim.shape[1]), dim=1).values.mean(1)
    s = F.interpolate(s.reshape(1, 1, gh, gw), size=out_hw, mode='bilinear', align_corners=False)[0, 0]
    return s.cpu().numpy().astype(np.float32)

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
    sc = {'energy': (-torch.logsumexp(lg, 0)).cpu().numpy().astype(np.float32), 'knn': knn_map(i, tuple(pr.shape))}
    return pr.cpu().numpy(), sc

# z-normalisation of each score on validation known-lesion pixels (for fusion)
_zs = {'energy': [], 'knn': []}
for i in va_ids:
    raw = np.array(RAW[IDX[i]]); _, sc = infer(i)
    for k in _zs: _zs[k].append(sc[k][raw == 2])
Z = {k: (float(np.concatenate(v).mean()), float(np.concatenate(v).std() + 1e-6)) for k, v in _zs.items()}
_infer0 = infer
def infer(i):
    pr, sc = _infer0(i)
    sc['fusion'] = (sc['energy'] - Z['energy'][0]) / Z['energy'][1] + (sc['knn'] - Z['knn'][0]) / Z['knn'][1]
    return pr, sc

def pool(score, dis):
    """region pooling: every pixel of a predicted-disease connected region gets the region's mean score"""
    n, lab = cv2.connectedComponents(dis.astype(np.uint8), connectivity=8)
    if n <= 1: return score.copy(), lab, np.zeros(0)
    s = np.bincount(lab.ravel(), weights=score.ravel(), minlength=n) / np.maximum(1, np.bincount(lab.ravel(), minlength=n))
    out = score.copy(); out[dis] = s[lab[dis]]
    return out, lab, s

SC = ['energy', 'knn', 'fusion']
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
        if unk and len(DUMP) < int(os.environ.get('P4_DUMP', 0)):
            img = np.asarray(IMG[IDX[i]])
            DUMP.append(dict(id=i, img=img[::2, ::2].copy(), raw=raw[::2, ::2].copy(), pr=pr[::2, ::2].astype(np.uint8),
                             **{s: sc[s][::2, ::2].astype(np.float16) for s in SC}))
        recs.append(rec)
    return recs
DUMP = []

import time as _time
_x = torch.zeros(1, 3, DH, DW, device=dev)
for _ in range(3):
    with torch.no_grad(), torch.autocast(dev, dtype=torch.float16, enabled=dev == 'cuda'): dino.forward_features(_x)
if dev == 'cuda': torch.cuda.synchronize()
_t = _time.time()
for _ in range(10):
    with torch.no_grad(), torch.autocast(dev, dtype=torch.float16, enabled=dev == 'cuda'): dino.forward_features(_x)
if dev == 'cuda': torch.cuda.synchronize()
DINO_MS = (_time.time() - _t) / 10 * 1000
res = dict(dump=None, name=A.name, runs=A.runs, dino=A.dino, k=A.k, dino_ms=DINO_MS, val=run(va_ids, False), test_known=run(te_known, False), test_unk=run(te_unk, True))
os.makedirs(A.out, exist_ok=True)
res['dump'] = DUMP
pickle.dump(res, open(os.path.join(A.out, f'{A.name}.pkl'), 'wb'))
print('eval done', A.name, flush=True)
