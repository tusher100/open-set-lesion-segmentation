# Paper 4 - notebook 11: Track B with DINOv2 lesion-novelty fusion.
# Every run in --runs is scored separately (not an ensemble). The DINOv2 kNN map does not depend on the segmenter, so it is
# computed once per photo and shared. Memory bank: DINOv2 ViT-S/14 patches of disease pixels on the Track B training images.
# Known test: held-out Kaggle leaf-disease images. Pest-only tests: Tuta tomato and soybean photos (true disease area 0).
import os, json, argparse, time
import numpy as np, pandas as pd, cv2
import torch, torch.nn as nn, torch.nn.functional as F
import timm
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument('--root'); ap.add_argument('--cache'); ap.add_argument('--out')
ap.add_argument('--runs', nargs='+'); ap.add_argument('--name'); ap.add_argument('--encoder', default='fastvit_t8')
ap.add_argument('--dino', default='vit_small_patch14_dinov2.lvd142m'); ap.add_argument('--k', type=int, default=3)
ap.add_argument('--max_photos', type=int, default=0)
A = ap.parse_args()
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
C = 3
meta = json.load(open(os.path.join(A.cache, 'cache.json'))); IDX = {i: k for k, i in enumerate(meta['ids'])}; H, W = meta['h'], meta['w']
IMG = np.load(os.path.join(A.cache, 'img.npy'), mmap_mode='r'); RAW = np.load(os.path.join(A.cache, 'raw.npy'), mmap_mode='r')
bt = pd.read_csv(os.path.join(A.root, 'splits', 'B_train.csv'))
tr_ids = bt[bt.split == 'train'].key.tolist(); va_ids = bt[bt.split == 'val'].key.tolist(); te_ids = bt[bt.split == 'test'].key.tolist()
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

NAMES = [os.path.basename(d.rstrip('/')) for d in A.runs]
models = []
for d in A.runs:
    m = Net(A.encoder, C, 96).to(dev); m.load_state_dict(torch.load(os.path.join(d, 'best.pt'), map_location=dev)); m.eval(); models.append(m)

# ---- DINOv2 bank of known-disease patches (Track B training split only)
DW, DH = int(os.environ.get('P4_DW', 896)), int(os.environ.get('P4_DH', 448)); PS = 14
DW, DH = DW // PS * PS, DH // PS * PS
dino = timm.create_model(A.dino, pretrained=os.environ.get('P4_DINO_PRETRAINED', '1') == '1', dynamic_img_size=True).to(dev).eval()
@torch.no_grad()
def dfeat(x):
    xr = cv2.resize(x, (DW, DH), interpolation=cv2.INTER_AREA)
    xt = torch.from_numpy(((xr - MEAN) / STD).transpose(2, 0, 1)).unsqueeze(0).to(dev)
    with torch.autocast(dev, dtype=torch.float16, enabled=dev == 'cuda'):
        t = dino.forward_features(xt)[0, dino.num_prefix_tokens:].float()
    return F.normalize(t, dim=1).reshape(DH // PS, DW // PS, -1)
bank = []
for i in tr_ids:
    x = np.asarray(IMG[IDX[i]], np.float32) / 255.0; raw = np.array(RAW[IDX[i]]); f = dfeat(x); gh, gw = f.shape[:2]
    les = cv2.resize((raw == 2).astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA)
    sel = torch.from_numpy(les > 0.5).to(dev)
    if sel.any(): bank.append(f[sel])
BANK = torch.cat(bank).half()
print('bank patches', BANK.shape[0], flush=True)
@torch.no_grad()
def knn_map(x):
    f = dfeat(x); gh, gw, c = f.shape
    sim = (f.reshape(-1, c).half() @ BANK.T).float()
    s = 1 - sim.topk(min(A.k, sim.shape[1]), dim=1).values.mean(1)
    return F.interpolate(s.reshape(1, 1, gh, gw), size=(H, W), mode='bilinear', align_corners=False)[0, 0].cpu().numpy().astype(np.float32)

@torch.no_grad()
def infer(x):
    """per model: (prediction, energy); plus the shared kNN map"""
    xt = torch.from_numpy(((x - MEAN) / STD).transpose(2, 0, 1)).unsqueeze(0).to(dev); out = []
    for m in models:
        with torch.autocast(dev, dtype=torch.float16, enabled=dev == 'cuda'):
            lg = m(xt).float()[0]
        out.append((lg.argmax(0).cpu().numpy(), (-torch.logsumexp(lg, 0)).cpu().numpy().astype(np.float32)))
    return out, knn_map(x)

def pool(score, dis):
    n, lab = cv2.connectedComponents(dis.astype(np.uint8), connectivity=8); out = score.copy()
    if n > 1:
        s = np.bincount(lab.ravel(), weights=score.ravel(), minlength=n) / np.maximum(1, np.bincount(lab.ravel(), minlength=n))
        out[dis] = s[lab[dis]]
    return out

# ---- per model: z of energy and kNN on validation disease pixels, then guard thresholds (keep 95% of validation disease pixels)
val = [(np.asarray(IMG[IDX[i]], np.float32) / 255.0, np.array(RAW[IDX[i]])) for i in va_ids]
vout = [infer(x) for x, _ in val]
Z, T = [], []
for j in range(len(models)):
    e = np.concatenate([o[j][1][r == 2] for (o, kn), (_, r) in zip(vout, val)]); kk = np.concatenate([kn[r == 2] for (o, kn), (_, r) in zip(vout, val)])
    z = dict(e=(float(e.mean()), float(e.std() + 1e-6)), k=(float(kk.mean()), float(kk.std() + 1e-6))); Z.append(z)
    t = {}
    for sname in ('energy', 'fusion'):
        rg = []
        for (o, kn), (_, r) in zip(vout, val):
            pr, en = o[j]; sc = en if sname == 'energy' else (en - z['e'][0]) / z['e'][1] + (kn - z['k'][0]) / z['k'][1]
            rg.append(pool(sc, pr == 2)[r == 2])
        t[sname] = float(np.quantile(np.concatenate(rg), 0.95))
    T.append(t)
del val, vout

def veg_mask(x):
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    v = ((2 * g - r - b) > 0.05).astype(np.uint8)
    return cv2.morphologyEx(v, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)).astype(bool)
def load_photo(p):
    im = Image.open(p).convert('RGB')
    if im.size[1] > im.size[0]: im = im.transpose(Image.Transpose.ROTATE_90)
    return np.asarray(im.resize((W, H), Image.BILINEAR), np.float32) / 255.0

def numbers(j, pr, en, kn, leaf):
    z = Z[j]; dis = pr == 2; area = max(1, int((leaf | dis).sum()))
    fu = (en - z['e'][0]) / z['e'][1] + (kn - z['k'][0]) / z['k'][1]
    ke, kf = dis & (pool(en, dis) <= T[j]['energy']), dis & (pool(fu, dis) <= T[j]['fusion'])
    return dict(sev_raw=dis.sum() / area, sev_energy_rg=ke.sum() / area, sev_fusion_rg=kf.sum() / area), (dis, ke, kf)

rows = []; inter = {(j, k): 0 for j in range(len(models)) for k in ('raw', 'energy', 'fusion')}; union = dict(inter)
t0 = time.time()
for i in te_ids:
    x = np.asarray(IMG[IDX[i]], np.float32) / 255.0; raw = np.array(RAW[IDX[i]]); outs, kn = infer(x); gt = raw == 2
    for j, (pr, en) in enumerate(outs):
        r, masks = numbers(j, pr, en, kn, raw >= 1)
        for k, d in zip(('raw', 'energy', 'fusion'), masks): inter[(j, k)] += int((d & gt).sum()); union[(j, k)] += int((d | gt).sum())
        rows.append(dict(run=NAMES[j], set='known_test', label='disease', key=i, true_sev=gt.sum() / max(1, int((raw >= 1).sum())), **r))
for name, csv, folder in (('tuta', 'B_tuta.csv', 'tuta'), ('soy', 'B_soy.csv', 'soy')):
    df = pd.read_csv(os.path.join(A.root, 'splits', csv))
    if A.max_photos: df = df.groupby('label').head(A.max_photos)
    for _, q in df.iterrows():
        x = load_photo(os.path.join(A.root, 'trackB', folder, q.key + '.jpg')); outs, kn = infer(x); leaf = veg_mask(x)
        for j, (pr, en) in enumerate(outs):
            r, _ = numbers(j, pr, en, kn, leaf)
            rows.append(dict(run=NAMES[j], set=name, label=q.label, key=q.key, true_sev=0.0, **r))
    print(name, 'done', round((time.time() - t0) / 60, 1), 'min', flush=True)
R = pd.DataFrame(rows)
os.makedirs(A.out, exist_ok=True); R.to_csv(os.path.join(A.out, f'{A.name}.csv'), index=False)
json.dump(dict(name=A.name, runs=NAMES, z=Z, thresholds=T, bank=int(BANK.shape[0]),
               disease_iou={f'{NAMES[j]}/{k}': inter[(j, k)] / max(1, union[(j, k)]) for (j, k) in inter}),
          open(os.path.join(A.out, f'{A.name}.json'), 'w'), indent=1)
print('eval done', A.name, flush=True)
