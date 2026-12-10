# Paper 4 - one training run for notebook 02 (written to disk by the notebook, launched once per GPU job).
# methods: closed (CE+Dice), mix (pdos or draem per photo), draem (DRAEM-style Perlin texture outliers + energy loss), pdos (plant-damage outliers + energy loss)
import os, sys, json, time, math, random, argparse, zlib
import numpy as np, pandas as pd, cv2
import torch, torch.nn as nn, torch.nn.functional as F
import timm

ap = argparse.ArgumentParser()
ap.add_argument('--root'); ap.add_argument('--cache'); ap.add_argument('--out')
ap.add_argument('--hold', default='miner'); ap.add_argument('--method', default='closed')
ap.add_argument('--seed', type=int, default=0); ap.add_argument('--epochs', type=int, default=60)
ap.add_argument('--encoder', default='fastvit_t8'); ap.add_argument('--pretrained', type=int, default=1)
ap.add_argument('--batch', type=int, default=8); ap.add_argument('--lr', type=float, default=6e-4)
ap.add_argument('--syn_p', type=float, default=0.5); ap.add_argument('--lam', type=float, default=0.2)
ap.add_argument('--workers', type=int, default=2)
A = ap.parse_args()

STRESS = ['miner', 'rust', 'phoma', 'cercospora']
KNOWN = [s for s in STRESS if s != A.hold]
CLASSES = ['background', 'leaf'] + KNOWN
C = len(CLASSES)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
random.seed(A.seed); np.random.seed(A.seed); torch.manual_seed(A.seed)
os.makedirs(A.out, exist_ok=True)

meta = json.load(open(os.path.join(A.cache, 'cache.json')))
IDX = {i: k for k, i in enumerate(meta['ids'])}
H, W = meta['h'], meta['w']
IMG = np.load(os.path.join(A.cache, 'img.npy'), mmap_mode='r')     # N,H,W,3 uint8
RAW = np.load(os.path.join(A.cache, 'raw.npy'), mmap_mode='r')     # N,H,W uint8 (0 bg, 1 leaf, 2 symptom)
masked = pd.read_csv(os.path.join(A.root, 'meta', 'bracol_masked.csv')).set_index('id')
split = pd.read_csv(os.path.join(A.root, 'splits', f'A_{A.hold}.csv'))
pix = split[split.level == 'pixel']
tr_ids = pix[pix.split == 'train'].id.tolist(); va_ids = pix[pix.split == 'val'].id.tolist()
te_known = pix[(pix.split == 'test') & (pix.role == 'known')].id.tolist()
te_unk = pix[(pix.split == 'test') & (pix.role == 'unknown')].id.tolist()
MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)

def to_label(raw, i):
    st = masked.loc[i, 'stress']; lab = raw.astype(np.int64)
    if (raw == 2).any(): lab[raw == 2] = CLASSES.index(st) if st in KNOWN else 255
    return lab

# ---------------------------------------------------------------- outlier synthesis
def soft(m, rng):
    k = int(rng.choice([0, 3, 5, 9]))
    return cv2.GaussianBlur(m, (k, k), 0) if k else m

def blob(h, w, rng, r):
    """irregular blob of radius ~r centred in an (h, w) canvas-sized float mask"""
    m = np.zeros((h, w), np.float32)
    cy, cx = rng.integers(0, h), rng.integers(0, w)
    n = rng.integers(6, 12); ang = np.sort(rng.uniform(0, 2 * np.pi, n))
    rr = r * rng.uniform(0.5, 1.3, n)
    pts = np.stack([cx + rr * np.cos(ang), cy + rr * np.sin(ang)], 1).astype(np.int32)
    cv2.fillPoly(m, [pts], 1.0)
    return m, (cy, cx)

def pick_point(where, rng):
    ys, xs = np.nonzero(where)
    if len(ys) == 0: return None
    k = rng.integers(len(ys)); return int(ys[k]), int(xs[k])

def pdos(x, raw, rng):
    """x float HxWx3 in [0,1], raw 0/1/2. Draws 1-4 plant-like damages on healthy leaf area.
    returns new x, outlier mask (bool), and pixels to relabel as background (bool)."""
    leaf = raw == 1
    out = np.zeros(raw.shape, bool); bg = np.zeros(raw.shape, bool)
    bgcol = x[raw == 0].mean(0) if (raw == 0).any() else np.array([0.1, 0.1, 0.1], np.float32)
    edge = (cv2.morphologyEx(leaf.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8)) > 0) & leaf
    s = min(raw.shape) / 512.0
    for _ in range(rng.integers(1, 6)):
        kind = rng.choice(['hole', 'chew', 'mine', 'tear', 'bleach'], p=[0.2, 0.2, 0.3, 0.1, 0.2])
        m = np.zeros(raw.shape, np.float32)
        if kind in ('hole', 'chew'):
            p = pick_point(edge if kind == 'chew' else leaf, rng)
            if p is None: continue
            r = rng.uniform(10, 60) * s
            n = rng.integers(6, 12); ang = np.sort(rng.uniform(0, 2 * np.pi, n)); rr = r * rng.uniform(0.5, 1.3, n)
            pts = np.stack([p[1] + rr * np.cos(ang), p[0] + rr * np.sin(ang)], 1).astype(np.int32)
            cv2.fillPoly(m, [pts], 1.0)
            inner = (cv2.erode(m, np.ones((3, 3), np.uint8), iterations=int(rng.integers(1, 4) * s + 1)) > 0.5) & leaf
            rim = (m > 0.5) & leaf & ~inner
            col = np.array([rng.uniform(0.25, 0.55), rng.uniform(0.18, 0.4), rng.uniform(0.05, 0.2)], np.float32)
            x[inner] = bgcol + rng.normal(0, 0.02, 3).astype(np.float32)
            a = rng.uniform(0.5, 1.0); x[rim] = (1 - a) * x[rim] + a * col
            bg |= inner; out |= rim
            continue
        if kind == 'mine':
            p = pick_point(leaf, rng)
            if p is None: continue
            y0, x0 = p; th = rng.uniform(0, 2 * np.pi); wd = rng.uniform(3, 6) * s; L = int(rng.integers(25, 90))
            for t in range(L):
                th += rng.normal(0, 0.35); step = rng.uniform(3, 7) * s
                y1, x1 = y0 + step * np.sin(th), x0 + step * np.cos(th)
                cv2.line(m, (int(x0), int(y0)), (int(x1), int(y1)), 1.0, max(1, int(wd)))
                y0, x0 = y1, x1; wd = min(wd * rng.uniform(1.0, 1.05), 22 * s)
            if rng.random() < 0.4:   # blotch end (coffee miner style)
                cv2.circle(m, (int(x0), int(y0)), int(rng.uniform(15, 60) * s), 1.0, -1)
            col = rng.choice(4)
            col = [np.array([0.82, 0.8, 0.65]), np.array([0.55, 0.42, 0.22]), np.array([0.7, 0.62, 0.4]), np.array([0.35, 0.25, 0.12])][col]
            col = (col * rng.uniform(0.85, 1.15, 3)).astype(np.float32)
        elif kind == 'tear':
            p = pick_point(edge, rng)
            if p is None: continue
            th = rng.uniform(0, 2 * np.pi); L = rng.uniform(20, 120) * s
            y0, x0 = p
            pts = [(int(x0), int(y0))]
            for _ in range(6):
                th += rng.normal(0, 0.3); x0 += L / 6 * np.cos(th); y0 += L / 6 * np.sin(th); pts.append((int(x0), int(y0)))
            cv2.polylines(m, [np.array(pts, np.int32)], False, 1.0, max(1, int(rng.uniform(1, 4) * s)))
            col = bgcol
        else:  # bleach
            p = pick_point(leaf, rng)
            if p is None: continue
            r = rng.uniform(20, 90) * s
            n = rng.integers(6, 12); ang = np.sort(rng.uniform(0, 2 * np.pi, n)); rr = r * rng.uniform(0.5, 1.3, n)
            pts = np.stack([p[1] + rr * np.cos(ang), p[0] + rr * np.sin(ang)], 1).astype(np.int32)
            cv2.fillPoly(m, [pts], 1.0)
            g = x.mean(2, keepdims=True)
            tgt = np.clip(0.5 * x + 0.5 * g + rng.uniform(0.15, 0.4), 0, 1) * np.array([1.0, 1.0, rng.uniform(0.6, 0.95)], np.float32)
            m = soft(m, rng) * (leaf.astype(np.float32)); a = rng.uniform(0.3, 1.0)
            x = x * (1 - a * m[..., None]) + tgt * (a * m[..., None])
            out |= (m * a > 0.25); continue
        m = soft(m, rng) * leaf.astype(np.float32); a = rng.uniform(0.4, 1.0)
        tex = col + rng.normal(0, 0.03, x.shape).astype(np.float32)
        x = x * (1 - a * m[..., None]) + tex * (a * m[..., None])
        out |= (m * a > 0.25)
    return np.clip(x, 0, 1).astype(np.float32), out & ~bg, bg

def perlin(h, w, rng):
    sc = 2 ** int(rng.integers(0, 6))
    gh, gw = max(2, h // (8 * sc)), max(2, w // (8 * sc))
    n = cv2.resize(rng.standard_normal((gh, gw)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    n2 = cv2.resize(rng.standard_normal((gh * 2, gw * 2)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    return n + 0.5 * n2

def draem(x, raw, rng, tex_ids):
    """DRAEM-style: Perlin-threshold mask on leaf, filled with an augmented texture crop from another training photo
    (no DTD download allowed in notebooks, so textures come from the training set itself)."""
    leaf = raw == 1
    m = (perlin(*raw.shape, rng) > rng.uniform(0.9, 1.6)).astype(np.float32) * leaf
    if m.sum() < 30: return x, np.zeros(raw.shape, bool), np.zeros(raw.shape, bool)
    tex_ids = [i for i in tex_ids if i in IDX]; j = IDX[tex_ids[rng.integers(len(tex_ids))]]
    t = np.asarray(IMG[j], np.float32) / 255.0
    t = np.rot90(t, int(rng.integers(0, 4)))
    t = cv2.resize(np.ascontiguousarray(t), (raw.shape[1], raw.shape[0]))
    op = rng.choice(['jit', 'sol', 'post', 'inv'])
    if op == 'jit': t = np.clip(t * rng.uniform(0.5, 1.5, 3) + rng.uniform(-0.2, 0.2), 0, 1)
    elif op == 'sol': t = np.where(t > 0.5, 1 - t, t)
    elif op == 'post': t = np.floor(t * 4) / 4
    else: t = 1 - t
    beta = rng.uniform(0.0, 0.8)   # DRAEM opacity
    mm = m[..., None]
    x = x * (1 - mm) + ((1 - beta) * t + beta * x) * mm
    return np.clip(x, 0, 1).astype(np.float32), m > 0.5, np.zeros(raw.shape, bool)

class Seg(torch.utils.data.Dataset):
    def __init__(self, ids, train): self.ids, self.train = ids, train
    def __len__(self): return len(self.ids)
    def __getitem__(self, k):
        i = self.ids[k]; j = IDX[i]
        x = np.asarray(IMG[j], np.float32) / 255.0; raw = np.array(RAW[j]); y = to_label(raw, i)
        out = np.zeros(raw.shape, bool)
        if self.train:
            rng = np.random.default_rng((A.seed * 1_000_003 + k * 7919 + random.getrandbits(30)) % 2**32)
            if A.method != 'closed' and rng.random() < A.syn_p:
                m_ = A.method if A.method != 'mix' else ('pdos' if rng.random() < 0.5 else 'draem')
                if m_ == 'pdos': x, out, bg = pdos(x.copy(), raw, rng)
                else: x, out, bg = draem(x.copy(), raw, rng, tr_ids)
                y[bg] = 0; y[out] = 255
            if rng.random() < 0.5: x, y, out = x[:, ::-1], y[:, ::-1], out[:, ::-1]
            if rng.random() < 0.5: x, y, out = x[::-1], y[::-1], out[::-1]
            x = np.clip((x - 0.5) * rng.uniform(0.8, 1.2) + 0.5 + rng.uniform(-0.1, 0.1), 0, 1)
            x = x * rng.uniform(0.9, 1.1, 3).astype(np.float32)
        x = (np.clip(x, 0, 1) - MEAN) / STD
        return (torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1), dtype=np.float32)),
                torch.from_numpy(np.ascontiguousarray(y)), torch.from_numpy(np.ascontiguousarray(out)))

# ---------------------------------------------------------------- model (same as notebook 01)
class Net(nn.Module):
    def __init__(self, enc, n_cls, ch, pretrained):
        super().__init__()
        self.enc = timm.create_model(enc, pretrained=pretrained, features_only=True)
        chs = self.enc.feature_info.channels()
        self.lat = nn.ModuleList([nn.Conv2d(c, ch, 1) for c in chs])
        self.smooth = nn.ModuleList([nn.Sequential(nn.Conv2d(ch, ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch), nn.ReLU(inplace=True)) for _ in chs])
        self.head = nn.Sequential(nn.Conv2d(ch * len(chs), ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch), nn.ReLU(inplace=True), nn.Conv2d(ch, n_cls, 1))
        self.ew = nn.Parameter(torch.tensor(1.0)); self.eb = nn.Parameter(torch.tensor(0.0))   # energy logistic (VOS-style)
    def forward(self, x):
        H, W = x.shape[-2:]
        fs = self.enc(x); p = [l(f) for l, f in zip(self.lat, fs)]
        for k in range(len(p) - 2, -1, -1):
            p[k] = p[k] + F.interpolate(p[k + 1], size=p[k].shape[-2:], mode='bilinear', align_corners=False)
        p = [s(q) for s, q in zip(self.smooth, p)]
        p = [F.interpolate(q, size=p[0].shape[-2:], mode='bilinear', align_corners=False) for q in p]
        return F.interpolate(self.head(torch.cat(p, 1)), size=(H, W), mode='bilinear', align_corners=False)

def dice_loss(lg, y):
    valid = y != 255; p = lg.softmax(1) * valid[:, None]
    oh = F.one_hot(y.clamp(0, C - 1), C).permute(0, 3, 1, 2).float() * valid[:, None]
    inter = (p * oh).sum((0, 2, 3)); den = p.sum((0, 2, 3)) + oh.sum((0, 2, 3))
    return (1 - (2 * inter + 1) / (den + 1))[2:].mean()

def energy_loss(model, lg, y, out, n=20000):
    """logistic loss on negative energy: inlier pixels (labelled, known) vs synthetic outlier pixels, balanced samples"""
    s = torch.logsumexp(lg, 1)                    # = -energy; high = in-distribution
    sin = s[y != 255]; sout = s[out]
    if sout.numel() < 50: return lg.new_zeros(())
    sin = sin[torch.randint(0, sin.numel(), (n,), device=s.device)]
    sout = sout[torch.randint(0, sout.numel(), (n,), device=s.device)]
    z = model.ew * torch.cat([sin, sout]) + model.eb
    t = torch.cat([torch.ones(n, device=s.device), torch.zeros(n, device=s.device)])
    return F.binary_cross_entropy_with_logits(z, t)

ap2 = os.environ.get('P4_PREVIEW')
if ap2:   # write a figure of synthetic damage and stop
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    rng = np.random.default_rng(0); ids = [i for i in tr_ids if masked.loc[i, 'stress'] == 'healthy'][:3] or tr_ids[:3]
    plt.rcParams.update({'font.size': 7, 'font.family': 'DejaVu Sans', 'pdf.fonttype': 42})
    fig, ax = plt.subplots(len(ids), 3, figsize=(190 / 25.4, 1.25 * len(ids) + 0.2)); ax = np.atleast_2d(ax)
    for r, i in enumerate(ids):
        x = np.asarray(IMG[IDX[i]], np.float32) / 255.0; raw = np.array(RAW[IDX[i]])
        for _ in range(20):   # figure only: redraw until each example shows a visible outlier
            xp, op, _ = pdos(x.copy(), raw, rng)
            if op.mean() > 0.002: break
        for _ in range(20):
            xd, od, _ = draem(x.copy(), raw, rng, tr_ids)
            if od.mean() > 0.002: break
        U8 = lambda a: np.ascontiguousarray((np.clip(a, 0, 1) * 255).astype(np.uint8))
        ax[r, 0].imshow(U8(x), interpolation='none'); ax[r, 1].imshow(U8(xp), interpolation='none'); ax[r, 1].contour(op, [0.5], colors='cyan', linewidths=0.5)
        ax[r, 2].imshow(U8(xd), interpolation='none'); ax[r, 2].contour(od, [0.5], colors='cyan', linewidths=0.5)
    for c, t in enumerate(['Healthy training leaf', 'Plant-specific damage (PDOS)', 'Generic texture outliers (DRAEM-style)']): ax[0, c].set_title(t)
    for a in ax.ravel(): a.set_xticks([]); a.set_yticks([])
    fig.text(0.5, 0.012, 'Cyan outline: pixels labelled as synthetic outlier for the energy loss.', ha='center', fontsize=6.5)
    plt.tight_layout(rect=(0, 0.05, 1, 1)); plt.savefig(ap2, dpi=300); plt.savefig(ap2.replace('.png', '.pdf')); sys.exit(0)


class QuickGELU(nn.Module):
    """x*sigmoid(1.702x): INT8-exportable GELU (used when P4_QUICKGELU=1)"""
    def forward(self, x): return x * torch.sigmoid(1.702 * x)
def quick_gelu(m):
    for name, ch in m.named_children():
        if 'gelu' in type(ch).__name__.lower(): setattr(m, name, QuickGELU())
        else: quick_gelu(ch)
model = Net(A.encoder, C, 96, bool(A.pretrained))
if os.environ.get('P4_QUICKGELU') == '1': quick_gelu(model); print('QuickGELU activations')
if os.environ.get('P4_INIT'): model.load_state_dict(torch.load(os.environ['P4_INIT'], map_location='cpu')); print('init from', os.environ['P4_INIT'])
model = model.to(dev)
dl_tr = torch.utils.data.DataLoader(Seg(tr_ids, True), A.batch, shuffle=True, drop_last=True, num_workers=A.workers,
                                    pin_memory=dev == 'cuda', persistent_workers=A.workers > 0)
dl_va = torch.utils.data.DataLoader(Seg(va_ids, False), A.batch, num_workers=A.workers)
opt = torch.optim.AdamW(model.parameters(), lr=A.lr, weight_decay=1e-4)
steps = A.epochs * len(dl_tr); warm = 2 * len(dl_tr)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
scaler = torch.amp.GradScaler('cuda', enabled=dev == 'cuda')
best, hist, t0 = -1, [], time.time()
for ep in range(A.epochs):
    model.train(); tl = te = 0
    for x, y, out in dl_tr:
        x, y, out = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True), out.to(dev, non_blocking=True)
        with torch.autocast(dev, dtype=torch.float16, enabled=dev == 'cuda'):
            lg = model(x)
        lg = lg.float()
        loss = F.cross_entropy(lg, y, ignore_index=255) + dice_loss(lg, y)
        if A.method != 'closed':
            le = energy_loss(model, lg, y, out); loss = loss + A.lam * le; te += float(le)
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        tl += loss.item()
    model.eval(); conf = np.zeros((C, C), np.int64)
    with torch.no_grad(), torch.autocast(dev, dtype=torch.float16, enabled=dev == 'cuda'):
        for x, y, _ in dl_va:
            pr = model(x.to(dev)).argmax(1).cpu().numpy(); yy = y.numpy(); v = yy != 255
            conf += np.bincount(yy[v] * C + pr[v], minlength=C * C).reshape(C, C)
    iou = np.diag(conf) / np.maximum(1, conf.sum(0) + conf.sum(1) - np.diag(conf)); les = float(np.mean(iou[2:]))
    hist.append(dict(epoch=ep, loss=tl / len(dl_tr), energy_loss=te / len(dl_tr), val_lesion_miou=les, sec=time.time() - t0))
    if les > best: best = les; torch.save(model.state_dict(), os.path.join(A.out, 'best.pt'))
    if ep % 10 == 0 or ep == A.epochs - 1:
        print(f'[{A.method} s{A.seed}] ep {ep} loss {tl / len(dl_tr):.3f} e {te / len(dl_tr):.3f} val lesion mIoU {les:.3f} {time.time() - t0:.0f}s', flush=True)
pd.DataFrame(hist).to_csv(os.path.join(A.out, 'history.csv'), index=False)
model.load_state_dict(torch.load(os.path.join(A.out, 'best.pt'), map_location=dev)); model.eval()

# ---------------------------------------------------------------- dump per-pixel samples for the notebook
@torch.no_grad()
def logits(i):
    x = (np.asarray(IMG[IDX[i]], np.float32) / 255.0 - MEAN) / STD
    with torch.autocast(dev, dtype=torch.float16, enabled=dev == 'cuda'):
        return model(torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0).to(dev)).float()[0]

rs = np.random.RandomState(123)   # same pixel positions for every run (fixed seed) -> paired comparisons
def dump(ids, tag):
    recs = []
    conf = np.zeros((C, C), np.int64)
    for i in ids:
        raw = np.array(RAW[IDX[i]]); lg = logits(i)
        pr = lg.argmax(0).cpu().numpy()
        y = to_label(raw, i); v = y != 255
        conf += np.bincount(y[v] * C + pr[v], minlength=C * C).reshape(C, C)
        r2 = np.random.RandomState(zlib.crc32(str(i).encode()))
        sel = []
        for grp, msk in (('symptom', raw == 2), ('leaf', raw == 1)):
            ys, xs = np.nonzero(msk); k = min(len(ys), 3000 if grp == 'symptom' else 1000)
            if k: q = r2.choice(len(ys), k, replace=False); sel.append((grp, ys[q], xs[q]))
        for grp, ys, xs in sel:
            l = lg[:, torch.from_numpy(ys).to(lg.device), torch.from_numpy(xs).to(lg.device)].T.cpu().numpy().astype(np.float16)
            recs.append(dict(id=i, grp=grp, logits=l))
        # whole-leaf numbers for severity
        recs.append(dict(id=i, grp='_sev', leaf_px=int((raw >= 1).sum()), sym_px=int((raw == 2).sum()),
                         pred_dis=int((pr >= 2).sum()), pred_leaf=int((pr >= 1).sum()),
                         sym_called=int(((raw == 2) & (pr >= 2)).sum()),
                         energy_dis=(-torch.logsumexp(lg, 0)).cpu().numpy()[pr >= 2].astype(np.float16)))
    return recs, conf

out = {}
for tag, ids in (('val', va_ids), ('test_known', te_known), ('test_unk', te_unk)):
    recs, conf = dump(ids, tag); out[tag] = recs
    if tag != 'test_unk': out[tag + '_conf'] = conf
import pickle
pickle.dump(dict(args=vars(A), classes=CLASSES, best_val=best, minutes=(time.time() - t0) / 60, data=out,
                 params_M=sum(p.numel() for p in model.parameters()) / 1e6),
            open(os.path.join(A.out, 'dump.pkl'), 'wb'))
print(f'[{A.method} s{A.seed}] done best val {best:.4f} in {(time.time() - t0) / 60:.1f} min', flush=True)
