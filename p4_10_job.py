# Paper 4 notebook 10 job: TFLite export + quantisation check (run in a fresh interpreter after pip installs)
import os, glob, json, zlib, time, subprocess, sys
ONNX2TF = os.path.join(os.path.dirname(sys.executable), 'onnx2tf')
# onnx2tf calls onnxsim and other tools by name: put this environment's bin first on PATH
os.environ['PATH'] = os.path.dirname(sys.executable) + os.pathsep + os.environ.get('PATH', '')
import numpy as np, pandas as pd, cv2, torch, torch.nn as nn, torch.nn.functional as F, timm
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score
IN = os.environ.get('P4_INPUT', '/kaggle/input'); WORK = os.environ.get('P4_WORK', '/kaggle/working')
OUT = os.path.join(WORK, 'p4-export'); os.makedirs(OUT, exist_ok=True)
HOLD, SEED = 'miner', 0
W, H = int(os.environ.get('P4_W', 1024)), int(os.environ.get('P4_H', 512))
DW, DH = int(os.environ.get('P4_DW', 448)), int(os.environ.get('P4_DH', 224))
NMAX = int(os.environ.get('P4_NMAX', 0))   # >0 limits leaves per set (smoke tests)
DINO = os.environ.get('P4_DINO', 'vit_small_patch14_dinov2.lvd142m')
ROOT = next(os.path.dirname(os.path.dirname(p)) for p in glob.glob(os.path.join(IN, '**', 'meta', 'report.json'), recursive=True)
            if os.path.isdir(os.path.join(os.path.dirname(os.path.dirname(p)), 'bracol', 'img')))
CKPT = next((p for p in glob.glob(os.path.join(IN, '**', f'draem2_s{SEED}', 'best.pt'), recursive=True) if 'p4-out-g2b' in p), None)
if CKPT is None: raise FileNotFoundError('add the output of p4_03_g2b as input (leaf-miner draem2 checkpoints)')
# QuickGELU fine-tuned checkpoint from notebook 11 (deployed when present)
CKPT_FT = next((p for p in glob.glob(os.path.join(IN, '**', 'ft', f'draem2qg_s{SEED}', 'best.pt'), recursive=True) if 'p4-out-final2' in p), None)
print('data', ROOT, '| checkpoint', CKPT, '| QuickGELU fine-tuned:', CKPT_FT)
STRESS = ['miner', 'rust', 'phoma', 'cercospora']; KNOWN = [s for s in STRESS if s != HOLD]; CLASSES = ['background', 'leaf'] + KNOWN; C = len(CLASSES)
MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)
masked = pd.read_csv(os.path.join(ROOT, 'meta', 'bracol_masked.csv')).set_index('id')
split = pd.read_csv(os.path.join(ROOT, 'splits', f'A_{HOLD}.csv')); pix = split[split.level == 'pixel']
ids = {k: pix[q].id.tolist() for k, q in dict(train=pix.split == 'train', val=pix.split == 'val',
       known=(pix.split == 'test') & (pix.role == 'known'), unk=(pix.split == 'test') & (pix.role == 'unknown')).items()}
if NMAX: ids = {k: v[:(NMAX * 5 if k == 'train' else NMAX)] for k, v in ids.items()}
def load(i):
    x = np.asarray(Image.open(os.path.join(ROOT, 'bracol', 'img', f'{i}.jpg')).convert('RGB').resize((W, H), Image.BILINEAR), np.float32) / 255.0
    raw = np.asarray(Image.open(os.path.join(ROOT, 'bracol', 'mask', f'{i}.png')).resize((W, H), Image.NEAREST))
    st = masked.loc[i, 'stress']; y = raw.astype(np.int64)
    if (raw == 2).any(): y[raw == 2] = CLASSES.index(st) if st in KNOWN else 255
    return x, raw, y

# %% [markdown]
# ## 1. PyTorch models (reference) and ONNX export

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
seg = Net('fastvit_t8', C, 96); seg.load_state_dict(torch.load(CKPT, map_location='cpu')); seg.eval()
from timm.utils.model import reparameterize_model
seg = reparameterize_model(seg).eval()
class DinoTok(nn.Module):
    def __init__(self):
        super().__init__(); self.m = timm.create_model(DINO, pretrained=os.environ.get('P4_DINO_PRETRAINED', '1') == '1', dynamic_img_size=False, img_size=(DH, DW))
    def forward(self, x):
        t = self.m.forward_features(x)[:, self.m.num_prefix_tokens:]
        return F.normalize(t, dim=-1)
dino = DinoTok().eval()
# exact GELU exports as Erf, which the TFLite INT8 path cannot quantise; the tanh form differs by < 1e-3 and is used for every
# version below (the FP32 PyTorch reference included), so the comparison is like for like
def tanh_gelu(m):
    for name, ch in m.named_children():
        if 'gelu' in type(ch).__name__.lower(): setattr(m, name, nn.GELU(approximate='tanh'))
        else: tanh_gelu(ch)
import copy
seg_exact = copy.deepcopy(seg).eval()      # exact-GELU original, scored once to show what the activation swap costs
# the tanh form still exports as x*x*x arithmetic, whose INT8 range explodes in the stem (|x^3| ~ 3e6), and onnx2tf cannot
# quantise the native GELU op; the segmenter therefore uses x*sigmoid(1.702x) (LOGISTIC+MUL, INT8-friendly; |diff| <= 0.02)
class QuickGELU(nn.Module):
    def forward(self, x): return x * torch.sigmoid(1.702 * x)
def quick_gelu(m):
    for name, ch in m.named_children():
        if 'gelu' in type(ch).__name__.lower(): setattr(m, name, QuickGELU())
        else: quick_gelu(ch)
quick_gelu(seg); tanh_gelu(dino)     # DINOv2 stays float (FP32/FP16), so its tanh form is fine
seg_noft = None
if CKPT_FT:   # deploy the QuickGELU fine-tuned weights; keep the swapped-only model as a reference row
    seg_noft = copy.deepcopy(seg).eval()
    _ft = Net('fastvit_t8', C, 96); quick_gelu(_ft); _ft.load_state_dict(torch.load(CKPT_FT, map_location='cpu')); _ft.eval()
    seg = reparameterize_model(_ft).eval()
# INT8 concat of the four pyramid levels saturates in TFLite (each level has its own scale); conv(concat(p)) equals the sum of
# per-level convs with the matching weight slices, so the exported head uses that form (identical in FP32, no CONCATENATION op)
class SplitHead(nn.Module):
    def __init__(self, net):
        super().__init__(); self.n = net; conv = net.head[0]; ch = net.lat[0].out_channels
        self.parts = nn.ModuleList()
        for k in range(len(net.lat)):
            c = nn.Conv2d(ch, conv.out_channels, 3, padding=1, bias=False); c.weight.data = conv.weight.data[:, k * ch:(k + 1) * ch].clone()
            self.parts.append(c)
    def forward(self, x):
        n = self.n; H, W = x.shape[-2:]
        fs = n.enc(x); p = [l(f) for l, f in zip(n.lat, fs)]
        for k in range(len(p) - 2, -1, -1):
            p[k] = p[k] + F.interpolate(p[k + 1], size=p[k].shape[-2:], mode='bilinear', align_corners=False)
        p = [s(q) for s, q in zip(n.smooth, p)]
        p = [F.interpolate(q, size=p[0].shape[-2:], mode='bilinear', align_corners=False) for q in p]
        h = sum(c(q) for c, q in zip(self.parts, p))
        h = n.head[3](n.head[2](n.head[1](h)))
        return F.interpolate(h, size=(H, W), mode='bilinear', align_corners=False)
with torch.no_grad():
    _x = torch.randn(1, 3, H, W); _d = (SplitHead(seg).eval()(_x) - seg(_x)).abs().max().item()
print('split-head max |diff| vs original:', _d); assert _d < 1e-3
seg = SplitHead(seg).eval()
with torch.no_grad():
    torch.onnx.export(seg, torch.zeros(1, 3, H, W), os.path.join(OUT, 'seg.onnx'), opset_version=17, input_names=['input'], output_names=['logits'], dynamo=False)
    torch.onnx.export(dino, torch.zeros(1, 3, DH, DW), os.path.join(OUT, 'dino.onnx'), opset_version=17, input_names=['input'], output_names=['tokens'], dynamo=False)
print('onnx done', {f: round(os.path.getsize(os.path.join(OUT, f)) / 1e6, 1) for f in ('seg.onnx', 'dino.onnx')})

# %% [markdown]
# ## 2. TFLite conversion (onnx2tf); INT8 calibration on 40 training leaves

# onnx2tf 2.6.9 bug: per-channel bias tensors copy the weight's quantized_dimension (3 for depthwise convs), which is invalid for
# a rank-1 bias; patch it to 0 so per-channel INT8 works (per-tensor weights wreck the reparameterised depthwise convs)
import onnx2tf.tflite_builder.quantization as _q
_src = open(_q.__file__).read()
_old = "zero_point=[0 for _ in range(int(bias_scales.size))],\n        quantized_dimension=int(weight_qparams.quantized_dimension),"
if _old in _src:
    open(_q.__file__, 'w').write(_src.replace(_old, "zero_point=[0 for _ in range(int(bias_scales.size))],\n        quantized_dimension=0,")); print('patched onnx2tf per-channel bias axis')
else:
    print('onnx2tf bias patch: pattern not found (already patched or version changed)')
cal = np.stack([load(i)[0] for i in ids['train'][:40]]).astype(np.float32)          # N,H,W,3 in [0,1]
np.save(os.path.join(OUT, 'calib.npy'), cal)
mean = '[[[[0.485,0.456,0.406]]]]'; std = '[[[[0.229,0.224,0.225]]]]'
r = subprocess.run([ONNX2TF, '-i', os.path.join(OUT, 'seg.onnx'), '-o', os.path.join(OUT, 'tfl_seg'), '-oiqt', '-qt', 'per-channel',
                    '-cind', 'input', os.path.join(OUT, 'calib.npy'), mean, std], capture_output=True, text=True)
print(r.stdout[-1500:], r.stderr[-1500:])
r = subprocess.run([ONNX2TF, '-i', os.path.join(OUT, 'dino.onnx'), '-o', os.path.join(OUT, 'tfl_dino')], capture_output=True, text=True)
print(r.stdout[-1500:], r.stderr[-1500:])
TFL = {os.path.basename(p): p for p in glob.glob(os.path.join(OUT, 'tfl_*', '*.tflite'))}
print({k: round(os.path.getsize(v) / 1e6, 2) for k, v in sorted(TFL.items())})

# %% [markdown]
# ## 3. Score the leaf-miner test set with PyTorch FP32 and with each phone version

from ai_edge_litert.interpreter import Interpreter, OpResolverType
class TFLModel:
    def __init__(self, path, threads=4):
        # INT8 RESIZE_BILINEAR is not supported by the XNNPACK delegate, so quantised files run on the built-in kernels
        # (on the phone: benchmark_model --use_xnnpack=false for the INT8 segmenter)
        kw = dict(experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES) if 'integer_quant' in os.path.basename(path) else {}
        try:
            self.it = Interpreter(model_path=path, num_threads=threads, **kw); self.it.allocate_tensors()
            self.i = self.it.get_input_details()[0]; self.it.set_tensor(self.i['index'], np.zeros(self.i['shape'], self.i['dtype'])); self.it.invoke()
        except Exception as ex:   # XNNPACK could not take the graph: fall back to the built-in kernels
            print('XNNPACK failed for', os.path.basename(path), '->', str(ex)[:120], '; using built-in kernels', flush=True)
            self.it = Interpreter(model_path=path, num_threads=threads, experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
            self.it.allocate_tensors()
        self.i = self.it.get_input_details()[0]; self.o = self.it.get_output_details()[0]
    def __call__(self, x_nhwc):
        x = x_nhwc[None].astype(np.float32)
        if self.i['dtype'] == np.int8:
            s, z = self.i['quantization']; x = np.clip(np.round(x / s + z), -128, 127).astype(np.int8)
        else:
            x = x.astype(self.i['dtype'])
        self.it.set_tensor(self.i['index'], x); self.it.invoke(); y = self.it.get_tensor(self.o['index'])[0]
        if self.o['dtype'] == np.int8:
            s, z = self.o['quantization']; y = (y.astype(np.float32) - z) * s
        return y.astype(np.float32)
def seg_torch(xn):
    with torch.no_grad(): return seg(torch.from_numpy(xn.transpose(2, 0, 1))[None])[0].numpy()        # C,H,W
def seg_tfl(m):
    def f(xn):
        y = m(xn); return y.transpose(2, 0, 1) if y.shape[-1] == C else y
    return f
def dino_torch(xd):
    with torch.no_grad(): return dino(torch.from_numpy(xd.transpose(2, 0, 1))[None])[0].numpy()     # N,D
def dino_tfl(m):
    def f(xd):
        y = m(xd); y = y.reshape(-1, y.shape[-1]); return y / np.linalg.norm(y, axis=1, keepdims=True)
    return f
def lse(l): m = l.max(0); return m + np.log(np.exp(l - m).sum(0))
def pool(score, dis):
    n, lab = cv2.connectedComponents(dis.astype(np.uint8), connectivity=8); out = score.copy()
    if n > 1:
        s = np.bincount(lab.ravel(), weights=score.ravel(), minlength=n) / np.maximum(1, np.bincount(lab.ravel(), minlength=n)); out[dis] = s[lab[dis]]
    return out
gh, gw = DH // 14, DW // 14

def evaluate(seg_f, dino_f, tag):
    t0 = time.time()
    bank = []
    for i in ids['train']:
        x, raw, y = load(i); xd = (cv2.resize(x, (DW, DH), interpolation=cv2.INTER_AREA) - MEAN) / STD
        f = dino_f(xd.astype(np.float32)).reshape(gh, gw, -1)
        les = cv2.resize(((y >= 2) & (y != 255)).astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA) > 0.5
        if les.any(): bank.append(f[les])
    B = np.concatenate(bank).astype(np.float32) if bank else np.zeros((1, 384), np.float32)
    def score_maps(x):
        xn = ((x - MEAN) / STD).astype(np.float32); lg = seg_f(xn); pr = lg.argmax(0); e = -lse(lg)
        xd = ((cv2.resize(x, (DW, DH), interpolation=cv2.INTER_AREA) - MEAN) / STD).astype(np.float32)
        f = dino_f(xd); sim = f @ B.T; k = 1 - np.sort(sim, 1)[:, -3:].mean(1)
        k = cv2.resize(k.reshape(gh, gw).astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
        return pr, e, k
    zs = {'e': [], 'k': []}
    for i in ids['val']:
        x, raw, y = load(i); pr, e, k = score_maps(x); zs['e'].append(e[raw == 2]); zs['k'].append(k[raw == 2])
    Z = {n: (np.concatenate(v).mean(), np.concatenate(v).std() + 1e-6) for n, v in zs.items()}
    rows = {'energy_rg': ([], []), 'fusion_rg': ([], [])}; conf = np.zeros((C, C), np.int64)
    for grp, key in ((1, 'unk'), (0, 'known')):
        for i in ids[key]:
            x, raw, y = load(i); pr, e, k = score_maps(x); dis = pr >= 2
            fu = (e - Z['e'][0]) / Z['e'][1] + (k - Z['k'][0]) / Z['k'][1]
            if key == 'known':
                v = y != 255; conf += np.bincount(y[v] * C + pr[v], minlength=C * C).reshape(C, C)
            ys, xs = np.nonzero(raw == 2)
            if not len(ys): continue
            q = np.random.RandomState(zlib.crc32(str(i).encode())).choice(len(ys), min(3000, len(ys)), replace=False)
            for name, sc in (('energy_rg', pool(e, dis)), ('fusion_rg', pool(fu, dis))):
                rows[name][grp].append(sc[ys[q], xs[q]])
    iou = np.diag(conf) / np.maximum(1, conf.sum(0) + conf.sum(1) - np.diag(conf))
    res = dict(version=tag, known_mIoU=float(iou[2:].mean()), minutes=round((time.time() - t0) / 60, 1))
    for name, (kn, un) in rows.items():
        a, b = np.concatenate(un), np.concatenate(kn); yy = np.r_[np.ones(len(a)), np.zeros(len(b))]; zz = np.r_[a, b]
        res[f'{name}_auprc'] = float(average_precision_score(yy, zz)); res[f'{name}_auroc'] = float(roc_auc_score(yy, zz))
    print(res, flush=True); return res

def pick(sub, kind):
    k = [n for n in TFL if n == f'{sub}_{kind}.tflite']
    return TFL[k[0]] if k else None
def seg_exact_torch(xn):
    with torch.no_grad(): return seg_exact(torch.from_numpy(xn.transpose(2, 0, 1))[None])[0].numpy()
results = [evaluate(seg_exact_torch, dino_torch, 'PyTorch FP32, exact GELU (original)')]
if seg_noft is not None:
    def seg_noft_torch(xn):
        with torch.no_grad(): return seg_noft(torch.from_numpy(xn.transpose(2, 0, 1))[None])[0].numpy()
    results.append(evaluate(seg_noft_torch, dino_torch, 'PyTorch FP32, QuickGELU swapped, no fine-tune'))
results.append(evaluate(seg_torch, dino_torch, 'PyTorch FP32, QuickGELU fine-tuned (deployed)' if CKPT_FT else 'PyTorch FP32, QuickGELU (deployed)'))
# the FP16 .tflite files store weights in half precision; their CPU accuracy is that of the FP32 graph with every weight rounded
# to FP16 (the desktop interpreter cannot run those files directly). The phone GPU delegate also computes in FP16, which this row
# does not cover.
seg16, dino16 = copy.deepcopy(seg).eval(), copy.deepcopy(dino).eval()
with torch.no_grad():
    for m_ in (seg16, dino16):
        for t_ in list(m_.parameters()) + list(m_.buffers()):
            if t_.is_floating_point(): t_.copy_(t_.half().float())
def seg16_torch(xn):
    with torch.no_grad(): return seg16(torch.from_numpy(xn.transpose(2, 0, 1))[None])[0].numpy()
def dino16_torch(xd):
    with torch.no_grad(): return dino16(torch.from_numpy(xd.transpose(2, 0, 1))[None])[0].numpy()
results.append(evaluate(seg16_torch, dino16_torch, 'PyTorch, all weights rounded to FP16 (= FP16 files on CPU)'))
# FP16 files are GPU-delegate files (their CPU kernels do not run in the desktop interpreter); their accuracy equals FP32 to < 1e-3
# full_integer_quant shares integer_quant's weights and activation ranges (only the I/O tensors differ), so it is timed, not re-scored
# (onnx2tf 2.6.9 flatbuffer_direct dynamic-range files gave constant outputs in v5, so they are not exported)
for seg_kind, dino_kind in (('float32', 'float32'), ('integer_quant', 'float32')):
    ps, pd_ = pick('seg', seg_kind), pick('dino', dino_kind)
    if ps and pd_:
        results.append(evaluate(seg_tfl(TFLModel(ps)), dino_tfl(TFLModel(pd_)), f'TFLite seg {seg_kind} + DINOv2 {dino_kind}'))
    else:
        print('missing tflite for', seg_kind, dino_kind)

# where does full INT8 lose the segmenter? compare every intermediate tensor of the INT8 file with the FP32 file (same names)
def layer_drift(n_img=2):
    pf, pq = pick('seg', 'float32'), pick('seg', 'integer_quant')
    if not (pf and pq): return
    a = Interpreter(model_path=pf, experimental_preserve_all_tensors=True, experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    b = Interpreter(model_path=pq, experimental_preserve_all_tensors=True, experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    a.allocate_tensors(); b.allocate_tensors()
    ta = {d['name']: d for d in a.get_tensor_details()}; tb = {d['name']: d for d in b.get_tensor_details()}
    acc = {}
    for i in ids['known'][:n_img]:
        xn = ((load(i)[0] - MEAN) / STD).astype(np.float32)[None]
        for it in (a, b): it.set_tensor(it.get_input_details()[0]['index'], xn); it.invoke()
        for nm, da in ta.items():
            db = tb.get(nm)
            if db is None or db['dtype'] != np.int8 or db['quantization_parameters']['scales'].size > 1 or tuple(da['shape']) != tuple(db['shape']) or da['shape'].size == 0 or da['shape'].prod() < 64: continue
            try: fa = a.get_tensor(da['index']).astype(np.float32); qb = b.get_tensor(db['index'])
            except ValueError: continue
            s, z = db['quantization']; fb = (qb.astype(np.float32) - z) * s
            cos = float((fa * fb).sum() / (np.linalg.norm(fa) * np.linalg.norm(fb) + 1e-12))
            clip = float(((qb == -128) | (qb == 127)).mean()); rng = float(np.abs(fa).max())
            acc.setdefault(nm, []).append((da['index'], cos, clip, rng, s))
    D = pd.DataFrame([dict(tensor=nm, order=v[0][0], cos=np.mean([q[1] for q in v]), clipped=np.mean([q[2] for q in v]),
                           fp32_absmax=np.max([q[3] for q in v]), int8_scale=v[0][4]) for nm, v in acc.items()]).sort_values('order')
    D.to_csv(os.path.join(OUT, 'int8_layer_drift.csv'), index=False)
    bad = D[D.cos < 0.95]
    print('INT8 drift: tensors compared', len(D), '| first with cos<0.95:'); print(bad.head(12).round(4).to_string())
    print('worst 12 by cos:'); print(D.nsmallest(12, 'cos').round(4).to_string(), flush=True)
try: layer_drift()
except Exception as ex: print('layer drift failed:', repr(ex)[:300])

R = pd.DataFrame(results)
SIZES = {f'{m}:{k}': round(os.path.getsize(v) / 1e6, 2) for m in ('seg', 'dino') for k in ('float32', 'float16', 'integer_quant', 'full_integer_quant') for v in [pick(m, k)] if v}
print('file sizes MB:', SIZES); json.dump(SIZES, open(os.path.join(OUT, 'sizes.json'), 'w'), indent=1)
R.to_csv(os.path.join(OUT, 'table_quant.csv'), index=False)
pd.set_option('display.width', 220); print(R.round(4).to_string())

import shutil
PH = os.path.join(OUT, 'phone'); os.makedirs(PH, exist_ok=True)
for kind in ('float32', 'float16', 'integer_quant', 'full_integer_quant'):
    p = pick('seg', kind)
    if p: shutil.copy(p, os.path.join(PH, f'p4_seg_fastvit_t8_{kind}.tflite'))
for kind in ('float32', 'float16'):
    p = pick('dino', kind)
    if p: shutil.copy(p, os.path.join(PH, f'p4_dinov2_vits14_{kind}.tflite'))
os.remove(os.path.join(OUT, 'calib.npy'))
shutil.rmtree(os.path.join(OUT, 'tfl_seg'), ignore_errors=True); shutil.rmtree(os.path.join(OUT, 'tfl_dino'), ignore_errors=True)
print(sorted(os.listdir(PH)))
