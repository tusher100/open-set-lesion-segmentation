# %% [markdown]
# # Paper 4 - notebook 00: data setup (CPU only, no GPU, no internet)
# Builds `p4-data` from four datasets you attach with **Add Input**:
# 1. BRACOL coffee (GitHub repo `esgario/lara2018`, MIT) - Track A
# 2. Leaf disease segmentation (Kaggle `fakhrealam9537/leaf-disease-segmentation-dataset`, CC0) - Track B train
# 3. Tuta absoluta tomato (Zenodo 4305416, CC BY 4.0) - Track B pest-only test
# 4. Soybean pests (Mendeley bycbh73438, CC BY 4.0) - Track B pest-only test
#
# Datasets are found by their contents, so folder names do not matter.
# If one is missing the notebook stops and says which. Fix a path in CFG if needed.

# %%
import os, re, io, json, glob, shutil, hashlib, zipfile, random
import numpy as np, pandas as pd
from PIL import Image, ImageOps

CFG = dict(
    input_root=os.environ.get('P4_INPUT', '/kaggle/input'),
    out_root=os.environ.get('P4_OUT', '/kaggle/working/p4-data'),
    bracol_root=None, kseg_root=None, tuta_root=None, soy_root=None,  # set manually only if auto-find fails
    seed=0,
    a_long=1024,       # Track A images resized to 1024 x 512 (from 2048 x 1024)
    b_long=512,        # Track B images: long side 512
    split=(0.70, 0.15, 0.15),
    holdouts=['miner', 'rust', 'phoma'],   # cercospora always known (only 22 masked leaves)
    drop_uav_makes=['DJI', 'PARROT', 'YUNEEC', 'AUTEL'],
)
STRESS = ['miner', 'rust', 'phoma', 'cercospora']
NAMES = {'miner': 'leaf miner', 'rust': 'rust', 'phoma': 'brown leaf spot', 'cercospora': 'cercospora'}
OUT = CFG['out_root']
random.seed(CFG['seed']); np.random.seed(CFG['seed'])
IMG_EXT = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')
from concurrent.futures import ThreadPoolExecutor
POOL = ThreadPoolExecutor(16)   # Kaggle input is network storage: read many files at once

def open_small(src, long_side):
    im = Image.open(src)
    if im.format == 'JPEG':
        im.draft('RGB', (long_side, long_side))   # decode JPEG at reduced size: much faster
    return ImageOps.exif_transpose(im).convert('RGB')

def junk(p):
    b = os.path.basename(p)
    return b.startswith('._') or '__MACOSX' in p or b.startswith('.')

def walk_files(root):
    for d, _, fs in os.walk(root):
        for f in fs:
            p = os.path.join(d, f)
            if not junk(p):
                yield p

def need(path, what):
    if path is None or not os.path.exists(path):
        raise FileNotFoundError(f'{what} not found. Attach it with Add Input, or set its path in CFG.')
    return path

print('input root:', CFG['input_root'], '| output:', OUT)

# %% [markdown]
# ## 1. Unzip any uploaded zip archives (Kaggle usually unpacks them, but not always)

# %%
UNZ = '/kaggle/temp/p4_unzipped' if os.path.isdir('/kaggle') else os.path.join(os.path.dirname(OUT), '_unzipped')
os.makedirs(UNZ, exist_ok=True)
for p in list(walk_files(CFG['input_root'])):
    if p.lower().endswith('.zip'):
        dst = os.path.join(UNZ, re.sub(r'\W+', '_', os.path.relpath(p, CFG['input_root'])))
        if not os.path.isdir(dst):
            with zipfile.ZipFile(p) as z:
                z.extractall(dst)
            print('unzipped', os.path.relpath(p, CFG['input_root']))
SEARCH = [CFG['input_root'], UNZ]

def find_file(name_regex):
    hits = []
    for r in SEARCH:
        for p in walk_files(r):
            if re.fullmatch(name_regex, os.path.basename(p), re.I):
                hits.append(p)
    return sorted(hits, key=len)

# %% [markdown]
# ## 2. Find the four datasets

# %%
def find_bracol():
    if CFG['bracol_root']: return CFG['bracol_root']
    for p in find_file(r'annotations-info\.txt'):
        root = os.path.dirname(os.path.dirname(os.path.dirname(p)))  # .../segmentation/dataset/annotations-info.txt
        if glob.glob(os.path.join(root, 'classification', 'dataset', 'dataset-full.csv')):
            return root
    return None

def find_kseg():
    if CFG['kseg_root']: return CFG['kseg_root']
    best = None
    for r in SEARCH:
        for d, subs, _ in os.walk(r):
            if 'aug' in d.lower():
                continue
            s = {x.lower() for x in subs}
            if 'images' in s and 'masks' in s:
                n = len(os.listdir(os.path.join(d, [x for x in subs if x.lower() == 'images'][0])))
                if best is None or n > best[1]:
                    best = (d, n)
    return best[0] if best else None

def find_tuta():
    if CFG['tuta_root']: return CFG['tuta_root']
    h = find_file(r'file_labels\.csv')
    return os.path.dirname(h[0]) if h else None

def find_soy():
    if CFG['soy_root']: return CFG['soy_root']
    for r in SEARCH:
        for d, subs, _ in os.walk(r):
            low = ' '.join(subs).lower()
            if 'diabrotica' in low and ('caterpillar' in low or 'lagarta' in low):
                return d
    return None

BRACOL = need(find_bracol(), 'BRACOL (GitHub esgario/lara2018 repo with segmentation/ and classification/)')
KSEG = need(find_kseg(), 'Leaf disease segmentation (Kaggle fakhrealam9537) - a folder with images/ and masks/')
TUTA = need(find_tuta(), 'Tuta absoluta (Zenodo 4305416) - needs file_labels.csv and the image zips')
SOY = need(find_soy(), 'Soybean pests (Mendeley bycbh73438) - folders Caterpillar / Diabrotica speciosa / Healthy')
for k, v in dict(BRACOL=BRACOL, KSEG=KSEG, TUTA=TUTA, SOY=SOY).items():
    print(f'{k:7s} found at {v}')

if os.path.exists(OUT):
    shutil.rmtree(OUT)
for sub in ['bracol/img', 'bracol/mask', 'bracol/photo', 'trackB/train/img', 'trackB/train/mask',
            'trackB/tuta', 'trackB/soy', 'splits', 'meta']:
    os.makedirs(os.path.join(OUT, sub), exist_ok=True)

# %% [markdown]
# ## 3. Track A: BRACOL coffee
# Pixel classes from the masks: 0 background, 1 leaf, 2 symptom.
# On a leaf with exactly one stress, every symptom pixel belongs to that stress, so pest pixels are labelled exactly.

# %%
flags = pd.read_csv(os.path.join(BRACOL, 'classification', 'dataset', 'dataset-full.csv'))
assert set(STRESS) <= set(flags.columns), flags.columns
flags['n_stress'] = flags[STRESS].sum(axis=1)
flags['kind'] = np.where(flags.n_stress == 0, 'healthy', np.where(flags.n_stress == 1, 'single', 'multi'))
flags['stress'] = flags.apply(lambda r: 'healthy' if r.n_stress == 0 else
                              (next(s for s in STRESS if r[s] == 1) if r.n_stress == 1 else
                               '+'.join(s for s in STRESS if r[s] == 1)), axis=1)

ann = {}
for p in glob.glob(os.path.join(BRACOL, 'segmentation', 'dataset', 'annotations', '*', '*_mask.png')):
    ann[int(os.path.basename(p).split('_')[0])] = (p, os.path.basename(os.path.dirname(p)))
imgs = {int(os.path.splitext(os.path.basename(p))[0]): p
        for p in glob.glob(os.path.join(BRACOL, 'segmentation', 'dataset', 'images', '*', '*')) if not junk(p)}
assert len(ann) > 0, 'no BRACOL masks found'
missing = [i for i in ann if i not in imgs]
assert not missing, f'masks without images: {missing[:5]}'

COL = {(0, 0, 0): 0, (0, 176, 0): 1, (255, 0, 0): 2}
def rgb_to_idx(a):
    out = np.full(a.shape[:2], 255, np.uint8)
    for c, k in COL.items():
        out[np.all(a == c, axis=-1)] = k
    if (out == 255).any():  # anti-aliased edge pixels: nearest colour
        cols = np.array(list(COL.keys()), np.int32)
        bad = out == 255
        d = ((a[bad][:, None, :].astype(np.int32) - cols[None]) ** 2).sum(-1)
        out[bad] = np.array(list(COL.values()), np.uint8)[d.argmin(1)]
    return out

def do_masked(item):
    i, (mp, orig_split) = item
    im = ImageOps.exif_transpose(Image.open(imgs[i])).convert('RGB')
    m = rgb_to_idx(np.asarray(Image.open(mp).convert('RGB')))
    assert m.shape == (im.size[1], im.size[0]), f'size mismatch id {i}'
    w, h = im.size; s = CFG['a_long'] / max(w, h); size = (round(w * s), round(h * s))
    im.resize(size, Image.BILINEAR).save(os.path.join(OUT, 'bracol/img', f'{i}.jpg'), quality=95)
    Image.fromarray(m).resize(size, Image.NEAREST).save(os.path.join(OUT, 'bracol/mask', f'{i}.png'))
    f = flags.set_index('id').loc[i]
    return dict(id=i, kind=f['kind'], stress=f['stress'], orig_split=orig_split,
                leaf_px=int((m >= 1).sum()), symptom_px=int((m == 2).sum()),
                severity=float((m == 2).sum() / max(1, (m >= 1).sum())),
                **{s: int(f[s]) for s in STRESS})

rows = list(POOL.map(do_masked, sorted(ann.items())))
masked = pd.DataFrame(rows)
masked.to_csv(os.path.join(OUT, 'meta', 'bracol_masked.csv'), index=False)

un = flags[~flags.id.isin(masked.id)].copy()
lp = os.path.join(BRACOL, 'classification', 'dataset', 'leaf')
un['src'] = un.id.map(lambda i: os.path.join(lp, f'{i}.jpg'))
un = un[un.src.map(os.path.exists)]
list(POOL.map(lambda t: shutil.copy(t[1], os.path.join(OUT, 'bracol/photo', f'{t[0]}.jpg')), zip(un.id, un.src)))
un.drop(columns='src').to_csv(os.path.join(OUT, 'meta', 'bracol_photo.csv'), index=False)

print('masked leaves by kind/stress:')
print(masked.groupby(['kind', 'stress']).size().to_string())
print('\nunmasked (photo-level) leaves by kind/stress:')
print(un.groupby(['kind', 'stress']).size().to_string())
print('\nCHECK healthy masked leaves should have ~0 symptom pixels; mean severity =',
      round(masked[masked.kind == 'healthy'].severity.mean() * 100, 3), '%')

# %% [markdown]
# ## 4. Track A splits: one stress held out at a time
# Known = healthy + single-stress leaves of the other stresses (70/15/15 by leaf, stratified).
# Unknown = every single-stress leaf of the held-out stress, all in test.
# Multi-stress leaves: pixel training never uses them; leaves containing the held-out stress go to a photo-level mixed test.

# %%
def make_split(hold):
    rng = np.random.RandomState(CFG['seed'])
    out = []
    known = masked[(masked.kind == 'healthy') | ((masked.kind == 'single') & (masked.stress != hold))]
    for _, g in known.groupby('stress'):
        ids = g.id.values.copy(); rng.shuffle(ids)
        n = len(ids); ntr = int(round(n * CFG['split'][0])); nva = int(round(n * CFG['split'][1]))
        for j, i in enumerate(ids):
            sp = 'train' if j < ntr else ('val' if j < ntr + nva else 'test')
            out.append(dict(id=i, split=sp, role='known', level='pixel'))
    for i in masked[(masked.kind == 'single') & (masked.stress == hold)].id:
        out.append(dict(id=i, split='test', role='unknown', level='pixel'))
    for i in masked[(masked.kind == 'multi') & (masked[hold] == 1)].id:
        out.append(dict(id=i, split='test', role='mixed', level='photo_masked'))
    # photo-level extra test from unmasked leaves
    for _, r in un.iterrows():
        if r.kind == 'healthy': role = 'known'
        elif r.kind == 'single': role = 'unknown' if r.stress == hold else 'known'
        else: role = 'mixed' if r[hold] == 1 else 'known_multi'
        out.append(dict(id=int(r.id), split='test', role=role, level='photo'))
    df = pd.DataFrame(out)
    df.to_csv(os.path.join(OUT, 'splits', f'A_{hold}.csv'), index=False)
    return df

split_tab = {}
for h in CFG['holdouts']:
    d = make_split(h)
    t = d.groupby(['level', 'split', 'role']).size()
    split_tab[h] = {f'{a}/{b}/{c}': int(v) for (a, b, c), v in t.items()}
    print(f'\nholdout = {NAMES[h]}'); print(t.to_string())

# %% [markdown]
# ## 5. Track B training set: Kaggle leaf disease masks (binary: 0 not disease, 1 disease)

# %%
im_dir = [os.path.join(KSEG, x) for x in os.listdir(KSEG) if x.lower() == 'images'][0]
mk_dir = [os.path.join(KSEG, x) for x in os.listdir(KSEG) if x.lower() == 'masks'][0]
mk_by_stem = {os.path.splitext(f)[0]: os.path.join(mk_dir, f) for f in os.listdir(mk_dir) if not junk(f)}
kb = []
for f in sorted(os.listdir(im_dir)):
    if junk(f) or not f.lower().endswith(IMG_EXT): continue
    stem = os.path.splitext(f)[0]
    if stem not in mk_by_stem: continue
    im = ImageOps.exif_transpose(Image.open(os.path.join(im_dir, f))).convert('RGB')
    m = np.asarray(Image.open(mk_by_stem[stem]).convert('L'))
    if m.shape != (im.size[1], im.size[0]):
        m = np.asarray(Image.fromarray(m).resize(im.size, Image.NEAREST))
    m = (m > m.max() / 2).astype(np.uint8) if m.max() > 0 else np.zeros_like(m)  # works for 0/1, 0/38, 0/255 masks
    w, h = im.size; s = min(1.0, CFG['b_long'] / max(w, h)); size = (round(w * s), round(h * s))
    k = f'k{len(kb):04d}'
    im.resize(size, Image.BILINEAR).save(os.path.join(OUT, 'trackB/train/img', k + '.jpg'), quality=95)
    Image.fromarray(m).resize(size, Image.NEAREST).save(os.path.join(OUT, 'trackB/train/mask', k + '.png'))
    kb.append(dict(key=k, src=f, disease_frac=float(m.mean())))
kb = pd.DataFrame(kb)
assert len(kb) > 0, 'Kaggle leaf-seg: no image/mask pairs matched by file name'
rng = np.random.RandomState(CFG['seed']); order = rng.permutation(len(kb))
n = len(kb); ntr = int(round(n * 0.70)); nva = int(round(n * 0.15))
kb['split'] = ['train' if j < ntr else 'val' if j < ntr + nva else 'test' for j in np.argsort(order)]
kb.to_csv(os.path.join(OUT, 'splits', 'B_train.csv'), index=False)
print('CHECK Track B mask values seen (first file):', np.unique(np.asarray(Image.open(next(iter(mk_by_stem.values()))).convert('L'))))
print('Track B train pairs:', len(kb), kb.split.value_counts().to_dict(),
      '| mean disease share', round(kb.disease_frac.mean() * 100, 1), '%')

# %% [markdown]
# ## 6. Track B pest-only tests: Tuta absoluta tomato and soybean (no masks; true disease area = 0)

# %%
def save_small(src, dst):
    im = open_small(src, CFG['b_long'])
    w, h = im.size; s = min(1.0, CFG['b_long'] / max(w, h))
    im.resize((round(w * s), round(h * s)), Image.BILINEAR).save(dst, quality=92)

lab = pd.read_csv(os.path.join(TUTA, 'file_labels.csv'))
fn_col = [c for c in lab.columns if 'file' in c.lower()][0]
lb_col = [c for c in lab.columns if 'label' in c.lower()][0]
tuta_files = {}
for r in SEARCH:
    for p in walk_files(r):
        if p.lower().endswith(IMG_EXT) and ('tuta' in p.lower() or 'dataset_1' in p.lower() or 'dataset_2' in p.lower()
                                            or os.path.commonpath([p, TUTA]) == TUTA):
            tuta_files.setdefault(os.path.basename(p).lower(), p)
todo, miss = [], 0
for fn, l in zip(lab[fn_col].astype(str), lab[lb_col]):
    p = tuta_files.get(os.path.basename(fn).lower())
    if p is None: miss += 1; continue
    todo.append((f't{len(todo):05d}', p, os.path.basename(fn), 'pest' if int(l) == 2 else 'healthy'))
list(POOL.map(lambda t: save_small(t[1], os.path.join(OUT, 'trackB/tuta', t[0] + '.jpg')), todo))
tt = [dict(key=k, src=fn, label=lb) for k, _, fn, lb in todo]
tt = pd.DataFrame(tt)
assert len(tt) > 0, 'Tuta: no labelled images found next to file_labels.csv'
tt.to_csv(os.path.join(OUT, 'splits', 'B_tuta.csv'), index=False)
print('Tuta images:', tt.label.value_counts().to_dict(), '| labels without an image:', miss)

def exif_make(p):
    try:
        e = Image.open(p).getexif(); return str(e.get(271, '')).strip()
    except Exception:
        return ''

cand = []
for sub in sorted(os.listdir(SOY)):
    d = os.path.join(SOY, sub)
    if not os.path.isdir(d): continue
    lo = sub.lower()
    label = ('caterpillar' if ('caterpillar' in lo or 'lagarta' in lo) else
             'diabrotica' if 'diabrotica' in lo else 'healthy' if ('health' in lo or 'saud' in lo) else None)
    if label is None: continue
    cand += [(p, label) for p in sorted(walk_files(d)) if p.lower().endswith(IMG_EXT)]
cand = [(f's{j:05d}', p, lb) for j, (p, lb) in enumerate(cand)]

def do_soy(t):
    k, p, label = t
    mk = exif_make(p)
    if any(u in mk.upper() for u in CFG['drop_uav_makes']):
        return None
    save_small(p, os.path.join(OUT, 'trackB/soy', k + '.jpg'))
    return dict(key=k, src=os.path.relpath(p, SOY), label=label, camera=mk or 'unknown')

res = list(POOL.map(do_soy, cand))
sy = [r for r in res if r is not None]; uav = sum(r is None for r in res)
sy = pd.DataFrame(sy)
assert len(sy) > 0, 'Soybean: no images in Caterpillar / Diabrotica / Healthy folders'
sy.to_csv(os.path.join(OUT, 'splits', 'B_soy.csv'), index=False)
print('Soybean images:', sy.label.value_counts().to_dict(), '| dropped as UAV (EXIF make):', uav)
print('CHECK soybean cameras:', sy.camera.value_counts().head(8).to_dict())
if (sy.camera == 'unknown').all():
    print('NOTE: no EXIF camera tags in this copy, so UAV photos cannot be filtered by camera; reported as a limitation')

# %% [markdown]
# ## 7. Check sheet, fingerprints and report

# %%
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
pal = np.array([[0, 0, 0], [60, 160, 60], [230, 40, 40]], np.uint8)
show = []
for s in STRESS + ['healthy']:
    g = masked[(masked.kind == 'single') & (masked.stress == s)] if s != 'healthy' else masked[masked.kind == 'healthy']
    show += list(g.id.values[:2])
fig, ax = plt.subplots(len(show) // 2, 4, figsize=(16, 2.2 * len(show) // 2))
for j, i in enumerate(show):
    r, c = divmod(j, 2)
    im = np.asarray(Image.open(os.path.join(OUT, 'bracol/img', f'{i}.jpg')))
    m = np.asarray(Image.open(os.path.join(OUT, 'bracol/mask', f'{i}.png')))
    st = masked.set_index('id').loc[i, 'stress']
    ax[r, 2 * c].imshow(im); ax[r, 2 * c].set_title(f'{i}: {NAMES.get(st, st)}', fontsize=9)
    ax[r, 2 * c + 1].imshow(pal[m]); ax[r, 2 * c + 1].set_title('mask: leaf green, symptom red', fontsize=9)
for a in ax.ravel(): a.axis('off')
plt.tight_layout(); plt.savefig(os.path.join(OUT, 'meta', 'check_bracol.png'), dpi=80); plt.close()

def fp(path):
    return hashlib.sha256(open(path, 'rb').read()).hexdigest()[:12]
rep = dict(
    sources=dict(BRACOL=BRACOL, KSEG=KSEG, TUTA=TUTA, SOY=SOY),
    bracol_masked=masked.groupby(['kind', 'stress']).size().rename('n').reset_index().to_dict('records'),
    bracol_photo=int(len(un)), splits=split_tab,
    trackB=dict(train=int(len(kb)), tuta=tt.label.value_counts().to_dict(),
                soy=sy.label.value_counts().to_dict(), soy_uav_dropped=int(uav)),
    fingerprints={os.path.basename(p): fp(p) for p in sorted(glob.glob(os.path.join(OUT, 'splits', '*.csv')))},
    cfg={k: v for k, v in CFG.items() if not k.endswith('root')},
)
json.dump(rep, open(os.path.join(OUT, 'meta', 'report.json'), 'w'), indent=1, default=str)
print(json.dumps(rep['fingerprints'], indent=1))
try:
    from IPython.display import Image as _I, display; display(_I(os.path.join(OUT, 'meta', 'check_bracol.png')))
except Exception:
    pass

# %% [markdown]
# ## 8. Size check (save with Save Version -> Output -> New Dataset `p4-data`)

# %%
tot = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(OUT) for f in fs)
print(f'p4-data: {tot / 1e6:.0f} MB in', sum(len(fs) for _, _, fs in os.walk(OUT)), 'files')
for sub in sorted(os.listdir(OUT)):
    t = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(os.path.join(OUT, sub)) for f in fs)
    print(f'  {sub}: {t / 1e6:.0f} MB')
if os.path.isdir(UNZ) and UNZ.startswith('/kaggle/working'):
    shutil.rmtree(UNZ)
