"""
从 ARCHS4 原始 H5 提取论文的两个数据集 (10000 高变异基因):
1. Age-ARCHS4: 回归预测年龄 (论文规模 57873 样本)
2. IBD: 3分类 (UC / CD / Control), 来自 GSE193677 (2489 样本)

表达矩阵: data/expression (67186 genes × 1133451 samples), uint32 counts
输出: raw_data/age_archs4.npz, raw_data/ibd.npz
"""
import h5py, numpy as np, re, time, os
from collections import Counter

H5 = r'D:\graduation_project\raw_data\human_gene_v2.latest.h5'
OUT = r'D:\graduation_project\raw_data'
os.makedirs(OUT, exist_ok=True)
N_GENES = 10000
rng = np.random.RandomState(42)

f = h5py.File(H5, 'r')
g = f['meta/samples']
expr = f['data/expression']
n_samples = expr.shape[1]
print(f'expression: {expr.shape}, chunks={expr.chunks}', flush=True)

def decode_col(key, chunk=100000):
    ds = g[key]
    out = []
    for i in range(0, n_samples, chunk):
        out.extend([v.decode('utf-8', 'ignore') if isinstance(v, bytes) else str(v)
                    for v in ds[i:i+chunk]])
    return out

t0 = time.time()
chars = decode_col('characteristics_ch1')
series = decode_col('series_id')
print('metadata decoded in', round(time.time()-t0,1), 's', flush=True)

# ---------- 1. 选择 10000 个高变异基因 (基于 2000 个随机样本) ----------
print('\n[1] 选择高变异基因...', flush=True)
probe_idx = np.sort(rng.choice(n_samples, 2000, replace=False))
t0 = time.time()
# 分块读取 (避免一次性 2000×67186 uint32 = 537MB)
var_acc = np.zeros(expr.shape[0], dtype=np.float64)
var_acc2 = np.zeros(expr.shape[0], dtype=np.float64)
for s in range(0, len(probe_idx), 200):
    blk = expr[:, probe_idx[s:s+200]].astype(np.float32)
    blk = np.log1p(blk)
    var_acc += blk.var(axis=1)
    var_acc2 += 1
gene_var = var_acc / var_acc2
top_genes = np.sort(np.argsort(gene_var)[-N_GENES:])
print(f'  top {N_GENES} genes selected in {time.time()-t0:.1f}s', flush=True)

def extract_samples(sample_idx, y, name, batch=500):
    """按连续区间批量读取表达矩阵，并取 top_genes 行"""
    sample_idx = np.asarray(sample_idx, dtype=np.int64)
    y = np.asarray(y)
    order = np.argsort(sample_idx)
    sidx = sample_idx[order]
    y_ord = y[order]
    X = np.zeros((len(sidx), N_GENES), dtype=np.float32)
    t0 = time.time()
    for start in range(0, len(sidx), batch):
        end = min(start + batch, len(sidx))
        cols = sidx[start:end]
        # 连续样本块读取; 若跨度太大则逐列读
        if cols[-1] - cols[0] < 2000:
            blk = expr[:, cols[0]:cols[-1]+1]
            local = (cols - cols[0])
            blk = blk[:, local]
        else:
            blk = expr[:, cols]
        blk = np.log1p(blk[top_genes, :].T.astype(np.float32))
        X[start:end] = blk
        if (start // batch) % 10 == 0:
            print(f'  {name}: {end}/{len(sidx)} ({time.time()-t0:.1f}s)', flush=True)
    # 恢复原始顺序
    inv = np.empty_like(order)
    inv[order] = np.arange(len(order))
    return X[inv], y_ord[inv]

# ---------- 2. IBD 数据集 ----------
print('\n[2] 提取 IBD 数据集...', flush=True)
ibd_idx, ibd_y = [], []
age_pat = re.compile(r'(?:^|[,;])\s*age[^:]*:\s*(\d+\.?\d*)\s*(?:years?|yr|y|yo)?', re.I)
age_pat2 = re.compile(r'age\s*[=:]\s*(\d+\.?\d*)', re.I)
for i, (ch, se) in enumerate(zip(chars, series)):
    if 'GSE193677' in se:
        m = re.search(r'ibd_disease\s*:\s*([^,]+)', ch)
        if m:
            lab = m.group(1).strip()
            if lab in ('UC', 'CD', 'Control'):
                ibd_idx.append(i)
                ibd_y.append({'Control': 0, 'UC': 1, 'CD': 2}[lab])
print('  IBD samples:', len(ibd_idx), 'labels:', Counter(ibd_y), flush=True)
X_ibd, y_ibd = extract_samples(ibd_idx, ibd_y, 'IBD')
np.savez_compressed(os.path.join(OUT, 'ibd.npz'), X=X_ibd, y=y_ibd)
print('  saved ibd.npz', X_ibd.shape, flush=True)

# ---------- 3. Age-ARCHS4 数据集 ----------
print('\n[3] 提取 Age-ARCHS4 数据集...', flush=True)
age_idx, age_y = [], []
for i, ch in enumerate(chars):
    m = age_pat.search(ch) or age_pat2.search(ch)
    if m:
        v = float(m.group(1))
        if 0 < v < 120:
            age_idx.append(i)
            age_y.append(v)
print('  age-labeled samples:', len(age_idx), flush=True)
# 论文规模 57873; 随机抽样到该规模
if len(age_idx) > 57873:
    sel = rng.choice(len(age_idx), 57873, replace=False)
    age_idx = [age_idx[k] for k in sel]
    age_y = [age_y[k] for k in sel]
X_age, y_age = extract_samples(age_idx, age_y, 'Age-ARCHS4')
np.savez_compressed(os.path.join(OUT, 'age_archs4.npz'), X=X_age, y=y_age)
print('  saved age_archs4.npz', X_age.shape, 'age range:', y_age.min(), y_age.max(), flush=True)

f.close()
print('\n✅ 完成!', flush=True)
