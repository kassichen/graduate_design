"""Extract Age-ARCHS4 (57873 x 10000) from ARCHS4 H5 column-by-column (robust)."""
import h5py, numpy as np, re, time, os
from collections import Counter

H5 = r'D:\graduation_project\raw_data\human_gene_v2.latest.h5'
OUT = r'D:\graduation_project\raw_data'
N_GENES = 10000
rng = np.random.RandomState(42)

f = h5py.File(H5, 'r')
g = f['meta/samples']
expr = f['data/expression']
n_samples = expr.shape[1]
print('H5 opened', expr.shape, flush=True)

def decode_col(key, chunk=100000):
    ds = g[key]
    out = []
    for i in range(0, n_samples, chunk):
        out.extend([v.decode('utf-8', 'ignore') if isinstance(v, bytes) else str(v)
                    for v in ds[i:i+chunk]])
    return out

# 复用已保存的高变异基因 (从 ibd/age 提取脚本相同 seed 选出)
# 重新计算以保持一致性 (140s) -> 从 ibd.npz 无法还原基因 id, 故重算
print('[1] 选择高变异基因...', flush=True)
probe_idx = np.sort(rng.choice(n_samples, 2000, replace=False))
t0 = time.time()
var_acc = np.zeros(expr.shape[0], dtype=np.float64)
for s in range(0, len(probe_idx), 200):
    blk = np.log1p(expr[:, probe_idx[s:s+200]].astype(np.float32))
    var_acc += blk.var(axis=1)
top_genes = np.sort(np.argsort(var_acc / (len(probe_idx)/200))[-N_GENES:])
print(f'  top {N_GENES} genes in {time.time()-t0:.1f}s', flush=True)

# 年龄标签
print('[2] 提取年龄标签...', flush=True)
chars = decode_col('characteristics_ch1')
age_pat = re.compile(r'(?:^|[,;])\s*age[^:]*:\s*(\d+\.?\d*)\s*(?:years?|yr|y|yo)?', re.I)
age_pat2 = re.compile(r'age\s*[=:]\s*(\d+\.?\d*)', re.I)
age_idx, age_y = [], []
for i, ch in enumerate(chars):
    m = age_pat.search(ch) or age_pat2.search(ch)
    if m:
        v = float(m.group(1))
        if 0 < v < 120:
            age_idx.append(i); age_y.append(v)
print('  age-labeled:', len(age_idx), flush=True)
if len(age_idx) > 57873:
    sel = rng.choice(len(age_idx), 57873, replace=False)
    age_idx = [age_idx[k] for k in sel]
    age_y = [age_y[k] for k in sel]
age_idx = np.asarray(age_idx, dtype=np.int64)
age_y = np.asarray(age_y, dtype=np.float32)
print('  selected:', len(age_idx), flush=True)

# 逐列读取 (健壮, 带重试)
print('[3] 逐列读取表达矩阵...', flush=True)
X = np.zeros((len(age_idx), N_GENES), dtype=np.float32)
t0 = time.time()
for k, c in enumerate(age_idx):
    for attempt in range(5):
        try:
            col = expr[:, c]
            X[k] = np.log1p(col[top_genes].astype(np.float32))
            break
        except OSError as e:
            if attempt == 4:
                raise
            time.sleep(0.5)
    if (k+1) % 2000 == 0:
        el = time.time() - t0
        print(f'  {k+1}/{len(age_idx)} ({el:.1f}s, eta {el/(k+1)*(len(age_idx)-k-1):.0f}s)', flush=True)

np.savez_compressed(os.path.join(OUT, 'age_archs4.npz'), X=X, y=age_y)
print('✅ saved age_archs4.npz', X.shape, 'age range', age_y.min(), age_y.max(), flush=True)
f.close()
