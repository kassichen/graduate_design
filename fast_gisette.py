"""Fast loader for sparse ARFF (Gisette) -> cached npz."""
import gzip, os, time
import numpy as np

GZ = r'C:\Users\Administrator\scikit_learn_data\openml.org\data\v1\download\18631146\gisette.sparse_arff.gz'
NPZ = r'D:\graduation_project\raw_data\gisette_41026.npz'

if os.path.exists(NPZ):
    d = np.load(NPZ)
    print('Loaded cache:', d['X'].shape, d['y'].shape)
    raise SystemExit

t0 = time.time()
n_rows, n_cols = 7000, 5001  # 5000 features + 1 target (index 5000)
X = np.zeros((n_rows, n_cols - 1), dtype=np.float32)
y = np.zeros(n_rows, dtype=np.int32)

with gzip.open(GZ, 'rt') as f:
    row = 0
    in_data = False
    for line in f:
        line = line.strip()
        if not in_data:
            if line.lower().startswith('@data'):
                in_data = True
            continue
        if not (line.startswith('{') and line.endswith('}')):
            continue
        body = line[1:-1]
        items = body.split(',')
        last = items[-1].strip().split()
        cls_idx, cls_val = int(last[0]), float(last[1])
        assert cls_idx == 5000, f'unexpected class idx {cls_idx} at row {row}'
        y[row] = int(cls_val)
        for item in items[:-1]:
            idx_s, val_s = item.strip().split()
            X[row, int(idx_s)] = float(val_s)
        row += 1
        if row % 1000 == 0:
            print(f'  parsed {row} rows ({time.time()-t0:.1f}s)', flush=True)

X = X[:row]
y = y[:row]
np.savez_compressed(NPZ, X=X, y=y)
print('Saved:', NPZ, X.shape, y.shape, 'classes=', np.unique(y), 'time=', round(time.time()-t0,1), 's')
