"""Explore ARCHS4 sample metadata for Age and IBD cohorts (memory-safe)."""
import h5py, numpy as np, re, time
from collections import Counter

H5 = r'D:\graduation_project\raw_data\human_gene_v2.latest.h5'
f = h5py.File(H5, 'r')
g = f['meta/samples']
n = len(g['geo_accession'])
print('n samples:', n, flush=True)

def decode_col(key, chunk=50000):
    ds = g[key]
    out = []
    for i in range(0, n, chunk):
        vals = ds[i:i+chunk]
        out.extend([v.decode('utf-8', 'ignore') if isinstance(v, bytes) else str(v) for v in vals])
    return out

t0 = time.time()
chars = decode_col('characteristics_ch1')
print('chars done', round(time.time()-t0,1), 's', flush=True)
source = decode_col('source_name_ch1')
title = decode_col('title')
series = decode_col('series_id')
print('all metadata loaded', round(time.time()-t0,1), 's', flush=True)

# Age keyword
age_mask = np.array(['age' in c.lower() or 'age' in s.lower() for c, s in zip(chars, source)])
print('\nsamples with age keyword:', int(age_mask.sum()), flush=True)
cnt = 0
for i in np.where(age_mask)[0]:
    if cnt >= 8: break
    print(f'  [{i}] chars={chars[i][:160]!r} | source={source[i][:80]!r}', flush=True)
    cnt += 1

# IBD keywords
ibd_kw = ['crohn', 'ulcerative colitis', 'inflammatory bowel', 'ibd']
ibd_mask = np.array([any(k in (c+' '+s+' '+t).lower() for k in ibd_kw)
                     for c, s, t in zip(chars, source, title)])
print('\nIBD keyword samples:', int(ibd_mask.sum()), flush=True)
cnt = 0
for i in np.where(ibd_mask)[0]:
    if cnt >= 8: break
    print(f'  [{i}] chars={chars[i][:160]!r} | source={source[i][:80]!r} | title={title[i][:60]!r}', flush=True)
    cnt += 1

print('\nTop IBD series:', Counter(series[i] for i in np.where(ibd_mask)[0]).most_common(15), flush=True)
f.close()
