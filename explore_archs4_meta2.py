"""Refined exploration: age regex and IBD GSE193677 labels."""
import h5py, numpy as np, re, time
from collections import Counter

H5 = r'D:\graduation_project\raw_data\human_gene_v2.latest.h5'
f = h5py.File(H5, 'r')
g = f['meta/samples']
n = len(g['geo_accession'])

def decode_col(key, chunk=50000):
    ds = g[key]
    out = []
    for i in range(0, n, chunk):
        vals = ds[i:i+chunk]
        out.extend([v.decode('utf-8', 'ignore') if isinstance(v, bytes) else str(v) for v in vals])
    return out

chars = decode_col('characteristics_ch1')
source = decode_col('source_name_ch1')
title = decode_col('title')
series = decode_col('series_id')

# Age: proper patterns
age_pat = re.compile(r'(?:^|[,;])\s*age[^:]*:\s*(\d+\.?\d*)\s*(?:years?|yr|y|yo)?', re.I)
age_pat2 = re.compile(r'age\s*[=:]\s*(\d+\.?\d*)', re.I)
age_hits = []
for i, c in enumerate(chars):
    m = age_pat.search(c) or age_pat2.search(c)
    if m:
        v = float(m.group(1))
        if 0 < v < 120:
            age_hits.append((i, v))
print('strict age samples:', len(age_hits), flush=True)
for i, v in age_hits[:10]:
    print(f'  [{i}] age={v} chars={chars[i][:160]!r}', flush=True)

# IBD GSE193677
gse = np.array(['GSE193677' in s for s in series])
print('\nGSE193677 samples:', int(gse.sum()), flush=True)
print('  titles sample:', [title[i][:120] for i in np.where(gse)[0][:6]], flush=True)
print('  chars sample:', [chars[i][:160] for i in np.where(gse)[0][:6]], flush=True)
# Extract label from title
labels = Counter()
for i in np.where(gse)[0]:
    t = title[i].lower()
    if 'crohn' in t: labels['CD'] += 1
    elif 'ulcerative colitis' in t or 'uc' in t: labels['UC'] += 1
    elif 'non-ibd' in t or 'control' in t or 'healthy' in t: labels['Control'] += 1
    else: labels['other'] += 1
print('  GSE193677 labels:', labels, flush=True)
f.close()
