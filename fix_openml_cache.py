"""Pre-download large OpenML ARFF files via curl (verified MD5) into sklearn cache."""
import os, subprocess, gzip, hashlib, openml, shutil

CACHE = r'C:\Users\Administrator\scikit_learn_data\openml.org'
TMP = r'D:\graduation_project\raw_data\openml_tmp'
os.makedirs(TMP, exist_ok=True)
PROXY = 'http://127.0.0.1:7897'

TARGETS = [41150, 4532, 41159, 41026, 1169, 41147, 1567, 1493, 1486, 4134, 1489]

for did in TARGETS:
    try:
        d = openml.datasets.get_dataset(did)
        expected = d.md5_checksum
        url = d.url  # e.g. https://openml.org/data/v1/download/19335523/MiniBooNE.arff
        fname = os.path.basename(url.split('?')[0])
        fid = url.split('/download/')[1].split('/')[0]
        print(f'[{did}] {fname} url={url} expected_md5={expected}', flush=True)
        raw = os.path.join(TMP, fname)
        r = subprocess.run(['curl', '-sL', '-x', PROXY, url, '-o', raw, '--max-time', '900'],
                           capture_output=True, text=True)
        if r.returncode != 0:
            print(f'  curl failed rc={r.returncode}: {r.stderr[:120]}', flush=True)
            continue
        actual = hashlib.md5(open(raw, 'rb').read()).hexdigest()
        if actual != expected:
            print(f'  MD5 MISMATCH: got {actual}, size={os.path.getsize(raw)}', flush=True)
            continue
        cache_dir = os.path.join(CACHE, 'data', 'v1', 'download', fid)
        os.makedirs(cache_dir, exist_ok=True)
        gz_path = os.path.join(cache_dir, fname + '.gz')
        with open(raw, 'rb') as fin, gzip.open(gz_path, 'wb') as fout:
            shutil.copyfileobj(fin, fout)
        print(f'  OK cached -> {gz_path} ({os.path.getsize(gz_path)/1e6:.1f} MB)', flush=True)
        os.remove(raw)
    except Exception as e:
        print(f'[{did}] ERROR: {type(e).__name__}: {str(e)[:120]}', flush=True)

print('DONE', flush=True)
