"""Leakage / duplicate audit. NOT RUN ON THE STUDY DATA (images unavailable to the revision). Smoke-tested on synthetic images only.
Input CSV columns: path,split,label,source   (split in train/val/test; source e.g. kaggle/additional)
Outputs: leakage_table.csv, duplicate_groups.csv, confounding.json
"""
import argparse, hashlib, json, itertools
import numpy as np, pandas as pd
from PIL import Image
from scipy.fft import dct
from scipy.stats import chi2_contingency

def sha256(p): return hashlib.sha256(open(p, 'rb').read()).hexdigest()
def phash(p, size=32, hs=8):
    im = Image.open(p).convert('L').resize((size, size), Image.LANCZOS)
    d = dct(dct(np.asarray(im, float), axis=0), axis=1)[:hs, :hs]
    return (d > np.median(d[1:, 1:])).flatten()
def dhash(p, hs=8):
    im = Image.open(p).convert('L').resize((hs + 1, hs), Image.LANCZOS); a = np.asarray(im, float)
    return (a[:, 1:] > a[:, :-1]).flatten()
def cramers_v(tab):
    chi2 = chi2_contingency(tab)[0]; n = tab.values.sum(); k = min(tab.shape) - 1
    return float(np.sqrt(chi2 / (n * k))) if k > 0 else float('nan')

def main(a):
    df = pd.read_csv(a.csv)
    df['sha'] = [sha256(p) for p in df.path]
    P = np.array([phash(p) for p in df.path]); D = np.array([dhash(p) for p in df.path])
    # exact duplicates
    ex = df.groupby('sha').filter(lambda g: len(g) > 1)
    ex.sort_values('sha').to_csv('duplicate_groups.csv', index=False)
    # near duplicates (Hamming on pHash and dHash)
    n = len(df); near = []
    for i in range(n):
        hp = (P[i + 1:] != P[i]).sum(1); hd = (D[i + 1:] != D[i]).sum(1)
        for j in np.where((hp <= a.tol) & (hd <= a.tol))[0]: near.append((i, i + 1 + j, int(hp[j]), int(hd[j])))
    rows = []
    for s1, s2 in itertools.combinations(['train', 'val', 'test'], 2):
        e = sum(1 for g in ex.groupby('sha') if {s1, s2} <= set(g[1].split))
        nn = sum(1 for i, j, _, _ in near if {df.split[i], df.split[j]} == {s1, s2})
        rows.append(dict(pair=f'{s1}-{s2}', exact_duplicate_groups_spanning=e, near_duplicate_pairs_spanning=nn))
    rows.append(dict(pair='within-split', exact_duplicate_groups_spanning=int(sum(1 for g in ex.groupby('sha') if g[1].split.nunique() == 1)),
                     near_duplicate_pairs_spanning=int(sum(1 for i, j, _, _ in near if df.split[i] == df.split[j]))))
    pd.DataFrame(rows).to_csv('leakage_table.csv', index=False)
    conf = {}
    if 'source' in df:
        conf['split_vs_source_cramers_v'] = cramers_v(pd.crosstab(df.split, df.source))
        conf['label_vs_source_cramers_v'] = cramers_v(pd.crosstab(df.label, df.source))
        conf['crosstab_label_source'] = pd.crosstab(df.label, df.source).to_dict()
        conf['crosstab_split_source'] = pd.crosstab(df.split, df.source).to_dict()
    json.dump(conf, open('confounding.json', 'w'), indent=1, default=str)
    print(pd.DataFrame(rows).to_string(index=False)); print(conf)
if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('csv'); ap.add_argument('--tol', type=int, default=4); main(ap.parse_args())
