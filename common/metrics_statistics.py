"""Metrics, bootstrap CIs, paired tests and calibration from ONE prediction file. NOT RUN ON STUDY PREDICTIONS (unavailable). Smoke-tested on synthetic data.
Input CSV: y_true (0..2), p0,p1,p2 (softmax). Optional second file for paired comparison (same row order).
Class order assumed: 0=Bad, 1=Fair, 2=Good  -> CHECK against the authors' label encoding before use.
"""
import argparse, json
import numpy as np, pandas as pd
from scipy.stats import binomtest, rankdata, chi2_contingency
from scipy.optimize import minimize_scalar
K = 3
def conf_mat(y, p): m = np.zeros((K, K), int); np.add.at(m, (y, p), 1); return m
def auc_ovr(y, P):
    out = []
    for k in range(K):
        pos = y == k; r = rankdata(P[:, k]); n1, n0 = pos.sum(), (~pos).sum()
        out.append((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
    return np.array(out)
def mcc(m):
    t = m.sum(1); p = m.sum(0); c = np.trace(m); s = m.sum()
    den = np.sqrt(float(s * s - (p * p).sum())) * np.sqrt(float(s * s - (t * t).sum()))
    return (c * s - (t * p).sum()) / den if den else 0.0
def summary(y, P):
    pr = P.argmax(1); m = conf_mat(y, pr); tp = np.diag(m)
    prec = tp / np.maximum(m.sum(0), 1); rec = tp / np.maximum(m.sum(1), 1); f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    a = auc_ovr(y, P)
    return dict(acc=tp.sum() / m.sum(), macro_f1=f1.mean(), macro_auc=a.mean(), mcc=mcc(m), prec=prec, rec=rec, f1=f1, auc=a, cm=m)
def ece(y, P, bins=15):
    conf = P.max(1); ok = (P.argmax(1) == y); e = 0
    for lo, hi in zip(np.linspace(0, 1, bins + 1)[:-1], np.linspace(0, 1, bins + 1)[1:]):
        s = (conf > lo) & (conf <= hi)
        if s.any(): e += s.mean() * abs(ok[s].mean() - conf[s].mean())
    return e
def brier(y, P): return float(((P - np.eye(K)[y]) ** 2).sum(1).mean())
def temp_scale(y, P):
    L = np.log(np.clip(P, 1e-12, 1))
    def nll(T):
        z = L / T; z = z - z.max(1, keepdims=True); lp = z - np.log(np.exp(z).sum(1, keepdims=True)); return -lp[np.arange(len(y)), y].mean()
    r = minimize_scalar(nll, bounds=(0.05, 10), method='bounded'); return r.x, r.fun
def boot(y, P, B=2000, seed=0):
    rng = np.random.default_rng(seed); n = len(y); R = []
    for _ in range(B):
        i = rng.integers(0, n, n); s = summary(y[i], P[i]); R.append([s['acc'], s['macro_f1'], s['macro_auc'], s['mcc']])
    R = np.array(R); return {k: [float(np.percentile(R[:, j], 2.5)), float(np.percentile(R[:, j], 97.5))] for j, k in enumerate(['acc', 'macro_f1', 'macro_auc', 'mcc'])}
def mcnemar(y, Pa, Pb):
    ca, cb = Pa.argmax(1) == y, Pb.argmax(1) == y; b = int((ca & ~cb).sum()); c = int((~ca & cb).sum())
    return dict(a_only_correct=b, b_only_correct=c, exact_p=float(binomtest(b, b + c, 0.5).pvalue) if b + c else 1.0)
def main(a):
    d = pd.read_csv(a.pred); y = d.y_true.values.astype(int); P = d[['p0', 'p1', 'p2']].values
    s = summary(y, P); T, nll = temp_scale(y, P)
    out = dict(n=len(y), accuracy=s['acc'], macro_f1=s['macro_f1'], macro_auc=s['macro_auc'], mcc=s['mcc'],
               per_class=dict(precision=s['prec'].tolist(), recall=s['rec'].tolist(), f1=s['f1'].tolist(), auc=s['auc'].tolist()),
               confusion_matrix=s['cm'].tolist(), bootstrap95=boot(y, P, a.boot), ECE=ece(y, P), Brier=brier(y, P), temperature=T)
    if a.other:
        o = pd.read_csv(a.other); out['mcnemar_vs_other'] = mcnemar(y, P, o[['p0', 'p1', 'p2']].values)
    json.dump(out, open(a.out, 'w'), indent=1, default=float); print(json.dumps(out, indent=1, default=float))
if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('pred'); ap.add_argument('--other'); ap.add_argument('--boot', type=int, default=2000); ap.add_argument('--out', default='metrics.json'); main(ap.parse_args())
