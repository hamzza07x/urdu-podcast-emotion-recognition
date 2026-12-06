import os, sys, time
import numpy as np
sys.path.insert(0, r"D:\p230577\DLP project\phase2\scripts")
import dlp_core as C
from sklearn.linear_model import LogisticRegression

D = C.load_clips(); D["_row"] = np.arange(len(D))
S = C.make_splits(D, seed=0)
sp = C.split_frames(D, S)
X = C.load_embeddings("e5")
tr = sp["train"][sp["train"].qwen12_idx.notna()]
va = sp["val"][sp["val"].qwen12_idx.notna()]
te = sp["test"][sp["test"].human_idx.notna()]
Xtr = X[tr._row.values]; Xva = X[va._row.values]; Xte = X[te._row.values]
ytr = tr.qwen12_idx.astype(int).values; yva = va.qwen12_idx.astype(int).values
yte = te.human_idx.astype(int).values
mu = Xtr.mean(0, keepdims=True); sd = Xtr.std(0, keepdims=True) + 1e-6
Xtr = (Xtr - mu) / sd; Xva = (Xva - mu) / sd; Xte = (Xte - mu) / sd

for mi, tol in [(500, 1e-3), (1000, 1e-3), (1500, 5e-4)]:
    t0 = time.time()
    clf = LogisticRegression(C=1.0, solver="lbfgs", class_weight="balanced",
                             max_iter=mi, tol=tol, random_state=0)
    clf.fit(Xtr, ytr)
    dt = time.time() - t0
    pv = clf.predict(Xva); pt = clf.predict(Xte)
    fv = C.metrics(yva, pv, np.unique(yva))["macro_f1_supported"]
    mt = C.metrics(yte, pt, list(range(12)))
    print(f"iter {mi} tol {tol}: {dt:.1f}s n_iter {clf.n_iter_} valF1 {fv:.4f} "
          f"testF1 {mt['macro_f1']:.4f} UAR {mt['uar']:.4f}", flush=True)
