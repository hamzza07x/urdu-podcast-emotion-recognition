import sys, time
import numpy as np
sys.path.insert(0, r"D:\p230577\DLP project\phase2\scripts")
import dlp_core as C
import run_task2 as T

D = C.load_clips(); D["_row"] = np.arange(len(D))
S = C.make_splits(D, seed=0); sp = C.split_frames(D, S)
X = C.load_embeddings("e5")
tr = sp["train"][sp["train"].human_idx.notna()]
va = sp["val"][sp["val"].human_idx.notna()]
te = sp["test"][sp["test"].human_idx.notna()]
Xtr = X[tr._row.values]; Xva = X[va._row.values]; Xte = X[te._row.values]
ytr = tr.human_idx.astype(int).values; yva = va.human_idx.astype(int).values
yte = te.human_idx.astype(int).values
t0 = time.time()
clf, mu, sd = T.fit_mlp(Xtr, ytr, Xva, yva, 12, seed=0)
dt = time.time() - t0
p = clf.predict_proba((Xte - mu) / sd)
m = C.metrics(yte, p.argmax(1), list(range(12)))
print(f"MLP {dt:.1f}s F1 {m['macro_f1']:.4f} sup {m['macro_f1_supported']:.4f} UAR {m['uar']:.4f}")
