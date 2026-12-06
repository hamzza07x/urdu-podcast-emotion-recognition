"""Task 2: emotion classification on text embeddings.

Trains Logistic Regression and a neural MLP on top of each encoder, for both
label sets (Qwen labels vs human labels), for the 12-class and 7-class
settings, over three episode-level splits.  Everything is evaluated on the
human-labelled held-out episodes.
"""
import os
import sys
import time
import io

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dlp_core as C
from numpy_mlp import train_mlp

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SEEDS = [0, 1, 2]
ENCODERS = ["e5", "w2v"]
MODELS = ["lr", "mlp"]
TARGETS = ["qwen", "human"]
SETTINGS = [12, 7]


def prepare(D, split, target, n_classes, encoder):
    """Return train/val/test arrays for one configuration."""
    tr = split["train"]
    va = split["val"]
    te = split["test"]
    if target == "qwen":
        ycol = "qwen12_idx" if n_classes == 12 else "qwen7_idx"
        tr = tr[tr[ycol].notna()]
        va = va[va[ycol].notna()]
    else:
        ycol = "human_idx" if n_classes == 12 else "human7_idx"
        tr = tr[tr[ycol].notna()]
        va = va[va[ycol].notna()]
    te = te[te.human_idx.notna()] if n_classes == 12 else te[te.human7_idx.notna()]
    ycol_test = "human_idx" if n_classes == 12 else "human7_idx"
    return tr, va, te, ycol, ycol_test


def fit_lr(Xtr, ytr, Xva, yva, n_classes):
    best = None
    for Cval in [0.1, 1.0]:
        clf = LogisticRegression(C=Cval, solver="lbfgs", class_weight="balanced",
                                 max_iter=1500, tol=5e-4, random_state=0)
        clf.fit(Xtr, ytr)
        pred = clf.predict(Xva)
        f1 = C.metrics(yva, pred, np.unique(yva))["macro_f1_supported"]
        if best is None or f1 > best[0]:
            best = (f1, Cval, clf)
    return best[2], best[1]


def fit_mlp(Xtr, ytr, Xva, yva, n_classes, seed):
    mu = Xtr.mean(0, keepdims=True)
    sd = Xtr.std(0, keepdims=True) + 1e-6
    Xtr = (Xtr - mu) / sd
    Xva = (Xva - mu) / sd
    cw = C.class_weights(ytr, n_classes)
    model, f1 = train_mlp(Xtr, ytr, Xva, yva, n_classes, hidden=256, dropout=0.25,
                          lr=1e-3, batch_size=256, epochs=60, patience=8,
                          class_weight=cw, seed=seed, verbose=False)
    return model, mu, sd


def main():
    D = C.load_clips()
    D["_row"] = np.arange(len(D))
    runs_path = os.path.join(C.RES, "task2_runs.csv")
    rows = pd.read_csv(runs_path).to_dict("records") if os.path.exists(runs_path) else []
    done = {(r["encoder"], r["model"], r["target"], int(r["n_classes"]), int(r["seed"]))
            for r in rows}
    if rows:
        print(f"resuming: {len(done)} configurations already done", flush=True)
    preds_store = {}
    rows_store = {}
    probs_path = os.path.join(C.RES, "task2_test_probs.npz")
    rowsnpz_path = os.path.join(C.RES, "task2_test_rows.npz")
    if os.path.exists(probs_path) and os.path.exists(rowsnpz_path) and rows:
        preds_store = dict(np.load(probs_path))
        rows_store = dict(np.load(rowsnpz_path))

    def save_outputs():
        R = pd.DataFrame(rows)
        R.to_csv(runs_path, index=False)
        np.savez_compressed(probs_path, **preds_store)
        np.savez_compressed(rowsnpz_path, **{k: v.astype(np.int32) for k, v in rows_store.items()})
        return R

    for seed in SEEDS:
        S = C.make_splits(D, seed=seed)
        S.to_csv(os.path.join(C.DATA, f"splits_seed{seed}.csv"), index=False)
        split = C.split_frames(D, S)
        for encoder in ENCODERS:
            X = C.load_embeddings(encoder)
            for target in TARGETS:
                for n_classes in SETTINGS:
                    tr, va, te, ycol, ycol_test = prepare(D, split, target, n_classes, encoder)
                    Xtr = X[tr._row.values]
                    Xva = X[va._row.values] if len(va) else Xtr[:1]
                    Xte = X[te._row.values]
                    ytr = tr[ycol].astype(int).values
                    yva = va[ycol].astype(int).values if len(va) else ytr[:1]
                    yte = te[ycol_test].astype(int).values
                    labels = list(range(n_classes))
                    for model_name in MODELS:
                        key = f"{encoder}_{model_name}_{target}_{n_classes}_s{seed}"
                        if (encoder, model_name, target, n_classes, seed) in done:
                            print(f"{key:40s} cached", flush=True)
                            continue
                        t0 = time.time()
                        if model_name == "lr":
                            # LR on normalised embeddings is stable; still standardise
                            mu = Xtr.mean(0, keepdims=True)
                            sd = Xtr.std(0, keepdims=True) + 1e-6
                            clf, Cval = fit_lr((Xtr - mu) / sd, ytr, (Xva - mu) / sd, yva, n_classes)
                            proba = C.expand_proba(clf.classes_, clf.predict_proba((Xte - mu) / sd), n_classes)
                            pred = proba.argmax(1)
                            extra = {"C": Cval}
                        else:
                            clf, mu, sd = fit_mlp(Xtr, ytr, Xva, yva, n_classes, seed)
                            proba = clf.predict_proba((Xte - mu) / sd)
                            pred = proba.argmax(1)
                            extra = {}
                        dt = time.time() - t0
                        m = C.metrics(yte, pred, labels)
                        row = {"encoder": encoder, "model": model_name, "target": target,
                               "n_classes": n_classes, "seed": seed, "fit_s": dt,
                               "n_train": len(tr), "n_val": len(va), "n_test": len(te), **m, **extra}
                        rows.append(row)
                        preds_store[key] = proba.astype(np.float16)
                        rows_store[key] = te._row.values
                        save_outputs()
                        print(f"{key:40s} macroF1 {m['macro_f1']:.4f} "
                              f"sup {m['macro_f1_supported']:.4f} UAR {m['uar']:.4f}", flush=True)

    R = save_outputs()
    summ = (R.groupby(["encoder", "model", "target", "n_classes"])
             .agg(macro_f1_mean=("macro_f1", "mean"), macro_f1_std=("macro_f1", "std"),
                  sup_mean=("macro_f1_supported", "mean"), sup_std=("macro_f1_supported", "std"),
                  uar_mean=("uar", "mean"), uar_std=("uar", "std"),
                  acc_mean=("accuracy", "mean"), acc_std=("accuracy", "std"))
             .reset_index())
    summ.to_csv(os.path.join(C.RES, "task2_summary.csv"), index=False)
    print(summ.to_string(index=False))

    # ---- Qwen vs human agreement -----------------------------------------
    both = D[D.human_idx.notna() & D.qwen12_idx.notna()]
    k12 = float(cohen_kappa_score(both.human_idx.astype(int), both.qwen12_idx.astype(int)))
    both7 = D[D.human7_idx.notna() & D.qwen7_idx.notna()]
    k7 = float(cohen_kappa_score(both7.human7_idx.astype(int), both7.qwen7_idx.astype(int)))
    cm12 = C.confusion(both.human_idx.astype(int), both.qwen12_idx.astype(int), list(range(12)), C.EMOTIONS)
    cm7 = C.confusion(both7.human7_idx.astype(int), both7.qwen7_idx.astype(int), list(range(7)), C.QWEN7)
    cm12.to_csv(os.path.join(C.RES, "qwen_human_confusion_12.csv"))
    cm7.to_csv(os.path.join(C.RES, "qwen_human_confusion_7.csv"))
    per = C.per_class_f1(both.human_idx.astype(int), both.qwen12_idx.astype(int), list(range(12)), C.EMOTIONS)
    per["recall"] = [float(np.mean(both.qwen12_idx.astype(int)[both.human_idx.astype(int) == i] == i))
                     for i in range(12)]
    per.to_csv(os.path.join(C.RES, "qwen_human_per_class.csv"), index=False)
    agreement = {"cohen_kappa_12": k12, "cohen_kappa_7": k7,
                 "n_both": int(len(both)),
                 "qwen_neutral_share": float((both.qwen12 == "neutral").mean()),
                 "human_neutral_share": float((both.human_label == "neutral").mean())}
    C.save_json(agreement, os.path.join(C.RES, "task2_agreement.json"))
    print("agreement", agreement)
    print("\nQwen vs human per-class (12):")
    print(per.to_string(index=False))


if __name__ == "__main__":
    main()
