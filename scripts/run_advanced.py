"""Advanced component: learning from noisy labels with forward loss correction.

Qwen's labels are treated as a noisy observation of the human emotion.  The
noise-transition matrix T[j, k] = P(qwen7 = k | human7 = j) is estimated on the
training and validation episodes, and a 7-class MLP trained on Qwen labels is
corrected with p_noisy = p_model @ T.  The corrected model is compared with an
uncorrected Qwen-trained MLP on human-labelled held-out episodes.
"""
import os
import sys
import io
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dlp_core as C
from numpy_mlp import train_mlp

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SEEDS = [0, 1, 2]
NC = 7


def estimate_noise(d):
    both = d[d.human7_idx.notna() & d.qwen7_idx.notna()]
    T = np.zeros((NC, NC), dtype=np.float32)
    for j, k in zip(both.human7_idx.astype(int), both.qwen7_idx.astype(int)):
        T[j, k] += 1
    T = T / np.clip(T.sum(1, keepdims=True), 1, None)
    return T, len(both)


def main():
    D = C.load_clips()
    D["_row"] = np.arange(len(D))
    Xall = C.load_embeddings("e5")
    rows = []
    per_class = []
    T_store = None

    for seed in SEEDS:
        S = pd.read_csv(os.path.join(C.DATA, f"splits_seed{seed}.csv"))
        split = C.split_frames(D, S)
        tr, va, te = split["train"], split["val"], split["test"]
        trq = tr[tr.qwen7_idx.notna()]
        vaq = va[va.qwen7_idx.notna()]
        # noise matrix from train+val clips that have both labels
        T, n_both = estimate_noise(pd.concat([tr, va]))
        if seed == 0:
            T_store = T
        print("seed", seed, "noise matrix from", n_both, "clips", flush=True)

        te_h = te[te.human7_idx.notna()]
        yte = te_h.human7_idx.astype(int).values
        Xte = Xall[te_h._row.values]

        for corrected in [False, True]:
            mu = Xall[trq._row.values].mean(0, keepdims=True)
            sd = Xall[trq._row.values].std(0, keepdims=True) + 1e-6
            Xtr = (Xall[trq._row.values] - mu) / sd
            Xva = (Xall[vaq._row.values] - mu) / sd
            ytr = trq.qwen7_idx.astype(int).values
            yva = vaq.qwen7_idx.astype(int).values
            model, f1v = train_mlp(
                Xtr, ytr, Xva, yva, NC, hidden=256, dropout=0.25, lr=1e-3,
                batch_size=256, epochs=60, patience=8,
                class_weight=C.class_weights(ytr, NC),
                correction=T if corrected else None, seed=seed)
            proba = model.predict_proba((Xte - mu) / sd)
            pred = proba.argmax(1)
            m = C.metrics(yte, pred, list(range(NC)))
            rows.append({"seed": seed, "method": "forward_correction" if corrected else "qwen_baseline",
                         **m})
            if seed == 0:
                pc = C.per_class_f1(yte, pred, list(range(NC)), C.QWEN7)
                pc["method"] = "forward_correction" if corrected else "qwen_baseline"
                pc["recall"] = [float(np.mean(pred[yte == i] == i)) if np.sum(yte == i) else np.nan
                                for i in range(NC)]
                per_class.append(pc)
            print(f"  {'corrected' if corrected else 'baseline ':10s} F1 {m['macro_f1']:.4f} UAR {m['uar']:.4f}", flush=True)

    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(C.RES, "advanced_runs.csv"), index=False)
    summ = R.groupby("method").agg(f1_mean=("macro_f1", "mean"),
                                   f1_std=("macro_f1", lambda x: x.std(ddof=0)),
                                   uar_mean=("uar", "mean"),
                                   uar_std=("uar", lambda x: x.std(ddof=0))).reset_index()
    summ.to_csv(os.path.join(C.RES, "advanced_summary.csv"), index=False)
    print(summ.to_string(index=False))

    if per_class:
        P = pd.concat(per_class)
        P.to_csv(os.path.join(C.RES, "advanced_per_class.csv"), index=False)
        piv = P.pivot(index="class", columns="method", values="f1").reindex(C.QWEN7)
        print(piv.to_string())

    # noise matrix figure and csv
    if T_store is not None:
        pd.DataFrame(T_store, index=C.QWEN7, columns=C.QWEN7).to_csv(
            os.path.join(C.RES, "advanced_noise_matrix.csv"))
        fig, ax = plt.subplots(figsize=(6.4, 5.2))
        im = ax.imshow(T_store, cmap="viridis")
        ax.set_xticks(range(NC), C.QWEN7, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(NC), C.QWEN7, fontsize=8)
        ax.set_xlabel("Qwen label (7-class)"); ax.set_ylabel("human label (7-class)")
        ax.set_title("Estimated noise transition P(Qwen | human)")
        fig.colorbar(im, ax=ax, label="probability")
        fig.tight_layout()
        fig.savefig(os.path.join(C.FIG, "fig_noise_matrix.png"), dpi=180)
        plt.close(fig)


if __name__ == "__main__":
    main()
