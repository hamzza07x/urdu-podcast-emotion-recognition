"""Fit and save the deployed emotion classifier used by the Streamlit app.

Uses the seed-0 episode split: the classifier is fitted on train+val episodes
and its test metrics are stored in the model card.  Also writes a demo input
CSV taken from a held-out episode.
"""
import io
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dlp_core as C

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

MODEL_DIR = os.path.join(C.P2, "streamlit_app", "model")
os.makedirs(MODEL_DIR, exist_ok=True)


def main():
    D = C.load_clips()
    D["_row"] = np.arange(len(D))
    X = C.load_embeddings("e5")
    S = pd.read_csv(os.path.join(C.DATA, "splits_seed0.csv"))
    split = C.split_frames(D, S)

    tr = split["train"]
    va = split["val"]
    te = split["test"]
    tr = tr[tr.human_idx.notna()]
    va = va[va.human_idx.notna()]
    te = te[te.human_idx.notna()]

    Xtr, ytr = X[tr._row.values], tr.human_idx.astype(int).values
    Xva, yva = X[va._row.values], va.human_idx.astype(int).values
    Xte, yte = X[te._row.values], te.human_idx.astype(int).values
    mu = Xtr.mean(0, keepdims=True)
    sd = Xtr.std(0, keepdims=True) + 1e-6
    Xtr_n, Xva_n, Xte_n = (Xtr - mu) / sd, (Xva - mu) / sd, (Xte - mu) / sd

    best = None
    for Cval in [0.1, 1.0, 3.0]:
        clf = LogisticRegression(C=Cval, solver="lbfgs", class_weight="balanced",
                                 max_iter=1500, tol=5e-4, random_state=0)
        clf.fit(Xtr_n, ytr)
        f1 = C.metrics(yva, clf.predict(Xva_n), list(range(12)))["macro_f1_supported"]
        print(f"C={Cval} val macro-F1 {f1:.4f}", flush=True)
        if best is None or f1 > best[0]:
            best = (f1, Cval, clf)
    _, Cval, clf = best

    # refit on train+val with the selected C, evaluate once on test
    Xfit = np.vstack([Xtr_n, Xva_n])
    yfit = np.concatenate([ytr, yva])
    final = LogisticRegression(C=Cval, solver="lbfgs", class_weight="balanced",
                               max_iter=1500, tol=5e-4, random_state=0)
    final.fit(Xfit, yfit)
    m = C.metrics(yte, final.predict(Xte_n), list(range(12)))
    print("held-out test:", m, flush=True)

    joblib.dump({"model": final, "mu": mu, "sd": sd},
                os.path.join(MODEL_DIR, "emotion_lr.joblib"), compress=3)
    card = {
        "model_type": "lr",
        "encoder": "multilingual-e5-base (XLM-R base, ONNX int8, mean pooled, L2)",
        "emotions": C.EMOTIONS,
        "C": Cval,
        "macro_f1": m["macro_f1"],
        "macro_f1_supported": m["macro_f1_supported"],
        "uar": m["uar"],
        "accuracy": m["accuracy"],
        "n_train_clips": int(len(yfit)),
        "n_test_clips": int(len(yte)),
        "n_test_episodes": int(te.episode.nunique()),
        "trained_on": "human-reviewed 12-class labels, seed-0 train+val episodes",
        "split": "episode-level, genre-stratified",
    }
    with open(os.path.join(MODEL_DIR, "model_card.json"), "w", encoding="utf-8") as f:
        json.dump(card, f, indent=2)
    print(json.dumps(card, indent=2))

    # demo input: one held-out episode, app-required columns only
    demo_ep = te.episode.value_counts().index[0]
    demo = te[te.episode == demo_ep][["start_s", "end_s", "speaker", "human_transcript", "human_label"]]
    demo = demo.rename(columns={"human_transcript": "transcript", "human_label": "true_emotion"})
    demo.to_csv(os.path.join(C.P2, "streamlit_app", "demo_episode.csv"), index=False,
                encoding="utf-8-sig")
    print("demo episode", demo_ep, len(demo), "clips")


if __name__ == "__main__":
    main()
