"""Task 3: genre classification (13 classes) at clip and episode level."""
import os
import sys
import time
import io

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dlp_core as C
from run_task2 import fit_lr, fit_mlp

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SEEDS = [0, 1, 2]
ENCODERS = ["e5", "w2v"]
MODELS = ["lr", "mlp"]
LABELS = list(range(len(C.GENRES)))


def main():
    D = C.load_clips()
    D["_row"] = np.arange(len(D))
    genre_idx = {g: i for i, g in enumerate(C.GENRES)}
    D["genre_idx"] = D.genre.map(genre_idx)
    rows, pred_rows, episode_rows = [], [], []
    runs_path = os.path.join(C.RES, "task3_runs.csv")
    if os.path.exists(runs_path):
        rows = pd.read_csv(runs_path).to_dict("records")
        print(f"resuming: {len(rows)} configurations already done", flush=True)
    done = {(r["encoder"], r["model"], int(r["seed"])) for r in rows}

    for seed in SEEDS:
        if not os.path.exists(os.path.join(C.DATA, f"splits_seed{seed}.csv")):
            C.make_splits(D, seed=seed).to_csv(
                os.path.join(C.DATA, f"splits_seed{seed}.csv"), index=False)
        S = pd.read_csv(os.path.join(C.DATA, f"splits_seed{seed}.csv"))
        split = C.split_frames(D, S)
        for encoder in ENCODERS:
            X = C.load_embeddings(encoder)
            tr, va, te = split["train"], split["val"], split["test"]
            tr = tr[tr.genre_idx.notna()]
            va = va[va.genre_idx.notna()]
            te = te[te.genre_idx.notna()]
            if len(te) == 0:
                continue
            Xtr, Xva, Xte = X[tr._row.values], X[va._row.values], X[te._row.values]
            ytr = tr.genre_idx.astype(int).values
            yva = va.genre_idx.astype(int).values
            yte = te.genre_idx.astype(int).values
            for model_name in MODELS:
                if (encoder, model_name, seed) in done:
                    print(f"{encoder:3s} {model_name:3s} s{seed} cached", flush=True)
                    continue
                t0 = time.time()
                if model_name == "lr":
                    mu = Xtr.mean(0, keepdims=True)
                    sd = Xtr.std(0, keepdims=True) + 1e-6
                    clf, Cval = fit_lr((Xtr - mu) / sd, ytr, (Xva - mu) / sd, yva, len(C.GENRES))
                    proba = C.expand_proba(clf.classes_, clf.predict_proba((Xte - mu) / sd), len(C.GENRES))
                    extra = {"C": Cval}
                else:
                    clf, mu, sd = fit_mlp(Xtr, ytr, Xva, yva, len(C.GENRES), seed)
                    proba = clf.predict_proba((Xte - mu) / sd)
                    extra = {}
                dt = time.time() - t0
                pred = proba.argmax(1)
                m = C.metrics(yte, pred, LABELS)

                # episode-level aggregation: mean predicted probability
                ep = te[["episode", "genre_idx"]].copy()
                ep["pred"] = pred
                for k in range(len(C.GENRES)):
                    ep[f"p{k}"] = proba[:, k]
                agg = ep.groupby("episode").agg(
                    true=("genre_idx", "first"),
                    **{f"p{k}": (f"p{k}", "mean") for k in range(len(C.GENRES))})
                ep_pred = agg[[f"p{k}" for k in range(len(C.GENRES))]].values.argmax(1)
                em = C.metrics(agg.true.astype(int).values, ep_pred, LABELS)
                rows.append({"encoder": encoder, "model": model_name, "seed": seed,
                             "fit_s": dt, "n_train": len(tr), "n_val": len(va),
                             "n_test_clips": len(te), "n_test_episodes": len(agg),
                             **{f"clip_{k}": v for k, v in m.items()},
                             **{f"ep_{k}": v for k, v in em.items()}, **extra})
                pd.DataFrame(rows).to_csv(runs_path, index=False)
                if model_name == "mlp" and encoder == "e5" and seed == 0:
                    pd.DataFrame({"episode": te.episode.values,
                                  "true": te.genre_idx.astype(int).values,
                                  "pred": pred}).to_csv(
                        os.path.join(C.RES, "task3_clip_predictions_seed0.csv"), index=False)
                    agg.to_csv(os.path.join(C.RES, "task3_episode_predictions_seed0.csv"))
                print(f"{encoder:3s} {model_name:3s} s{seed} clipF1 {m['macro_f1_supported']:.3f} "
                      f"epF1 {em['macro_f1_supported']:.3f} epAcc {em['accuracy']:.3f}", flush=True)

    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(C.RES, "task3_runs.csv"), index=False)
    summ = (R.groupby(["encoder", "model"])
             .agg(clip_f1=("clip_macro_f1_supported", "mean"), clip_f1_std=("clip_macro_f1_supported", "std"),
                  ep_f1=("ep_macro_f1_supported", "mean"), ep_f1_std=("ep_macro_f1_supported", "std"),
                  ep_uar=("ep_uar", "mean"), ep_acc=("ep_accuracy", "mean"),
                  ep_acc_std=("ep_accuracy", "std"))
             .reset_index())
    summ.to_csv(os.path.join(C.RES, "task3_summary.csv"), index=False)
    print(summ.to_string(index=False))

    # per-class / confusion for the best clip-level model on seed 0
    pred = pd.read_csv(os.path.join(C.RES, "task3_clip_predictions_seed0.csv"))
    per = C.per_class_f1(pred.true.values, pred.pred.values, LABELS, C.GENRES)
    per.to_csv(os.path.join(C.RES, "task3_per_class_clip.csv"), index=False)
    cm = C.confusion(pred.true.values, pred.pred.values, LABELS, C.GENRES)
    cm.to_csv(os.path.join(C.RES, "task3_confusion_clip.csv"))
    agg = pd.read_csv(os.path.join(C.RES, "task3_episode_predictions_seed0.csv"))
    ep_true = agg.true.astype(int).values
    ep_pred = agg[[f"p{k}" for k in range(len(C.GENRES))]].values.argmax(1)
    per_ep = C.per_class_f1(ep_true, ep_pred, LABELS, C.GENRES)
    per_ep["n_episodes"] = [int(np.sum(ep_true == i)) for i in LABELS]
    per_ep.to_csv(os.path.join(C.RES, "task3_per_class_episode.csv"), index=False)
    C.confusion(ep_true, ep_pred, LABELS, C.GENRES).to_csv(
        os.path.join(C.RES, "task3_confusion_episode.csv"))
    print("\nEpisode-level per genre (seed 0, E5-MLP):")
    print(per_ep.to_string(index=False))


if __name__ == "__main__":
    main()
