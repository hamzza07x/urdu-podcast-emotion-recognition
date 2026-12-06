"""Shared utilities for the DLP Phase-2 experiments."""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             cohen_kappa_score, confusion_matrix, f1_score)

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P2 = os.path.join(BASE, "phase2")
DATA = os.path.join(P2, "data")
EMB = os.path.join(P2, "embeddings")
RES = os.path.join(P2, "results")
FIG = os.path.join(P2, "figures")
MODELS = os.path.join(P2, "models")
for d in (RES, FIG, MODELS):
    os.makedirs(d, exist_ok=True)

EMOTIONS = ["neutral", "anger", "sad", "happy", "hopeful", "sarcastic",
            "contempt", "excited", "surprise", "sympathetic", "disgust", "fear"]
E2I = {e: i for i, e in enumerate(EMOTIONS)}

QWEN7 = ["neutral", "anger", "sadness", "happiness", "surprise", "fear", "disgust"]
Q2I = {e: i for i, e in enumerate(QWEN7)}
QWEN_TO_12 = {"neutral": "neutral", "anger": "anger", "sadness": "sad",
              "happiness": "happy", "surprise": "surprise", "fear": "fear",
              "disgust": "disgust"}
# deterministic projection of the 12 human emotions onto Qwen's 7 classes
HUMAN_TO_7 = {"neutral": "neutral", "anger": "anger", "sad": "sadness",
              "happy": "happiness", "hopeful": "happiness", "excited": "happiness",
              "sarcastic": "disgust", "contempt": "disgust", "disgust": "disgust",
              "surprise": "surprise", "fear": "fear", "sympathetic": "sadness"}

GENRES = ["Politics", "Business", "Showbiz", "Social Cultural Issues",
          "Religious", "Crime", "Health", "Sports", "Information Technology",
          "Music", "Education", "Traveling", "Fitness"]


def load_clips():
    D = pd.read_csv(os.path.join(DATA, "clips_all.csv"))
    D["human_idx"] = D.human_label.map(E2I)
    D["qwen12"] = D.qwen_label.map(QWEN_TO_12)
    D["qwen12_idx"] = D.qwen12.map(E2I)
    D["qwen7_idx"] = D.qwen_label.map(Q2I)
    D["human7"] = D.human_label.map(HUMAN_TO_7)
    D["human7_idx"] = D.human7.map(Q2I)
    return D


def load_embeddings(name):
    path = os.path.join(EMB, f"{name}.npy")
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    X = np.load(path)
    assert X.shape[0] == 50319, X.shape
    return X.astype(np.float32)


def episode_table(D):
    return D.groupby("episode").agg(
        n=("segment_id", "size"), genre=("genre", "first"),
        start=("start_s", "min"), end=("start_s", "max")).reset_index()


def make_splits(D, seed=0, test_frac=0.20, val_frac=0.15):
    """Episode-level, genre-stratified split.  Rare genres are kept in train
    where possible so that every class with >=2 episodes appears in train."""
    ep = episode_table(D)
    rng = np.random.default_rng(seed)
    rows = []
    for genre, g in ep.groupby("genre", dropna=False):
        idx = list(g.index)
        rng.shuffle(idx)
        n = len(idx)
        if n == 1:
            parts = {"train": idx}
        elif n == 2:
            parts = {"train": idx[:1], "test": idx[1:]}
        elif n == 3:
            parts = {"train": idx[:1], "val": idx[1:2], "test": idx[2:]}
        else:
            n_test = max(1, int(round(test_frac * n)))
            n_val = max(1, int(round(val_frac * n)))
            n_train = n - n_test - n_val
            if n_train < 1:
                n_train, n_val = 1, max(0, n - 1 - n_test)
            parts = {"train": idx[:n_train],
                     "val": idx[n_train:n_train + n_val],
                     "test": idx[n_train + n_val:]}
        for split, ids in parts.items():
            for i in ids:
                rows.append({"episode": ep.loc[i, "episode"], "split": split,
                             "genre": ep.loc[i, "genre"], "seed": seed})
    S = pd.DataFrame(rows)
    # any episode missing (NaN genre) -> train
    missing = set(ep.episode) - set(S.episode)
    if missing:
        S = pd.concat([S, pd.DataFrame({"episode": list(missing), "split": "train",
                                        "genre": None, "seed": seed})], ignore_index=True)
    return S


def split_frames(D, S):
    m = dict(zip(S.episode, S.split))
    D = D.copy()
    D["split"] = D.episode.map(m).fillna("train")
    return {k: D[D.split == k] for k in ["train", "val", "test"]}


def metrics(y_true, y_pred, labels):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    present = [l for l in labels if np.sum(y_true == l) > 0]
    return {
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "macro_f1_supported": float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0)) if present else 0.0,
        "uar": float(balanced_accuracy_score(y_true, y_pred)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "n": int(len(y_true)),
    }


def per_class_f1(y_true, y_pred, labels, names):
    f1 = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    sup = [int(np.sum(np.asarray(y_true) == l)) for l in labels]
    return pd.DataFrame({"class": names, "f1": f1, "support": sup})


def confusion(y_true, y_pred, labels, names):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return pd.DataFrame(cm, index=names, columns=names)


def class_weights(y, n_classes):
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    w = np.where(counts > 0, len(y) / (n_classes * np.maximum(counts, 1)), 0.0)
    return (w / w[w > 0].mean()).astype(np.float32)


def expand_proba(classes, proba, n_classes):
    """Map predict_proba columns back to global class ids.

    sklearn only returns columns for classes seen during fitting; a Qwen
    12-class model, for example, sees 7 distinct labels.  Without this the
    argmax column index would be misinterpreted as a class id.
    """
    classes = np.asarray(classes).astype(int)
    if proba.shape[1] == n_classes and np.array_equal(classes, np.arange(n_classes)):
        return proba
    out = np.zeros((proba.shape[0], n_classes), dtype=np.float32)
    out[:, classes] = proba
    return out


def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=float)


def bootstrap_ci(values, n_boot=1000, seed=0):
    """Percentile bootstrap CI of the mean of a 1-D array."""
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    means = [rng.choice(values, size=len(values), replace=True).mean()
             for _ in range(n_boot)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
