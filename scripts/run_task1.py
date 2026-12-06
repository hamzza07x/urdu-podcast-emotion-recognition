"""Task 1: text embeddings, autoencoder visualisation and correction analysis."""
import os
import sys
import io
import json
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dlp_core as C
from numpy_mlp import train_autoencoder
from embed import embed_e5, tokenize_urdu, E5_DIR

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def plot_tsne(Z, labels, names, title, path, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(Z), size=min(6000, len(Z)), replace=False)
    print("t-SNE on", len(idx), "points", flush=True)
    ts = TSNE(n_components=2, perplexity=30, init="pca", random_state=seed,
              max_iter=800, verbose=0).fit_transform(Z[idx])
    fig, ax = plt.subplots(figsize=(8, 6.5))
    cmap = plt.cm.tab20
    for k, name in enumerate(names):
        m = labels[idx] == k
        if m.sum() == 0:
            continue
        ax.scatter(ts[m, 0], ts[m, 1], s=4, alpha=0.55, label=name,
                   color=cmap(k % 20), linewidths=0)
    ax.set_title(title)
    ax.set_xticks([]); ax.set_yticks([])
    ax.legend(markerscale=3, fontsize=7, loc="best", ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def embed_assigned():
    A = pd.read_csv(os.path.join(C.DATA, "assigned_episodes.csv"))
    A = A.sort_values(["episode", "segment_id"]).reset_index(drop=True)
    orig_path = os.path.join(C.EMB, "e5_assigned_orig.npy")
    corr_path = os.path.join(C.EMB, "e5_assigned_corr.npy")
    if not os.path.exists(orig_path):
        embed_e5(A.transcript.fillna("").tolist(), orig_path)
    if not os.path.exists(corr_path):
        embed_e5(A.human_transcript_a.fillna("").tolist(), corr_path)
    return A, np.load(orig_path), np.load(corr_path)


def w2v_assigned(A):
    from gensim.models import KeyedVectors
    kv_path = os.path.join(C.EMB, "w2v.kv")
    if not os.path.exists(kv_path):
        return None, None
    kv = KeyedVectors.load(kv_path)
    def doc(t):
        vs = [kv[w] for w in tokenize_urdu(t) if w in kv]
        if not vs:
            return np.zeros(kv.vector_size, dtype=np.float32)
        v = np.mean(vs, 0)
        return v / (np.linalg.norm(v) + 1e-9)
    Xo = np.vstack([doc(t) for t in A.transcript.fillna("")])
    Xc = np.vstack([doc(t) for t in A.human_transcript_a.fillna("")])
    return Xo, Xc


def downstream_eval(X_train, y_train, X_eval, y_eval, n_classes=12):
    mu = X_train.mean(0, keepdims=True)
    sd = X_train.std(0, keepdims=True) + 1e-6
    clf = LogisticRegression(C=1.0, solver="lbfgs", class_weight="balanced",
                             max_iter=1500, tol=5e-4, random_state=0)
    clf.fit((X_train - mu) / sd, y_train)
    pred = clf.predict((X_eval - mu) / sd)
    return C.metrics(y_eval, pred, list(range(n_classes)))


def main():
    D = C.load_clips()
    D["_row"] = np.arange(len(D))
    res = {}
    t0 = time.time()

    # ------------- autoencoder on E5 embeddings --------------------------
    X = C.load_embeddings("e5")
    mu, sd = X.mean(0, keepdims=True), X.std(0, keepdims=True) + 1e-6
    Xs = (X - mu) / sd
    ae, losses = train_autoencoder(Xs, n_bottleneck=32, n_hidden=256,
                                   epochs=35, batch=256, lr=1e-3, seed=0, verbose=True)
    Z = ae.encode(Xs)
    np.save(os.path.join(C.EMB, "e5_ae32.npy"), Z)
    res["ae_final_mse"] = float(losses[-1])
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.plot(losses)
    ax.set_xlabel("epoch"); ax.set_ylabel("MSE"); ax.set_title("Autoencoder reconstruction loss")
    fig.tight_layout(); fig.savefig(os.path.join(C.FIG, "fig_ae_loss.png"), dpi=170); plt.close(fig)
    print("AE done in", round(time.time() - t0, 1), "s", flush=True)

    # t-SNE coloured by emotion and genre
    plot_tsne(Z, D.human_idx.fillna(-1).astype(int).values, C.EMOTIONS,
              "Autoencoder bottleneck (E5) coloured by human emotion",
              os.path.join(C.FIG, "fig_tsne_emotion.png"))
    gidx = {g: i for i, g in enumerate(C.GENRES)}
    plot_tsne(Z, D.genre.map(gidx).fillna(-1).astype(int).values, C.GENRES,
              "Autoencoder bottleneck (E5) coloured by genre",
              os.path.join(C.FIG, "fig_tsne_genre.png"))

    # W2V autoencoder / tsne if available
    try:
        Xw = C.load_embeddings("w2v")
        muw, sdw = Xw.mean(0, keepdims=True), Xw.std(0, keepdims=True) + 1e-6
        aew, _ = train_autoencoder((Xw - muw) / sdw, n_bottleneck=32, n_hidden=128,
                                   epochs=25, batch=256, lr=1e-3, seed=0)
        Zw = aew.encode((Xw - muw) / sdw)
        np.save(os.path.join(C.EMB, "w2v_ae32.npy"), Zw)
        plot_tsne(Zw, D.human_idx.fillna(-1).astype(int).values, C.EMOTIONS,
                  "Autoencoder bottleneck (Word2Vec) coloured by human emotion",
                  os.path.join(C.FIG, "fig_tsne_emotion_w2v.png"))
        res["w2v_available"] = True
    except FileNotFoundError:
        print("W2V embeddings not available yet; skipping")
        res["w2v_available"] = False

    # ------------- transcript correction analysis -----------------------
    A, Eo, Ec = embed_assigned()
    cos = np.sum(Eo * Ec, 1) / (np.linalg.norm(Eo, axis=1) * np.linalg.norm(Ec, axis=1) + 1e-9)
    A["cos_e5"] = cos
    A["l2_e5"] = np.linalg.norm(Eo - Ec, axis=1)
    A["word_delta"] = A.word_count_corr - A.word_count_orig
    A["exact_same"] = (A.transcript.fillna("") == A.human_transcript_a.fillna(""))
    res["correction"] = {
        "n_clips": int(len(A)),
        "exact_same_share": float(A.exact_same.mean()),
        "mean_cosine_e5": float(cos.mean()),
        "median_cosine_e5": float(np.median(cos)),
        "share_cos_gt_099": float((cos > 0.99).mean()),
        "share_cos_lt_095": float((cos < 0.95).mean()),
        "mean_l2_e5": float(A.l2_e5.mean()),
        "corpus_word_change_pct": float(100 * (A.word_count_corr.sum() - A.word_count_orig.sum()) / A.word_count_orig.sum()),
    }

    # downstream: train on all episodes except the four assigned ones
    assigned_eps = set(A.episode)
    train_mask = (~D.episode.isin(assigned_eps)) & D.human_idx.notna()
    ytr = D.human_idx[train_mask].astype(int).values
    Xtr = C.load_embeddings("e5")[D._row[train_mask].values]
    yte = A.human_label.map(C.E2I).values
    res["correction"]["downstream_e5_original"] = downstream_eval(Xtr, ytr, Eo, yte)
    res["correction"]["downstream_e5_corrected"] = downstream_eval(Xtr, ytr, Ec, yte)

    if res.get("w2v_available"):
        Wo, Wc = w2v_assigned(A)
        if Wo is not None:
            cosw = np.sum(Wo * Wc, 1) / (np.linalg.norm(Wo, axis=1) * np.linalg.norm(Wc, axis=1) + 1e-9)
            A["cos_w2v"] = cosw
            Xw = C.load_embeddings("w2v")
            res["correction"]["mean_cosine_w2v"] = float(cosw.mean())
            res["correction"]["downstream_w2v_original"] = downstream_eval(
                Xw[D._row[train_mask].values], ytr, Wo, yte)
            res["correction"]["downstream_w2v_corrected"] = downstream_eval(
                Xw[D._row[train_mask].values], ytr, Wc, yte)

    A.to_csv(os.path.join(C.RES, "task1_correction_clips.csv"), index=False)
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    ax.hist(cos, bins=50, color="#4c72b0")
    ax.set_xlabel("cosine(original transcript, corrected transcript)")
    ax.set_ylabel("clips"); ax.set_title("Effect of transcript corrections on E5 embeddings")
    fig.tight_layout(); fig.savefig(os.path.join(C.FIG, "fig_correction_cosine.png"), dpi=170); plt.close(fig)

    # embedding geometry: cosine to genre / emotion centroids (separability)
    def centroid_stats(Xe, labels, names):
        Xn = Xe / (np.linalg.norm(Xe, axis=1, keepdims=True) + 1e-9)
        cents = {}
        for k, n in enumerate(names):
            m = labels == k
            if m.sum():
                v = Xn[m].mean(0); cents[n] = v / (np.linalg.norm(v) + 1e-9)
        intra = []
        for k, n in enumerate(names):
            m = labels == k
            if m.sum() > 1:
                intra.append(float(np.mean(Xn[m] @ cents[n])))
        return float(np.mean(intra)) if intra else float("nan"), len(cents)
    res["separability_e5_emotion"], _ = centroid_stats(X, D.human_idx.fillna(-1).astype(int).values, C.EMOTIONS)
    res["separability_e5_genre"], _ = centroid_stats(X, D.genre.map(gidx).fillna(-1).astype(int).values, C.GENRES)

    C.save_json(res, os.path.join(C.RES, "task1_results.json"))
    print(json.dumps(res, indent=2, default=float))


if __name__ == "__main__":
    main()
