"""Task 4: emotion trends over time, transition matrices and permutation tests."""
import os
import sys
import io
import json
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial.distance import jensenshannon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dlp_core as C

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BIN_S = 300
EMO7 = C.QWEN7
EMO12 = C.EMOTIONS
COLORS = plt.cm.tab20(np.linspace(0, 1, 20))


def bin_table(D, label_col):
    d = D[D[label_col].notna() & D.genre.notna()].copy()
    d["bin"] = (d.start_s // BIN_S).astype(int)
    g = d.groupby(["episode", "genre", "bin", label_col]).size().rename("n").reset_index()
    tot = g.groupby(["episode", "genre", "bin"]).n.transform("sum")
    g["share"] = g.n / tot
    return g


def genre_trend(g, emos):
    """Mean share per genre/bin/emotion with bootstrap CI over episodes."""
    out = []
    rng = np.random.default_rng(0)
    for (genre, b), sub in g.groupby(["genre", "bin"]):
        mat = (sub.pivot_table(index="episode", columns="emotion", values="share",
                               aggfunc="sum", fill_value=0)
                  .reindex(columns=emos, fill_value=0))
        vals_mat = mat.values.astype(float)
        n_ep = len(vals_mat)
        boot = vals_mat[rng.integers(0, n_ep, size=(400, n_ep))].mean(1)
        lo = np.percentile(boot, 2.5, axis=0)
        hi = np.percentile(boot, 97.5, axis=0)
        for j, e in enumerate(emos):
            out.append({"genre": genre, "bin": b, "emotion": e,
                        "mean": float(vals_mat[:, j].mean()),
                        "lo": float(lo[j]), "hi": float(hi[j]), "n_episodes": n_ep})
    return pd.DataFrame(out)


def plot_trends(trend, emos, title, path, genres=None, ncol=3, figsize=None):
    avail = [g for g in C.GENRES if g in trend.genre.unique()]
    if genres is not None:
        avail = [g for g in genres if g in avail]
    n = len(avail)
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=figsize or (13, 3.0 * nrow), sharex=True, sharey=True)
    axes = np.array(axes).reshape(-1)
    for ax, genre in zip(axes, avail):
        sub = trend[trend.genre == genre]
        for i, e in enumerate(emos):
            s = sub[sub.emotion == e].sort_values("bin")
            if len(s) == 0:
                continue
            ax.plot(s.bin * 5, s["mean"], label=e, color=COLORS[i % 20], lw=1.6)
            ax.fill_between(s.bin * 5, s.lo, s.hi, color=COLORS[i % 20], alpha=0.12, linewidth=0)
        n_ep = int(sub.n_episodes.max())
        ax.set_title(f"{genre} (n={n_ep} eps)", fontsize=9)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.25)
    for ax in axes[len(avail):]:
        ax.axis("off")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=7, loc="lower center", bbox_to_anchor=(0.5, 0.005),
               fontsize=8, frameon=False)
    fig.suptitle(title, fontsize=13)
    fig.supxlabel("minutes from start of episode", y=0.045, fontsize=9)
    fig.tight_layout(rect=[0, 0.09, 1, 0.96])
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def transition_matrix(d, label_col, emos):
    counts = np.zeros((len(emos), len(emos)))
    idx = {e: i for i, e in enumerate(emos)}
    for ep, sub in d.sort_values("start_s").groupby("episode"):
        seq = sub[label_col].tolist()
        for a, b in zip(seq[:-1], seq[1:]):
            counts[idx[a], idx[b]] += 1
    row = counts.sum(1, keepdims=True)
    return counts / np.clip(row, 1, None)


def js(p, q):
    p = np.asarray(p, dtype=float) + 1e-12
    q = np.asarray(q, dtype=float) + 1e-12
    return float(jensenshannon(p / p.sum(), q / q.sum(), base=2) ** 2)


def permutation_test(d, label_col, emos, n_perm=1000, seed=0):
    """Test whether at least two genres differ in their emotion mix.
    Statistic: maximum pairwise Jensen-Shannon divergence between the
    genre-level emotion distributions; genre labels are permuted over episodes."""
    ep = (d.groupby(["episode", "genre", label_col]).size()
          .unstack(fill_value=0).reset_index())
    ep[emos] = ep.reindex(columns=emos, fill_value=0)
    X = ep[emos].values.astype(float)
    X = X / np.clip(X.sum(1, keepdims=True), 1, None)
    genres = ep.genre.values
    def stat(labels):
        dists = {g: X[labels == g].mean(0) for g in np.unique(labels)}
        vals = [js(dists[a], dists[b]) for a, b in combinations(dists, 2)]
        return max(vals) if vals else 0.0
    obs = stat(genres)
    rng = np.random.default_rng(seed)
    null = np.array([stat(rng.permutation(genres)) for _ in range(n_perm)])
    p = float((1 + np.sum(null >= obs)) / (n_perm + 1))
    # pairwise observed JS
    dists = {g: X[genres == g].mean(0) for g in np.unique(genres)}
    pairs = [{"a": a, "b": b, "js": js(dists[a], dists[b])}
             for a, b in combinations(dists, 2)]
    pairs.sort(key=lambda x: -x["js"])
    return {"observed_max_js": obs, "p_value": p, "null_mean": float(null.mean()),
            "null_p95": float(np.percentile(null, 95)), "top_pairs": pairs[:8]}


def main():
    D = C.load_clips()
    D["q7name"] = D.qwen_label
    D["h7name"] = D.human7
    results = {}

    for tag, col, emos in [("qwen", "q7name", EMO7), ("human7", "h7name", EMO7)]:
        d = D[D[col].notna() & D.genre.notna()].copy()
        g = bin_table(d.rename(columns={col: "emo"}), "emo")
        # bin_table uses the label column's position in groupby; rename to a fixed col
        g = g.rename(columns={"emo": "emotion"})
        trend = genre_trend(g, emos)
        trend.to_csv(os.path.join(C.RES, f"task4_trends_{tag}.csv"), index=False)
        plot_trends(trend, emos, f"Emotion trends by genre - {tag.upper()} labels",
                    os.path.join(C.FIG, f"fig_trends_{tag}.png"))
        print(tag, "trend rows", len(trend), flush=True)
        results[f"trend_{tag}"] = (trend.groupby(["genre", "emotion"])["mean"].mean()
                                   .round(3).unstack().to_dict(orient="index"))

    # 12-class human trends (supplementary)
    d = D[D.human_label.notna() & D.genre.notna()].copy()
    g = bin_table(d.rename(columns={"human_label": "emo"}), "emo").rename(columns={"emo": "emotion"})
    trend12 = genre_trend(g, EMO12)
    trend12.to_csv(os.path.join(C.RES, "task4_trends_human12.csv"), index=False)
    plot_trends(trend12, EMO12, "Emotion trends by genre - HUMAN 12-class labels",
                os.path.join(C.FIG, "fig_trends_human12.png"))

    # heatmap of average emotion mix
    for tag, col, emos in [("qwen", "q7name", EMO7), ("human7", "h7name", EMO7)]:
        d = D[D[col].notna() & D.genre.notna()]
        mat = pd.crosstab(d.genre, d[col], normalize="index").reindex(
            index=[g for g in C.GENRES if g in d.genre.unique()], columns=emos, fill_value=0)
        fig, ax = plt.subplots(figsize=(8, 5))
        im = ax.imshow(mat.values, aspect="auto", cmap="magma")
        ax.set_xticks(range(len(emos)), emos, rotation=45, ha="right")
        ax.set_yticks(range(len(mat)), mat.index)
        ax.set_title(f"Average emotion mix by genre - {tag}")
        fig.colorbar(im, ax=ax, label="share")
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                ax.text(j, i, f"{mat.values[i, j]:.2f}", ha="center", va="center",
                        color="w" if mat.values[i, j] < 0.5 else "k", fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(C.FIG, f"fig_emotion_mix_{tag}.png"), dpi=170)
        plt.close(fig)

    # transition matrices for genres with >= 5 episodes
    for tag, col, emos in [("qwen", "q7name", EMO7), ("human", "h7name", EMO7)]:
        d = D[D[col].notna() & D.genre.notna()].copy()
        genres = [g for g in C.GENRES if (d.genre == g).sum() > 0 and d[d.genre == g].episode.nunique() >= 5]
        fig, axes = plt.subplots(2, int(np.ceil(len(genres) / 2)), figsize=(16, 6.5))
        axes = axes.reshape(-1)
        trans = {}
        for ax, genre in zip(axes, genres):
            T = transition_matrix(d[d.genre == genre], col, emos)
            trans[genre] = T.round(4).tolist()
            im = ax.imshow(T, cmap="Blues", vmin=0, vmax=1)
            ax.set_xticks(range(len(emos)), emos, rotation=45, ha="right", fontsize=7)
            ax.set_yticks(range(len(emos)), emos, fontsize=7)
            ax.set_title(genre, fontsize=9)
            for i in range(len(emos)):
                for j in range(len(emos)):
                    if T[i, j] > 0.05:
                        ax.text(j, i, f"{T[i, j]:.2f}", ha="center", va="center",
                                fontsize=6, color="w" if T[i, j] > 0.5 else "k")
        for ax in axes[len(genres):]:
            ax.axis("off")
        fig.suptitle(f"Emotion transition matrices - {tag} labels (row = from, col = to)")
        fig.tight_layout()
        fig.savefig(os.path.join(C.FIG, f"fig_transitions_{tag}.png"), dpi=170)
        plt.close(fig)
        C.save_json(trans, os.path.join(C.RES, f"task4_transitions_{tag}.json"))

    # permutation tests
    for tag, col, emos in [("qwen", "q7name", EMO7), ("human", "h7name", EMO7)]:
        d = D[D[col].notna() & D.genre.notna()]
        res = permutation_test(d, col, emos)
        results[f"permutation_{tag}"] = res
        print(tag, "permutation p", res["p_value"], "maxJS", round(res["observed_max_js"], 4))

    # restricted test: genres with at least five episodes.  One-episode genres
    # make the maximum pairwise JS statistic extremely noisy, so the all-genre
    # test has almost no power; the restricted test is the informative one.
    for tag, col, emos in [("qwen", "q7name", EMO7), ("human", "h7name", EMO7)]:
        d = D[D[col].notna() & D.genre.notna()]
        counts = d.groupby("genre").episode.nunique()
        keep = counts[counts >= 5].index
        res5 = permutation_test(d[d.genre.isin(keep)], col, emos, n_perm=1000)
        results[f"permutation_{tag}_min5"] = res5
        print(tag, "min5 permutation p", res5["p_value"],
              "maxJS", round(res5["observed_max_js"], 4), "genres", len(keep))

    # Qwen vs human disagreement
    dis = []
    for genre in [g for g in C.GENRES if g in D.genre.unique()]:
        d = D[D.genre == genre]
        q = d.q7name.value_counts(normalize=True).reindex(EMO7, fill_value=0).values
        h = d.h7name.value_counts(normalize=True).reindex(EMO7, fill_value=0).values
        dis.append({"genre": genre, "js_divergence": js(q, h),
                    "qwen_neutral": q[0], "human_neutral": h[0],
                    "n_episodes": d.episode.nunique()})
    dis = pd.DataFrame(dis).sort_values("js_divergence", ascending=False)
    dis.to_csv(os.path.join(C.RES, "task4_qwen_human_genre_divergence.csv"), index=False)
    results["qwen_human_divergence"] = dis.to_dict(orient="records")
    C.save_json(results, os.path.join(C.RES, "task4_results.json"))
    print(dis.to_string(index=False))


if __name__ == "__main__":
    main()
