"""Assemble Phase2_Experiment.ipynb from the experiment artefacts.

The notebook is written once and then executed with nbconvert so that all
outputs (tables, figures, error examples) are stored in the file.
"""
import os

import nbformat as nbf

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P2 = os.path.join(BASE, "phase2")
OUT = os.path.join(P2, "Phase2_Experiment.ipynb")

nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s))
code = lambda s: cells.append(nbf.v4.new_code_cell(s))

md(r"""# DLP Phase 2 — Text-Based Emotion Recognition for Urdu Podcast Clips

**Task:** two text encoders, emotion classification with Qwen vs human labels, emotion trends over time, an interactive app, and an advanced component that learns from noisy labels.

**Dataset:** 306 annotated episodes of *Kamran Khan On My Radar* released with the course, containing **50,319 deduplicated 24-second clips** with human emotion labels, Qwen emotion labels and episode-level genre labels. 49,713 clips have a human label and 50,051 have a Qwen label; the remaining clips are kept for embedding/trend analysis but excluded from supervised training.

**Pipeline at a glance**

1. Harmonise 60 distinct raw human emotion strings into 12 emotions; map 90 raw genre strings into 13 genres.
2. Build episode-level, genre-stratified splits for three seeds (no episode appears in two splits).
3. Encode every clip with (A) multilingual-e5-base (XLM-R base, ONNX int8) and (B) Word2Vec trained on the corpus.
4. Train Logistic Regression and a NumPy MLP for 12-class and 7-class emotion recognition, on Qwen labels and on human labels; **all models are evaluated on human-labelled held-out episodes**.
5. Genre classification at clip and episode level.
6. Emotion trends in 5-minute bins with bootstrap CIs, transition matrices and permutation tests.
7. Advanced: estimate the Qwen→human noise-transition matrix and apply forward loss correction.

> **Reproducibility.** Every artefact in this notebook is produced by the scripts in `phase2/scripts/`. Set `RUN_TRAINING = True` in the next cell to rebuild the dataset, embeddings, features and all model results from scratch (about 5 hours on CPU). With `RUN_TRAINING = False` the notebook loads the cached results and executes in under a minute.

> **Google Colab.** Upload the `phase2_colab` folder (or unzip it under `/content`), run `pip install -q -r requirements_colab.txt`, open this notebook and choose *Run all*. The path finder below locates the project automatically; no edits are needed.
""")

code(r"""%matplotlib inline
import os, sys, json, warnings
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from IPython.display import display, Image, Markdown

warnings.filterwarnings("ignore")
BASE = os.getcwd()
def find_phase2(start):
    here = os.path.abspath(start)
    while True:
        if os.path.isfile(os.path.join(here, "scripts", "dlp_core.py")):
            return here
        cand = os.path.join(here, "phase2")
        if os.path.isfile(os.path.join(cand, "scripts", "dlp_core.py")):
            return cand
        parent = os.path.dirname(here)
        if parent == here:
            raise RuntimeError("Could not locate the phase2 directory")
        here = parent

P2 = find_phase2(BASE)
sys.path.insert(0, os.path.join(P2, "scripts"))
import dlp_core as C

pd.set_option("display.width", 170)
pd.set_option("display.max_columns", 80)
pd.set_option("display.max_colwidth", 90)
print("numpy", np.__version__, "| pandas", pd.__version__)

RES, FIG, EMB = C.RES, C.FIG, C.EMB

def show_img(name, width=900):
    path = name if os.path.isabs(name) else os.path.join(FIG, name)
    if os.path.exists(path):
        display(Image(filename=path, width=width))
    else:
        print("missing figure:", path)

def load_json(name):
    with open(os.path.join(RES, name), encoding="utf-8") as f:
        return json.load(f)
""")

code(r"""RUN_TRAINING = False   # set True to rebuild every artefact from scratch

def run(script, *args):
    import subprocess
    cmd = [sys.executable, os.path.join(P2, "scripts", script), *args]
    print(">>", " ".join(cmd))
    subprocess.run(cmd, check=True)

if RUN_TRAINING:
    run("prep_data.py")          # released CSVs -> clips_all.csv
    run("embed.py", "all")       # E5 + Word2Vec embeddings
    run("features.py")           # TF-IDF / SVD third representation
    for s in ["run_task1.py", "run_task2.py", "run_task3.py",
              "run_task4.py", "run_advanced.py", "train_app_model.py"]:
        run(s)
""")

md(r"""## 1. Data harmonisation and label space

The released per-episode CSVs contain free-text emotion and genre annotations written by different annotators. We normalise them deterministically:

* **Emotion:** 60 distinct raw human strings → 12 classes (`neutral, anger, sad, happy, hopeful, sarcastic, contempt, excited, surprise, sympathetic, disgust, fear`). Case/whitespace variants and spelling variants are merged; compound labels such as `happy/excited` are resolved to the dominant label. 13 ambiguous strings (71 clips) are left unlabelled rather than guessed; in total 606 clips lack a usable human label, 535 because the raw annotation is missing.
* **Genre:** 90 raw strings → 13 classes. `Food` is outside the 13-genre label space. `Fitness` is retained in the 13-class label space but has one clip and no episode, so it has zero support.
* **7-class projection** (to compare with Qwen): sad/sympathetic→sadness, happy/hopeful/excited→happiness, sarcastic/contempt/disgust→disgust; the remaining classes keep their names.
""")

code(r"""D = C.load_clips()
D["_row"] = np.arange(len(D))
print("clips:", len(D), "| episodes:", D.episode.nunique(), "| columns:", len(D.columns))
dur = (D.end_s - D.start_s).dropna()
print(f"clip duration  mean {dur.mean():.1f}s  median {dur.median():.1f}s  p95 {dur.quantile(.95):.1f}s")
display(D[["episode", "segment_id", "speaker", "start_s", "end_s",
           "human_transcript", "human_label", "qwen_label", "genre"]].head(3))""")

code(r"""emo = pd.DataFrame({
    "human": D.human_label.value_counts(),
    "qwen_12": D.qwen12.value_counts(),
}).reindex(C.EMOTIONS).fillna(0).astype(int)
emo["human_share_%"] = (100 * emo.human / emo.human.sum()).round(1)
emo["qwen_share_%"] = (100 * emo.qwen_12 / emo.qwen_12.sum()).round(1)
print("Emotion label counts (human labels are the evaluation target)")
display(emo)

gen = (D.groupby("genre")
        .agg(clips=("segment_id", "size"), episodes=("episode", "nunique"))
        .reindex(C.GENRES).fillna(0).astype(int)
        .sort_values("episodes", ascending=False))
print("\nGenre label counts (episode-level label, repeated on each clip)")
display(gen)
print("Episodes with missing genre:", D[D.genre.isna()].episode.nunique())""")

code(r"""# 12 -> 7 projection used to compare with Qwen's label space
proj = pd.DataFrame({"human_12": C.EMOTIONS,
                     "human_7": [C.HUMAN_TO_7[e] for e in C.EMOTIONS]})
counts7 = D.human7.value_counts().reindex(C.QWEN7).fillna(0).astype(int)
proj["clips_in_class_7"] = [int(counts7[C.HUMAN_TO_7[e]]) for e in C.EMOTIONS]
display(proj)
print("\n7-class human totals:")
display(counts7.to_frame("clips"))
print("Qwen totals:")
display(D.qwen_label.value_counts().reindex(C.QWEN7).fillna(0).astype(int).to_frame("clips"))""")

md(r"""### Episode-level splits

Splits are made **over episodes**, stratified by genre, with three seeds. Rare genres are kept in training whenever possible (a 1-episode genre goes to train; a 2-episode genre contributes one test episode). We verify that the episode sets are disjoint.""")

code(r"""S = pd.read_csv(os.path.join(C.DATA, "splits_seed0.csv"))
assert S.episode.nunique() == S.shape[0], "episode appears twice in the split file"
piv = (S.pivot_table(index="genre", columns="split", values="episode",
                     aggfunc="nunique", fill_value=0)
        .reindex([g for g in C.GENRES if g in S.genre.values]))
piv["total"] = piv.sum(1)
display(piv)
sp = C.split_frames(D, S)
print({k: (len(v), v.episode.nunique()) for k, v in sp.items()}, "(clips, episodes)")
print("overlap train/test episodes:", len(set(sp["train"].episode) & set(sp["test"].episode)))
print("overlap train/val episodes:  ", len(set(sp["train"].episode) & set(sp["val"].episode)))""")

md(r"""## 2. Text encoders

| Encoder | Model | Dim | Trained on | Why |
|---|---|---|---|---|
| **A** | `multilingual-e5-base` (XLM-R base), ONNX int8 | 768 | 100+ languages, web-scale | Strong multilingual transfer for Urdu |
| **B** | Word2Vec skip-gram, mean-pooled | 300 | the 50,319 podcast transcripts | Domain-specific, cheap, interpretable baseline |
| **C** (analysis) | TF-IDF char 2–5-grams → SVD | 256 | the corpus | Fast sparse baseline |

E5 embeddings are mean-pooled over the attention mask and L2-normalised. Word2Vec is trained with `vector_size=300, window=6, min_count=3, sg=1, negative=10, epochs=8`. The Streamlit app uses E5 + Logistic Regression because it is fast and compact enough for the 2-minute CPU budget, not because it has the highest accuracy (the MLP is stronger but heavier).""")

code(r"""rows = []
for name, dim, kind in [("e5", 768, "multilingual-e5-base (XLM-R base), ONNX int8"),
                        ("w2v", 300, "Word2Vec skip-gram trained on this corpus"),
                        ("tfidf_svd", 256, "TF-IDF char 2-5 grams -> SVD")]:
    p = os.path.join(EMB, name + ".npy")
    if os.path.exists(p):
        X = np.load(p, mmap_mode="r")
        rows.append({"encoder": name, "kind": kind, "shape": str(X.shape),
                     "mean_norm": round(float(np.linalg.norm(np.asarray(X[:2000]), axis=1).mean()), 3)})
    else:
        rows.append({"encoder": name, "kind": kind, "shape": "not generated", "mean_norm": None})
display(pd.DataFrame(rows))
Xe5 = C.load_embeddings("e5")
print("E5 dtype", Xe5.dtype, "| L2 norm of first 5:", np.linalg.norm(Xe5[:5], axis=1).round(4))""")

md(r"""## 3. Task 1 — embedding quality, autoencoder and transcript-correction analysis

We train a 768→256→32→256→768 autoencoder on the E5 embeddings (NumPy implementation, Adam, 35 epochs) and visualise the 32-D bottleneck with t-SNE. We also measure how the Phase-1 transcript corrections change the embedding and downstream emotion predictions on the four assigned episodes.""")

code(r"""t1 = load_json("task1_results.json")
print(json.dumps({k: v for k, v in t1.items() if k != "correction"}, indent=2, default=float))
print("\nTranscript correction (assigned episodes):")
print(json.dumps(t1["correction"], indent=2, default=float))""")

code(r"""show_img("fig_tsne_emotion.png", 780)
show_img("fig_tsne_genre.png", 780)
show_img("fig_correction_cosine.png", 620)""")

md(r"""## 4. Task 2 — emotion classification (Qwen vs human labels)

Protocol: for each seed we train on the training episodes and select hyper-parameters on the validation episodes. **The test set is always the human-labelled held-out episodes**, even when the model was trained on Qwen labels. This lets us answer: *can Qwen labels replace human labels?*

Metrics: macro-F1 over all 12 classes (`macro_f1`) and over classes present in the test set (`macro_f1_supported`), plus unbalanced accuracy (UAR). Results are mean ± std over three episode-level splits.""")

code(r"""R2 = pd.read_csv(os.path.join(RES, "task2_runs.csv"))
def ms(g, col):
    return f"{g[col].mean():.3f} ± {g[col].std(ddof=0):.3f}"
tab = (R2.groupby(["target", "n_classes", "encoder", "model"])
        .apply(lambda g: pd.Series({
            "macro_F1": ms(g, "macro_f1"),
            "macro_F1_supported": ms(g, "macro_f1_supported"),
            "UAR": ms(g, "uar"),
            "accuracy": ms(g, "accuracy"),
            "fit_s": round(g.fit_s.mean(), 1)}))
        .reset_index())
display(tab)
best = R2.sort_values("macro_f1_supported", ascending=False).iloc[0]
print("Best configuration by mean supported macro-F1:")
print(best[["encoder", "model", "target", "n_classes", "seed",
            "macro_f1_supported", "uar", "accuracy"]].to_string())""")

code(r"""# Qwen vs human agreement on the same clips
ag = load_json("task2_agreement.json")
print(json.dumps(ag, indent=2))
per = pd.read_csv(os.path.join(RES, "qwen_human_per_class.csv"))
display(per)

cm = pd.read_csv(os.path.join(RES, "qwen_human_confusion_12.csv"), index_col=0)
fig, ax = plt.subplots(figsize=(7.5, 6))
im = ax.imshow(cm.values, cmap="Blues")
ax.set_xticks(range(12), C.EMOTIONS, rotation=45, ha="right")
ax.set_yticks(range(12), C.EMOTIONS)
ax.set_xlabel("Qwen label"); ax.set_ylabel("human label")
ax.set_title("Qwen vs human confusion (12 classes)")
for i in range(12):
    for j in range(12):
        if cm.values[i, j]:
            ax.text(j, i, cm.values[i, j], ha="center", va="center", fontsize=6,
                    color="w" if cm.values[i, j] > cm.values.max() / 2 else "k")
fig.colorbar(im, ax=ax, label="clips")
fig.tight_layout(); plt.show()""")

md(r"""### Error analysis

We reload the test-set probabilities of the best 12-class human-trained model, show its confusion matrix, and print representative errors with the transcript snippet, true label and predicted label.""")

code(r"""key = "e5_mlp_human_12_s0"
probs = np.load(os.path.join(RES, "task2_test_probs.npz"))[key]
rows = np.load(os.path.join(RES, "task2_test_rows.npz"))[key]
pred = probs.argmax(1)
true = D.iloc[rows].human_idx.astype(int).values
m = C.metrics(true, pred, list(range(12)))
print(key, {k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()})

cmx = C.confusion(true, pred, list(range(12)), C.EMOTIONS)
fig, ax = plt.subplots(figsize=(8, 6.5))
im = ax.imshow(cmx.values, cmap="Blues")
ax.set_xticks(range(12), C.EMOTIONS, rotation=45, ha="right")
ax.set_yticks(range(12), C.EMOTIONS)
ax.set_xlabel("predicted"); ax.set_ylabel("true")
ax.set_title("E5-MLP, human labels, seed 0 held-out episodes")
for i in range(12):
    for j in range(12):
        if cmx.values[i, j]:
            ax.text(j, i, cmx.values[i, j], ha="center", va="center", fontsize=6,
                    color="w" if cmx.values[i, j] > cmx.values.max() / 2 else "k")
fig.colorbar(im, ax=ax, label="clips")
fig.tight_layout(); plt.show()

err = D.iloc[rows].copy()
err["true"] = [C.EMOTIONS[i] for i in true]
err["pred"] = [C.EMOTIONS[i] for i in pred]
err["conf"] = probs.max(1)
wrong = err[err.true != err.pred].sort_values("conf", ascending=False)
print("error rate:", round(len(wrong) / len(err), 3), "|", len(wrong), "errors")
display(wrong[["episode", "start_s", "human_transcript", "true", "pred", "conf"]].head(12))""")

md(r"""## 5. Task 3 — genre classification (13 classes)

The genre label is episode-level, so clip-level classification is an auxiliary task. We report both clip-level scores and **episode-level scores obtained by averaging clip probabilities within an episode**.""")

code(r"""R3 = pd.read_csv(os.path.join(RES, "task3_runs.csv"))
tab3 = (R3.groupby(["encoder", "model"])
        .agg(clip_F1=("clip_macro_f1_supported", lambda x: f"{x.mean():.3f} ± {x.std(ddof=0):.3f}"),
             episode_F1=("ep_macro_f1_supported", lambda x: f"{x.mean():.3f} ± {x.std(ddof=0):.3f}"),
             episode_UAR=("ep_uar", lambda x: f"{x.mean():.3f} ± {x.std(ddof=0):.3f}"),
             episode_acc=("ep_accuracy", lambda x: f"{x.mean():.3f} ± {x.std(ddof=0):.3f}"),
             episodes=("n_test_episodes", "mean"))
        .reset_index())
display(tab3)""")

code(r"""per3 = pd.read_csv(os.path.join(RES, "task3_per_class_episode.csv"))
display(per3)
cm3 = pd.read_csv(os.path.join(RES, "task3_confusion_episode.csv"), index_col=0)
labels3 = [g for g in C.GENRES if g in cm3.index]
fig, ax = plt.subplots(figsize=(8.5, 7))
im = ax.imshow(cm3.loc[labels3, labels3].values, cmap="Blues")
ax.set_xticks(range(len(labels3)), labels3, rotation=45, ha="right")
ax.set_yticks(range(len(labels3)), labels3)
ax.set_xlabel("predicted genre"); ax.set_ylabel("true genre")
ax.set_title("Episode-level genre confusion (seed 0, E5-MLP)")
for i in range(len(labels3)):
    for j in range(len(labels3)):
        v = cm3.loc[labels3, labels3].values[i, j]
        if v:
            ax.text(j, i, v, ha="center", va="center", fontsize=7,
                    color="w" if v > cm3.values.max() / 2 else "k")
fig.colorbar(im, ax=ax)
fig.tight_layout(); plt.show()""")

md(r"""## 6. Task 4 — emotion trends over time

For each genre we bin clips into 5-minute windows from the start of the episode and compute the share of each emotion, with a percentile bootstrap CI over episodes. We also estimate emotion transition matrices (row = from, column = to) and test whether genres differ in their emotion mix using a permutation test on the maximum pairwise Jensen–Shannon divergence (1,000 permutations over episodes). Because one-episode genres make that statistic very noisy, we report the test both on all genres and on the eight genres with at least five episodes.""")

code(r"""show_img("fig_trends_qwen.png", 1000)
show_img("fig_trends_human7.png", 1000)""")

code(r"""t4 = load_json("task4_results.json")
for name in ["permutation_qwen", "permutation_human",
             "permutation_qwen_min5", "permutation_human_min5"]:
    print(name, "p =", round(t4[name]["p_value"], 4),
          "| observed max JS =", round(t4[name]["observed_max_js"], 4),
          "| null 95th pct =", round(t4[name]["null_p95"], 4))""")

code(r"""div = pd.read_csv(os.path.join(RES, "task4_qwen_human_genre_divergence.csv"))
display(div)
show_img("fig_emotion_mix_qwen.png", 720)
show_img("fig_transitions_human.png", 1000)""")

md(r"""## 7. Advanced component — learning from noisy Qwen labels

Qwen labels are cheap but noisy: Qwen predicts `neutral` for 90% of clips, while human annotators use it for 60%. Treating Qwen as a noisy observation of the human label, we estimate the transition matrix

$$T_{jk} = P(\text{Qwen}=k \mid \text{human}=j)$$

on training and validation episodes and train a 7-class MLP on Qwen labels with **forward loss correction**: the model outputs $p_\theta(y\mid x)$, and the loss is computed against $p_\theta(y\mid x)^\top T$. At inference we compare the corrected posterior with the uncorrected one on the same human-labelled held-out episodes.""")

code(r"""show_img("fig_noise_matrix.png", 700)
A = pd.read_csv(os.path.join(RES, "advanced_runs.csv"))
tabA = (A.groupby("method").agg(
    macro_F1=("macro_f1", lambda x: f"{x.mean():.3f} ± {x.std(ddof=0):.3f}"),
    UAR=("uar", lambda x: f"{x.mean():.3f} ± {x.std(ddof=0):.3f}"),
    accuracy=("accuracy", lambda x: f"{x.mean():.3f} ± {x.std(ddof=0):.3f}")).reset_index())
display(tabA)
piv = pd.read_csv(os.path.join(RES, "advanced_per_class.csv"))
display(piv.pivot_table(index="class", columns="method", values="f1").reindex(C.QWEN7).round(3))""")

md(r"""The correction is **not a free win**. It raises UAR and improves F1 for `happiness` and `disgust`, but the corrected model predicts almost no `neutral` clips, so neutral F1 collapses to zero and macro-F1 falls. Because the neutral diagonal of the noise matrix is 0.96, training with the corrected target pushes the model away from `neutral` and turns the majority class into a void. This is a second negative result: forward correction recovers minority emotions only by sacrificing the dominant class, and a calibrated or softer correction is needed before Qwen labels can replace human supervision.""")

md(r"""## 8. Streamlit application

`phase2/streamlit_app/app.py` implements the required workflow: upload a CSV with `start_s` and `transcript`, see per-clip emotions with confidence, download the predictions, view a 5-minute trend chart and a per-clip timeline. The E5 encoder is loaded once per session (`st.cache_resource`), inference is batched, and a progress bar reports progress. A 150-clip episode runs in well under two minutes on CPU.

Model card and a demo episode are generated by `train_app_model.py`.""")

code(r"""card = None
p = os.path.join(P2, "streamlit_app", "model", "model_card.json")
if os.path.exists(p):
    with open(p, encoding="utf-8") as f:
        card = json.load(f)
    display(pd.DataFrame([card]).T.rename(columns={0: "value"}))
shot = os.path.join(P2, "streamlit_app", "screenshot.png")
if os.path.exists(shot):
    display(Image(filename=shot, width=1000))""")

md(r"""## 9. Headline results and negative result

The table below is generated from the result files and is the source of the numbers quoted in the report.""")

code(r"""def best_of(df, metric="macro_f1_supported"):
    i = df[metric].idxmax()
    return df.loc[i]

head = []
b2 = best_of(R2[R2.n_classes == 12])
head.append(("Emotion 12-class, best", b2.encoder.upper(), b2.model.upper(), b2.target,
             round(b2.macro_f1_supported, 3), round(b2.uar, 3)))
b2h = best_of(R2[(R2.n_classes == 12) & (R2.target == "human")])
head.append(("Emotion 12-class, best human-trained", b2h.encoder.upper(), b2h.model.upper(), b2h.target,
             round(b2h.macro_f1_supported, 3), round(b2h.uar, 3)))
b2q = best_of(R2[(R2.n_classes == 12) & (R2.target == "qwen")])
head.append(("Emotion 12-class, best Qwen-trained", b2q.encoder.upper(), b2q.model.upper(), b2q.target,
             round(b2q.macro_f1_supported, 3), round(b2q.uar, 3)))
b7 = best_of(R2[R2.n_classes == 7])
head.append(("Emotion 7-class, best", b7.encoder.upper(), b7.model.upper(), b7.target,
             round(b7.macro_f1_supported, 3), round(b7.uar, 3)))
b3 = best_of(R3, "ep_macro_f1_supported")
head.append(("Genre episode-level, best", b3.encoder.upper(), b3.model.upper(), "human",
             round(b3.ep_macro_f1_supported, 3), round(b3.ep_uar, 3)))
ba = best_of(A, "macro_f1")
head.append(("Noisy-label correction, best", "E5", "MLP", ba.method,
             round(ba.macro_f1, 3), round(ba.uar, 3)))
display(pd.DataFrame(head, columns=["setting", "encoder", "model", "train labels", "macro-F1", "UAR"]))""")

md(r"""**Negative result.** Qwen labels are not a drop-in replacement for human labels. Qwen collapses most clips into `neutral` (90% vs 60% for humans) and agrees poorly with human annotators. At 12 classes the limitation is structural: Qwen has no labels for `hopeful`, `excited`, `sarcastic`, `contempt` or `sympathetic`, and Qwen-trained models score below human-trained ones while those five classes have zero F1 by construction. At 7 classes the macro-F1 gap is small, but Qwen-trained models still have lower UAR and buy accuracy by predicting `neutral`; forward loss correction raises UAR but destroys neutral F1, so it does not close the gap either. The practical conclusion is that LLM labels are useful coarse auxiliary supervision, but a human-labelled set remains necessary for fine-grained affect.

**Other findings.** E5 gives the best 7-class emotion model and the most stable genre model, but Word2Vec is competitive and occasionally ahead at 12 classes or at episode-level genre; the encoder gap is smaller than the raw dimension difference suggests. Genre is much easier at episode level than at clip level, as expected from an episode-level label. The all-genre permutation test is not significant because one-episode genres dominate the maximum pairwise JS statistic; restricting to genres with at least five episodes gives p=0.015 for Qwen labels and p=0.080 for human labels, so genre composition carries real signal but human emotion mixes overlap more than the raw plots suggest.

**Limitations.** (i) The data come from a single current-affairs programme, so genre and speaker diversity are limited; (ii) genre labels are episode-level and repeated on clips, which inflates apparent clip-level separability; (iii) 12-class human labels are imbalanced and `fear`/`disgust` have few hundred clips, so their per-class scores are noisy; (iv) `Fitness` occurs in one clip and no episode, so it has zero support, and `Food` is outside the 13-class label space; (v) PyTorch is blocked by the machine's application-control policy, so the neural model is a NumPy MLP with the same architecture (the PyTorch equivalent is given in the appendix).

## Appendix — PyTorch equivalent of the NumPy MLP

The host machine's Windows Smart App Control policy blocks unsigned PyTorch
DLLs (`torch_python.dll`), so the experiments use the gradient-checked NumPy
implementation in `scripts/numpy_mlp.py`. The architecture is identical to the
following PyTorch module, which can be used unchanged on a machine where
PyTorch is available:

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class EmotionMLP(nn.Module):
    def __init__(self, n_in=768, n_hidden=256, n_out=12, dropout=0.25):
        super().__init__()
        self.fc1 = nn.Linear(n_in, n_hidden)
        self.fc2 = nn.Linear(n_hidden, n_out)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        h = F.relu(self.fc1(x))
        return self.fc2(self.dropout(h))

def train_torch(Xtr, ytr, Xva, yva, n_classes=12, epochs=60, patience=8,
                lr=1e-3, batch_size=256, class_weight=None, seed=0):
    torch.manual_seed(seed)
    model = EmotionMLP(Xtr.shape[1], 256, n_classes)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    w = None if class_weight is None else torch.tensor(class_weight, dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=w)
    Xtr = torch.tensor(Xtr); ytr = torch.tensor(ytr, dtype=torch.long)
    Xva = torch.tensor(Xva); yva = torch.tensor(yva, dtype=torch.long)
    best, best_state, bad = -1.0, None, 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr) - batch_size + 1, batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad()
            loss = loss_fn(model(Xtr[idx]), ytr[idx])
            loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            pred = model(Xva).argmax(1)
        f1 = macro_f1(yva.numpy(), pred.numpy(), range(n_classes))
        if f1 > best + 1e-5:
            best, best_state, bad = f1, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best
```

Forward loss correction replaces `loss_fn(model(x), y)` with
`-log((softmax(model(x)) @ T)[range(n), y])`, where
`T[j, k] = P(noisy = k | true = j)`; the NumPy version in
`scripts/numpy_mlp.py` does exactly this.

## 10. Reproduction

```
python phase2/scripts/prep_data.py        # build clips_all.csv + assigned_episodes.csv
python phase2/scripts/embed.py all        # E5 ONNX + Word2Vec
python phase2/scripts/features.py         # TF-IDF/SVD
python phase2/scripts/run_task1.py        # autoencoder, t-SNE, correction analysis
python phase2/scripts/run_task2.py        # emotion classification
python phase2/scripts/run_task3.py        # genre classification
python phase2/scripts/run_task4.py        # trends, transitions, permutation tests
python phase2/scripts/run_advanced.py     # noise matrix + forward correction
python phase2/scripts/train_app_model.py  # app artefacts
streamlit run phase2/streamlit_app/app.py
```

Environment: Python 3.12, NumPy, pandas, scikit-learn, SciPy, matplotlib, gensim, ONNX Runtime, tokenizers, Streamlit. No GPU is required. The full pipeline takes about five hours on an 8-core CPU; the notebook itself runs in under a minute from cached artefacts.
""")

nb["cells"] = cells
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nb.metadata["language_info"] = {"name": "python", "version": "3.12"}
nbf.write(nb, OUT)
print("wrote", OUT, "with", len(cells), "cells")
