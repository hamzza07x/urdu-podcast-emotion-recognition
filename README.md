# DLP Phase 2 — Text-Based Emotion Recognition for Urdu Podcast Clips

Complete Phase-2 pipeline for the *Kamran Khan On My Radar* Urdu podcast corpus:
label harmonisation, two text encoders, emotion and genre classification under
Qwen vs human supervision, temporal trend analysis, a noisy-label correction
component, and a Streamlit application.

## Dataset

* **306 episodes / 50,319 deduplicated clips** of ~24 seconds, released with the course.
* Each clip has a human emotion label, a Qwen emotion label, a corrected transcript and an original ASR transcript.
* Episode-level genre labels are repeated on clips.

### Label space

* **12 emotions:** neutral, anger, sad, happy, hopeful, sarcastic, contempt, excited, surprise, sympathetic, disgust, fear (60 distinct raw human strings; 13 ambiguous strings covering 71 clips; 606 clips in total lack a usable human label).
* **13 genres:** Politics, Business, Showbiz, Social Cultural Issues, Religious, Crime, Health, Sports, Information Technology, Music, Education, Traveling, Fitness (90 raw strings normalised). `Food` is outside this label space; `Fitness` occurs in one clip and no episode, so it has zero support.
* **7-class projection** for comparison with Qwen: sad/sympathetic→sadness, happy/hopeful/excited→happiness, sarcastic/contempt/disgust→disgust.

Human label distribution: neutral 30,061; anger 3,472; happy 2,618; hopeful 2,498; sad 2,346; sarcastic 2,071; contempt 2,039; excited 1,281; surprise 1,065; sympathetic 921; disgust 741; fear 600.

## Repository layout

```
phase2/
  data/clips_all.csv              # tidy modelling table (50,319 clips)
  data/assigned_episodes.csv      # 4 student-annotated episodes (original ASR + corrections)
  data/splits_seed{0,1,2}.csv     # episode-level, genre-stratified splits
  cache/e5base/                   # multilingual-e5-base ONNX int8 + tokenizer
  embeddings/                     # e5.npy, w2v.npy, tfidf_svd.npy, AE bottlenecks
  results/                        # all metrics, tables, JSON summaries
  figures/                        # all report/notebook figures
  models/                         # NumPy MLP checkpoints (optional)
  streamlit_app/app.py            # deployed application
  streamlit_app/model/            # emotion_lr.joblib + model_card.json
  streamlit_app/demo_episode.csv  # held-out demo input
  scripts/                        # reproducible pipeline (see below)
  Phase2_Experiment.ipynb         # executed notebook
  Phase2_Report.pdf               # 3-page IEEE two-column report
  Contribution_Statement.md
```

## Pipeline

```bash
python phase2/scripts/prep_data.py        # released CSVs -> clips_all.csv
python phase2/scripts/embed.py all        # E5 ONNX + Word2Vec (resumable)
python phase2/scripts/features.py         # TF-IDF char n-grams -> SVD
python phase2/scripts/run_task1.py        # autoencoder, t-SNE, correction analysis
python phase2/scripts/run_task2.py        # emotion: 12/7 classes, Qwen/human, LR/MLP
python phase2/scripts/run_task3.py        # genre: clip and episode level
python phase2/scripts/run_task4.py        # trends, transitions, permutation tests
python phase2/scripts/run_advanced.py     # noise matrix + forward loss correction
python phase2/scripts/train_app_model.py  # app model + model card
python phase2/scripts/build_notebook.py   # assemble the notebook
python phase2/scripts/build_report.py     # HTML -> PDF report
```

Everything is CPU-only. E5 embeddings are extracted with ONNX Runtime at
~5–10 clips/s (int8, 8 threads); the full pipeline takes about five hours on
an 8-core laptop. The notebook runs from cached artefacts in under a minute.

## Evaluation protocol

* **Episode-level splits** for seeds 0, 1, 2 (65/15/20%, genre-stratified). No episode appears in two splits.
* **All models are evaluated on human-labelled held-out episodes**, including models trained on Qwen labels.
* Metrics: macro-F1 over all classes, macro-F1 over classes present in the test set, UAR (balanced accuracy), accuracy; mean ± std over seeds.
* Hyper-parameters are selected on validation episodes only.

## Models

| Encoder | Details |
|---|---|
| E5 | `multilingual-e5-base` (XLM-R base), ONNX int8, mean-pooled, L2-normalised, 768-D |
| Word2Vec | skip-gram, 300-D, trained on the 50k transcripts, mean-pooled, L2-normalised |
| TF-IDF (third representation) | char 2–5-grams, ≈115k features → SVD 256-D |

Classifiers: multinomial logistic regression (balanced) and a NumPy MLP
(768→256→12/13, ReLU, dropout 0.25, Adam, early stopping). PyTorch is blocked
on the host by Windows Smart App Control; the NumPy implementation is
gradient-checked and architecture-identical. The PyTorch equivalent is shown
in the notebook appendix.

## Advanced component

Qwen labels are treated as a noisy observation of the human label. The
transition matrix `T[j,k] = P(Qwen=k | human=j)` is estimated on training and
validation episodes and a Qwen-trained MLP is trained with the forward loss
`p_θ(y|x)ᵀT`. Corrected and uncorrected models are compared on the same
human-labelled held-out episodes. The correction raises UAR but over-corrects:
the corrected model predicts almost no *neutral* clips, so macro-F1 falls.
We report this as a negative result and as evidence that noise correction
needs calibration before it can replace human supervision.

## Streamlit app

```bash
streamlit run phase2/streamlit_app/app.py
```

Upload a CSV with `start_s` and `transcript` (optional `end_s`, `speaker`,
`episode`). The app:

1. loads E5 once per session (`st.cache_resource`) and runs batched inference with a progress bar;
2. shows per-clip emotion + confidence and a downloadable predictions CSV;
3. plots emotion shares in 5-minute bins and a per-clip timeline;
4. reports a model card (test macro-F1/UAR) in the sidebar.

A 150-clip episode runs in well under two minutes on CPU. `demo_episode.csv`
is a held-out episode for a quick test.

## Key findings

* E5 gives the best 7-class emotion model and the most stable genre model, but Word2Vec is competitive and occasionally ahead; the encoder gap is smaller than expected.
* Qwen labels are coarse and neutral-heavy; at 12 classes human labels are clearly better, while at 7 classes the macro-F1 gap is small but UAR is lower. Qwen collapses ~90% of clips into *neutral* and agrees poorly with annotators.
* Genre is much easier at episode level than at clip level.
* Emotion mixes differ across genres; the min-5-episode permutation test is significant for Qwen labels (p≈0.015) but only marginal for human labels (p≈0.080).
* Forward loss correction raises UAR but destroys neutral F1, so it does not close the Qwen gap.

See `Phase2_Report.pdf` and the executed notebook for all numbers and figures.

## Environment

Python 3.12; see `requirements.txt`. No GPU required. Tested on Windows 11
with 12 logical cores and 16 GB RAM.
