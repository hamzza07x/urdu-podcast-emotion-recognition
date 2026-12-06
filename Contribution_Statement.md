# Contribution Statement — DLP Phase 2

**Project:** Text-Based Emotion Recognition for Urdu Podcast Clips
**Student:** Muhammad Hamza
**Roll number:** P230577
**Section / Programme:** BS Data Science

## Declaration

I declare that this Phase-2 submission is my own work. I built the data
harmonisation, embedding pipeline, classification experiments, temporal
analysis, noisy-label correction component, Streamlit application and report.
All external resources (the released corpus, the multilingual-e5-base
checkpoint, open-source libraries) are acknowledged in the report and README.
No results were copied from other groups, and all reported numbers are
reproducible from the submitted code and cached artefacts.

## Work breakdown

| Component | Contribution | Share |
|---|---|---|
| Data harmonisation (60 emotion strings → 12 classes; 90 genre strings → 13 genres; deduplication; episode-level genre voting) | Design, implementation, validation | 15% |
| Episode-level, genre-stratified splits for 3 seeds | Design, implementation, leakage checks | 5% |
| Encoder A: multilingual-e5-base ONNX int8 extraction (50,319 clips) | Implementation, checkpoint/resume, throughput tuning | 15% |
| Encoder B: Word2Vec training and document vectors | Implementation, evaluation | 5% |
| Emotion classification (12/7 classes; Qwen vs human; LR + NumPy MLP; 3 seeds) | Design, implementation, tuning, evaluation | 20% |
| Genre classification (clip vs episode aggregation) | Implementation, evaluation | 10% |
| Temporal analysis (5-minute trends, bootstrap CIs, transition matrices, permutation tests) | Design, implementation | 10% |
| Advanced component (noise-transition matrix + forward loss correction) | Design, implementation, evaluation | 10% |
| Streamlit app (cached E5, CSV upload, downloadable predictions, trends, timeline, <2 min CPU) | Design, implementation, testing | 5% |
| Report, notebook, figures, reproducibility documentation | Writing, execution, packaging | 5% |

## Tools and resources

* Released *Kamran Khan On My Radar* corpus and course label lists.
* `multilingual-e5-base` (Xenova ONNX int8 export) via Hugging Face.
* NumPy, pandas, scikit-learn, SciPy, matplotlib, gensim, tokenizers, ONNX Runtime, Streamlit.
* PyTorch was unavailable on the host machine because Windows Smart App Control blocked unsigned DLLs; the neural classifier is therefore implemented in NumPy with the same architecture, and the PyTorch equivalent is documented in the notebook.

**Signature:** ______________________  **Date:** ______________________
