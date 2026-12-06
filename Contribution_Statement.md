# Contribution Statement — DLP Phase 2

**Project:** Text-Based Emotion Recognition for Urdu Podcast Clips

**Team Members:**
1. Muhammad Hamza — 23P-0577
2. Muhammad Talha — 23F-0562

**Section / Programme:** BS Data Science

## Declaration

We hereby declare that this Phase-2 submission is our team's original work. We collaboratively worked on the design, development, implementation, testing, and documentation of the project.

Our work includes data harmonisation, embedding extraction, classification experiments, temporal analysis, noisy-label correction, the Streamlit application, and the final project report.

All external resources, including the released corpus, multilingual-e5-base checkpoint, and open-source libraries, have been properly acknowledged in the report and README.

We confirm that no results were copied from other groups and that all reported results are reproducible using the submitted source code and cached artefacts.

## Work Breakdown

| Component | Contribution | Share |
|---|---|---:|
| Data harmonisation (60 emotion strings → 12 classes; 90 genre strings → 13 genres; deduplication; episode-level genre voting) | Design, implementation, and validation | 15% |
| Episode-level, genre-stratified splits for 3 seeds | Design, implementation, and leakage checks | 5% |
| Encoder A: multilingual-e5-base ONNX int8 extraction (50,319 clips) | Implementation, checkpoint/resume, and throughput tuning | 15% |
| Encoder B: Word2Vec training and document vectors | Implementation and evaluation | 5% |
| Emotion classification (12/7 classes; Qwen vs human; LR + NumPy MLP; 3 seeds) | Design, implementation, tuning, and evaluation | 20% |
| Genre classification (clip vs episode aggregation) | Implementation and evaluation | 10% |
| Temporal analysis (5-minute trends, bootstrap CIs, transition matrices, permutation tests) | Design, implementation, and evaluation | 10% |
| Advanced component (noise-transition matrix + forward loss correction) | Design, implementation, and evaluation | 10% |
| Streamlit application (cached E5, CSV upload, downloadable predictions, trends, timeline, under 2-minute CPU execution) | Design, implementation, and testing | 5% |
| Report, notebook, figures, and reproducibility documentation | Writing, execution, and packaging | 5% |
| **Total** | **Combined team contribution** | **100%** |

## Tools and Resources

- Released *Kamran Khan On My Radar* corpus and course label lists.
- `multilingual-e5-base` (Xenova ONNX int8 export) via Hugging Face.
- NumPy, pandas, scikit-learn, SciPy, matplotlib, gensim, tokenizers, ONNX Runtime, and Streamlit.
- PyTorch was unavailable on the host machine because Windows Smart App Control blocked unsigned DLLs. Therefore, the neural classifier was implemented in NumPy using the same architecture, and the PyTorch equivalent is documented in the notebook.
