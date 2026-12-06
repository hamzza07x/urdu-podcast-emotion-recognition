# Phase 2 — Results Summary

Generated automatically from `phase2/results/`. All emotion models are evaluated on human-labelled held-out episodes; mean ± std over seeds 0, 1, 2.

## Emotion classification (12 classes)

| Train labels | Encoder | Model | Macro-F1 | UAR | Accuracy |
|---|---|---|---|---|---|
| human | E5 | LR | 0.131 ± 0.003 | 0.203 ± 0.006 | 0.172 ± 0.003 |
| human | E5 | MLP | 0.144 ± 0.003 | 0.205 ± 0.015 | 0.237 ± 0.045 |
| human | W2V | LR | 0.125 ± 0.003 | 0.204 ± 0.009 | 0.153 ± 0.004 |
| human | W2V | MLP | 0.140 ± 0.001 | 0.207 ± 0.001 | 0.213 ± 0.005 |
| qwen | E5 | LR | 0.118 ± 0.003 | 0.151 ± 0.002 | 0.441 ± 0.009 |
| qwen | E5 | MLP | 0.128 ± 0.007 | 0.157 ± 0.006 | 0.467 ± 0.009 |
| qwen | W2V | LR | 0.104 ± 0.006 | 0.151 ± 0.006 | 0.335 ± 0.015 |
| qwen | W2V | MLP | 0.117 ± 0.007 | 0.156 ± 0.009 | 0.423 ± 0.007 |

### 7-class projection

| Train labels | Encoder | Model | Macro-F1 | UAR |
|---|---|---|---|---|
| human | E5 | LR | 0.212 ± 0.002 | 0.300 ± 0.007 |
| human | E5 | MLP | 0.237 ± 0.007 | 0.279 ± 0.012 |
| human | W2V | LR | 0.196 ± 0.009 | 0.285 ± 0.016 |
| human | W2V | MLP | 0.213 ± 0.003 | 0.284 ± 0.021 |
| qwen | E5 | LR | 0.210 ± 0.000 | 0.247 ± 0.005 |
| qwen | E5 | MLP | 0.228 ± 0.007 | 0.256 ± 0.009 |
| qwen | W2V | LR | 0.196 ± 0.008 | 0.250 ± 0.010 |
| qwen | W2V | MLP | 0.211 ± 0.007 | 0.251 ± 0.008 |

## Qwen vs human agreement

- **cohen_kappa_12**: 0.1678
- **cohen_kappa_7**: 0.1747
- **n_both**: 49450
- **qwen_neutral_share**: 0.9012
- **human_neutral_share**: 0.6049

## Genre classification (13 classes)

| Encoder | Model | Clip macro-F1 | Episode macro-F1 | Episode UAR | Episode acc |
|---|---|---|---|---|---|
| E5 | LR | 0.307 ± 0.020 | 0.468 ± 0.030 | 0.487 ± 0.052 | 0.672 ± 0.027 |
| E5 | MLP | 0.331 ± 0.015 | 0.483 ± 0.032 | 0.485 ± 0.041 | 0.705 ± 0.013 |
| W2V | LR | 0.320 ± 0.027 | 0.484 ± 0.031 | 0.524 ± 0.011 | 0.678 ± 0.020 |
| W2V | MLP | 0.339 ± 0.024 | 0.513 ± 0.095 | 0.543 ± 0.094 | 0.689 ± 0.035 |

## Emotion trends and permutation tests

| Test | p-value | observed max JS | null 95th pct |
|---|---|---|---|
| permutation_qwen | 0.3676 | 0.0460 | 0.0771 |
| permutation_human | 0.6164 | 0.1814 | 0.4245 |
| permutation_qwen_min5 | 0.0150 | 0.0210 | 0.0165 |
| permutation_human_min5 | 0.0799 | 0.0721 | 0.0787 |

## Advanced: noisy-label forward correction

| Method | Macro-F1 | UAR |
|---|---|---|
| forward_correction | 0.139 ± 0.011 | 0.287 ± 0.022 |
| qwen_baseline | 0.228 ± 0.007 | 0.256 ± 0.009 |

## Deployed app model

- **encoder**: multilingual-e5-base (XLM-R base, ONNX int8, mean pooled, L2)
- **model_type**: lr
- **macro_f1**: 0.1347
- **uar**: 0.2217
- **accuracy**: 0.1653
- **n_train_clips**: 39842
- **n_test_clips**: 9871
- **n_test_episodes**: 61

## Artefacts

- Report: `phase2/Phase2_Report.pdf`
- Executed notebook: `phase2/Phase2_Experiment.ipynb`
- Figures: `phase2/figures/`
- App: `phase2/streamlit_app/app.py`
