"""Summarise all experiment artefacts into phase2/RESULTS.md."""
import json
import os

import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P2 = os.path.join(BASE, "phase2")
RES = os.path.join(P2, "results")
OUT = os.path.join(P2, "RESULTS.md")


def fmt(g, col):
    return f"{g[col].mean():.3f} ± {g[col].std(ddof=0):.3f}"


def main():
    lines = ["# Phase 2 — Results Summary\n",
             "Generated automatically from `phase2/results/`. All emotion models are "
             "evaluated on human-labelled held-out episodes; mean ± std over seeds 0, 1, 2.\n"]

    p = os.path.join(RES, "task2_runs.csv")
    if os.path.exists(p):
        R = pd.read_csv(p)
        lines.append("## Emotion classification (12 classes)\n")
        lines.append("| Train labels | Encoder | Model | Macro-F1 | UAR | Accuracy |")
        lines.append("|---|---|---|---|---|---|")
        for target in ["human", "qwen"]:
            for enc in ["e5", "w2v"]:
                for model in ["lr", "mlp"]:
                    g = R[(R.target == target) & (R.encoder == enc) &
                          (R.model == model) & (R.n_classes == 12)]
                    if len(g):
                        lines.append(f"| {target} | {enc.upper()} | {model.upper()} | "
                                     f"{fmt(g,'macro_f1')} | {fmt(g,'uar')} | {fmt(g,'accuracy')} |")
        lines.append("\n### 7-class projection\n")
        lines.append("| Train labels | Encoder | Model | Macro-F1 | UAR |")
        lines.append("|---|---|---|---|---|")
        for target in ["human", "qwen"]:
            for enc in ["e5", "w2v"]:
                for model in ["lr", "mlp"]:
                    g = R[(R.target == target) & (R.encoder == enc) &
                          (R.model == model) & (R.n_classes == 7)]
                    if len(g):
                        lines.append(f"| {target} | {enc.upper()} | {model.upper()} | "
                                     f"{fmt(g,'macro_f1')} | {fmt(g,'uar')} |")
        lines.append("")

    p = os.path.join(RES, "task2_agreement.json")
    if os.path.exists(p):
        ag = json.load(open(p, encoding="utf-8"))
        lines.append("## Qwen vs human agreement\n")
        for k, v in ag.items():
            lines.append(f"- **{k}**: {v:.4f}" if isinstance(v, float) else f"- **{k}**: {v}")
        lines.append("")

    p = os.path.join(RES, "task3_summary.csv")
    if os.path.exists(p):
        R3 = pd.read_csv(os.path.join(RES, "task3_runs.csv"))
        lines.append("## Genre classification (13 classes)\n")
        lines.append("| Encoder | Model | Clip macro-F1 | Episode macro-F1 | Episode UAR | Episode acc |")
        lines.append("|---|---|---|---|---|---|")
        for enc in ["e5", "w2v"]:
            for model in ["lr", "mlp"]:
                g = R3[(R3.encoder == enc) & (R3.model == model)]
                if len(g):
                    lines.append(f"| {enc.upper()} | {model.upper()} | "
                                 f"{fmt(g,'clip_macro_f1_supported')} | "
                                 f"{fmt(g,'ep_macro_f1_supported')} | "
                                 f"{fmt(g,'ep_uar')} | {fmt(g,'ep_accuracy')} |")
        lines.append("")

    p = os.path.join(RES, "task4_results.json")
    if os.path.exists(p):
        t4 = json.load(open(p, encoding="utf-8"))
        lines.append("## Emotion trends and permutation tests\n")
        lines.append("| Test | p-value | observed max JS | null 95th pct |")
        lines.append("|---|---|---|---|")
        for name in ["permutation_qwen", "permutation_human",
                     "permutation_qwen_min5", "permutation_human_min5"]:
            if name in t4:
                r = t4[name]
                lines.append(f"| {name} | {r['p_value']:.4f} | "
                             f"{r['observed_max_js']:.4f} | {r['null_p95']:.4f} |")
        lines.append("")

    p = os.path.join(RES, "advanced_summary.csv")
    if os.path.exists(p):
        A = pd.read_csv(p)
        lines.append("## Advanced: noisy-label forward correction\n")
        lines.append("| Method | Macro-F1 | UAR |")
        lines.append("|---|---|---|")
        for _, r in A.iterrows():
            lines.append(f"| {r['method']} | {r['f1_mean']:.3f} ± {r['f1_std']:.3f} | "
                         f"{r['uar_mean']:.3f} ± {r['uar_std']:.3f} |")
        lines.append("")

    p = os.path.join(P2, "streamlit_app", "model", "model_card.json")
    if os.path.exists(p):
        card = json.load(open(p, encoding="utf-8"))
        lines.append("## Deployed app model\n")
        for k in ["encoder", "model_type", "macro_f1", "uar", "accuracy",
                  "n_train_clips", "n_test_clips", "n_test_episodes"]:
            if k in card:
                v = card[k]
                lines.append(f"- **{k}**: {v:.4f}" if isinstance(v, float) else f"- **{k}**: {v}")
        lines.append("")

    lines.append("## Artefacts\n")
    lines.append("- Report: `phase2/Phase2_Report.pdf`")
    lines.append("- Executed notebook: `phase2/Phase2_Experiment.ipynb`")
    lines.append("- Figures: `phase2/figures/`")
    lines.append("- App: `phase2/streamlit_app/app.py`")
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
