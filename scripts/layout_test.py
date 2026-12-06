import json, os, shutil, subprocess, sys
import numpy as np
import pandas as pd

T = r"C:\Users\hamzz\AppData\Local\Temp\opencode\report_test"
R = os.path.join(T, "results"); F = os.path.join(T, "figures")
os.makedirs(R, exist_ok=True); os.makedirs(F, exist_ok=True)
rng = np.random.default_rng(0)

rows = []
for target in ["human", "qwen"]:
    for enc in ["e5", "w2v"]:
        for model in ["lr", "mlp"]:
            for seed in range(3):
                base = 0.55 if target == "human" else 0.30
                base += 0.08 if enc == "e5" else 0
                base += 0.03 if model == "mlp" else 0
                v = base + rng.normal(0, 0.02)
                rows.append(dict(encoder=enc, model=model, target=target, n_classes=12,
                                 seed=seed, macro_f1=v - 0.05, macro_f1_supported=v,
                                 uar=v - 0.02, accuracy=v + 0.1, fit_s=20))
                rows.append(dict(encoder=enc, model=model, target=target, n_classes=7,
                                 seed=seed, macro_f1=v + 0.05, macro_f1_supported=v + 0.05,
                                 uar=v + 0.02, accuracy=v + 0.1, fit_s=20))
pd.DataFrame(rows).to_csv(os.path.join(R, "task2_runs.csv"), index=False)

rows = []
for enc in ["e5", "w2v"]:
    for model in ["lr", "mlp"]:
        for seed in range(3):
            v = (0.55 if enc == "e5" else 0.42) + (0.05 if model == "mlp" else 0)
            rows.append(dict(encoder=enc, model=model, seed=seed,
                             clip_macro_f1_supported=v - 0.2, ep_macro_f1_supported=v,
                             ep_uar=v, ep_accuracy=v + 0.1, n_test_episodes=61))
pd.DataFrame(rows).to_csv(os.path.join(R, "task3_runs.csv"), index=False)

rows = []
for method in ["qwen_baseline", "forward_correction"]:
    for seed in range(3):
        v = (0.30 if method == "qwen_baseline" else 0.35) + rng.normal(0, 0.01)
        rows.append(dict(method=method, macro_f1=v, uar=v, accuracy=v + 0.1))
pd.DataFrame(rows).to_csv(os.path.join(R, "advanced_runs.csv"), index=False)

json.dump({"cohen_kappa_12": 0.21, "cohen_kappa_7": 0.28,
           "qwen_neutral_share": 0.90, "human_neutral_share": 0.60},
          open(os.path.join(R, "task2_agreement.json"), "w"))
json.dump({"permutation_qwen": {"p_value": 0.37, "observed_max_js": 0.046, "null_p95": 0.06},
           "permutation_human": {"p_value": 0.62, "observed_max_js": 0.18, "null_p95": 0.2},
           "permutation_qwen_min5": {"p_value": 0.015, "observed_max_js": 0.021, "null_p95": 0.0165},
           "permutation_human_min5": {"p_value": 0.08, "observed_max_js": 0.072, "null_p95": 0.0787}},
          open(os.path.join(R, "task4_results.json"), "w"))
json.dump({"ae_final_mse": 0.0123,
           "correction": {"exact_same_share": 0.865, "mean_cosine_e5": 0.993}},
          open(os.path.join(R, "task1_results.json"), "w"))

for name in ["fig_trends_report.png", "fig_emotion_mix_qwen.png"]:
    src = os.path.join(r"D:\p230577\DLP project\phase2\figures", name)
    if os.path.exists(src):
        shutil.copy(src, F)
shutil.copy(os.path.join(F, "fig_emotion_mix_qwen.png"), os.path.join(F, "fig_noise_matrix.png"))

src = open(r"D:\p230577\DLP project\phase2\scripts\build_report.py", encoding="utf-8").read()
src = src.replace('BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))',
                  f'BASE = r"{T}"')
src = src.replace('P2 = os.path.join(BASE, "phase2")', 'P2 = BASE')
src = src.replace('RES = os.path.join(P2, "results")', f'RES = r"{R}"')
src = src.replace('FIG = os.path.join(P2, "figures")', f'FIG = r"{F}"')
src = src.replace('OUT_HTML = os.path.join(P2, "report", "Phase2_Report.html")',
                  f'OUT_HTML = r"{T}\\report.html"')
src = src.replace('OUT_PDF = os.path.join(P2, "report", "Phase2_Report.pdf")',
                  f'OUT_PDF = r"{T}\\report.pdf"')
path = os.path.join(T, "build_test.py")
open(path, "w", encoding="utf-8").write(src)
r = subprocess.run([sys.executable, path], capture_output=True, text=True)
print(r.stdout[-500:]); print(r.stderr[-500:])
pdf = os.path.join(T, "report.pdf")
if os.path.exists(pdf):
    b = open(pdf, "rb").read()
    import re
    print("PDF pages:", len(re.findall(rb"/Type\s*/Page[^s]", b)), "bytes", len(b))
