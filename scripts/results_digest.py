"""Print the key numbers used in the report and notebook."""
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dlp_core as C


def ms(g, col):
    return f"{g[col].mean():.4f} ± {g[col].std(ddof=0):.4f}"


R2 = pd.read_csv(os.path.join(C.RES, "task2_runs.csv"))
print("== Task 2 (emotion) ==")
for n in [12, 7]:
    print(f"-- {n} classes --")
    for target in ["human", "qwen"]:
        for enc in ["e5", "w2v"]:
            for model in ["lr", "mlp"]:
                g = R2[(R2.n_classes == n) & (R2.target == target) &
                       (R2.encoder == enc) & (R2.model == model)]
                if len(g):
                    print(f"{target:5s} {enc:3s} {model:3s} seeds={len(g)} "
                          f"F1 {ms(g,'macro_f1')} UAR {ms(g,'uar')} acc {ms(g,'accuracy')} "
                          f"fit {g.fit_s.mean():.0f}s")
print("\nbest overall 12:", R2[R2.n_classes == 12].sort_values("macro_f1").iloc[-1][
    ["encoder", "model", "target", "seed", "macro_f1", "uar"]].to_dict())
print("best human 12:", R2[(R2.n_classes == 12) & (R2.target == "human")].sort_values(
    "macro_f1").iloc[-1][["encoder", "model", "seed", "macro_f1", "uar"]].to_dict())
print("best qwen 12:", R2[(R2.n_classes == 12) & (R2.target == "qwen")].sort_values(
    "macro_f1").iloc[-1][["encoder", "model", "seed", "macro_f1", "uar"]].to_dict())
print("best human 7:", R2[(R2.n_classes == 7) & (R2.target == "human")].sort_values(
    "macro_f1").iloc[-1][["encoder", "model", "seed", "macro_f1", "uar"]].to_dict())
print("best qwen 7:", R2[(R2.n_classes == 7) & (R2.target == "qwen")].sort_values(
    "macro_f1").iloc[-1][["encoder", "model", "seed", "macro_f1", "uar"]].to_dict())

p = os.path.join(C.RES, "task3_runs.csv")
if os.path.exists(p):
    R3 = pd.read_csv(p)
    print("\n== Task 3 (genre) ==")
    for enc in ["e5", "w2v"]:
        for model in ["lr", "mlp"]:
            g = R3[(R3.encoder == enc) & (R3.model == model)]
            if len(g):
                print(f"{enc:3s} {model:3s} clipF1 {ms(g,'clip_macro_f1_supported')} "
                      f"epF1 {ms(g,'ep_macro_f1_supported')} epUAR {ms(g,'ep_uar')} "
                      f"epAcc {ms(g,'ep_accuracy')}")
    b = R3.sort_values("ep_macro_f1_supported").iloc[-1]
    print("best:", b[["encoder", "model", "seed", "ep_macro_f1_supported", "ep_uar"]].to_dict())

p = os.path.join(C.RES, "advanced_runs.csv")
if os.path.exists(p):
    A = pd.read_csv(p)
    print("\n== Advanced ==")
    for method in ["qwen_baseline", "forward_correction"]:
        g = A[A.method == method]
        print(f"{method:20s} F1 {ms(g,'macro_f1')} UAR {ms(g,'uar')} acc {ms(g,'accuracy')}")

p = os.path.join(C.RES, "task2_agreement.json")
if os.path.exists(p):
    print("\n== Agreement ==")
    print(json.dumps(json.load(open(p, encoding="utf-8")), indent=2))

p = os.path.join(C.RES, "task1_results.json")
if os.path.exists(p):
    t1 = json.load(open(p, encoding="utf-8"))
    print("\n== Task 1 ==")
    print("AE MSE", t1.get("ae_final_mse"))
    print(json.dumps(t1.get("correction", {}), indent=2))
