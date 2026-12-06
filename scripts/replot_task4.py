"""Re-render the Task-4 trend figures from the saved trend tables."""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dlp_core as C
import run_task4 as T

for name, emos, title in [
    ("task4_trends_qwen.csv", T.EMO7, "Emotion trends by genre - Qwen labels"),
    ("task4_trends_human7.csv", T.EMO7, "Emotion trends by genre - HUMAN7 labels"),
    ("task4_trends_human12.csv", T.EMO12, "Emotion trends by genre - HUMAN 12 labels"),
]:
    path = os.path.join(C.RES, name)
    if not os.path.exists(path):
        print("missing", path)
        continue
    trend = pd.read_csv(path)
    out = os.path.join(C.FIG, "fig_trends_" + name.replace("task4_trends_", "").replace(".csv", "") + ".png")
    T.plot_trends(trend, emos, title, out)
    print("wrote", out)
