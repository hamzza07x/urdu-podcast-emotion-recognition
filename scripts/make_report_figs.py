"""Build the compact trend figure used in the report."""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dlp_core as C
import run_task4 as T

trend = pd.read_csv(os.path.join(C.RES, "task4_trends_human7.csv"))
genres = ["Politics", "Business", "Showbiz", "Religious", "Crime", "Sports"]
T.plot_trends(trend, T.EMO7,
              "Human 7-class emotion shares by genre (5-minute bins, 95% bootstrap CI)",
              os.path.join(C.FIG, "fig_trends_report.png"),
              genres=genres, ncol=3, figsize=(10.5, 5.6))
print("wrote", os.path.join(C.FIG, "fig_trends_report.png"))

