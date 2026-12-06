"""Add the restricted (>=5 episodes per genre) permutation tests to task4 results."""
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dlp_core as C
import run_task4 as T

D = C.load_clips()
D["q7name"] = D.qwen_label
D["h7name"] = D.human7
path = os.path.join(C.RES, "task4_results.json")
with open(path, encoding="utf-8") as f:
    res = json.load(f)

for tag, col in [("qwen", "q7name"), ("human", "h7name")]:
    d = D[D[col].notna() & D.genre.notna()]
    counts = d.groupby("genre").episode.nunique()
    keep = counts[counts >= 5].index
    r = T.permutation_test(d[d.genre.isin(keep)], col, C.QWEN7, n_perm=1000, seed=0)
    res[f"permutation_{tag}_min5"] = r
    print(tag, "p", r["p_value"], "maxJS", round(r["observed_max_js"], 4),
          "null95", round(r["null_p95"], 4), "genres", len(keep), flush=True)

C.save_json(res, path)
print("saved", path)
