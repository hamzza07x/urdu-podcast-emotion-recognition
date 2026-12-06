import os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, r"D:\p230577\DLP project\phase2\scripts")
import dlp_core as C
import run_task4 as T

D = C.load_clips()
D["q7name"] = D.qwen_label
D["h7name"] = D.human7
for col, emos, tag in [("q7name", C.QWEN7, "qwen"), ("h7name", C.QWEN7, "human")]:
    d = D[D[col].notna() & D.genre.notna()].copy()
    eps_per_genre = d.groupby("genre").episode.nunique()
    keep = eps_per_genre[eps_per_genre >= 5].index
    d5 = d[d.genre.isin(keep)]
    print(tag, "genres kept:", list(keep), "episodes:", d5.episode.nunique(), flush=True)
    res = T.permutation_test(d5, col, emos, n_perm=1000, seed=0)
    print(tag, "p", res["p_value"], "maxJS", round(res["observed_max_js"], 4),
          "null95", round(res["null_p95"], 4), flush=True)
