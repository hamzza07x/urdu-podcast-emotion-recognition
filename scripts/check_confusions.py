import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

sys.path.insert(0, r"D:\p230577\DLP project\phase2\scripts")
import dlp_core as C

R = np.load(r"D:\p230577\DLP project\phase2\results\task2_test_rows.npz")
P = np.load(r"D:\p230577\DLP project\phase2\results\task2_test_probs.npz")
for key in ["e5_mlp_human_12_s0", "e5_lr_human_12_s0", "e5_mlp_human_7_s0"]:
    rows = R[key]
    proba = P[key]
    D = C.load_clips()
    y = D.human_idx.values[rows].astype(int)
    pred = proba.argmax(1)
    names = C.EMOTIONS if "12" in key else C.QWEN7
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=list(range(len(names))), zero_division=0)
    print("\n", key)
    print(pd.DataFrame({"class": names, "precision": p.round(3), "recall": r.round(3),
                        "f1": f.round(3), "support": s}).to_string(index=False))
    cm = confusion_matrix(y, pred, labels=list(range(len(names))))
    pairs = []
    for i in range(len(names)):
        for j in range(len(names)):
            if i != j and cm[i, j] >= 5:
                pairs.append((cm[i, j], names[i], names[j]))
    print("top confusions:", sorted(pairs, reverse=True)[:8])
