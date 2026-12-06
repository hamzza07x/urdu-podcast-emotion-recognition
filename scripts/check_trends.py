import pandas as pd

D = pd.read_csv(r"D:\p230577\DLP project\phase2\data\clips_all.csv")
print("rows", len(D), "episodes", D.episode.nunique())
print("human labelled", D.human_label.notna().sum(), "qwen labelled", D.qwen_label.notna().sum())

T = pd.read_csv(r"D:\p230577\DLP project\phase2\results\task4_trends_human7.csv")
for g in ["Crime", "Sports", "Showbiz"]:
    s = T[T.genre == g]
    parts = []
    for e in ["anger", "happiness", "neutral"]:
        q = s[s.emotion == e].sort_values("bin")
        if not len(q):
            continue
        parts.append(f"{e} first {q.iloc[0]['mean']:.2f} max {q['mean'].max():.2f}")
    print(g, "; ".join(parts))
