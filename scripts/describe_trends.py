import pandas as pd

T = pd.read_csv(r"D:\p230577\DLP project\phase2\results\task4_trends_human7.csv")
for genre in ["Politics", "Business", "Showbiz", "Religious", "Crime", "Sports"]:
    s = T[T.genre == genre]
    if not len(s):
        continue
    print("---", genre)
    for e in ["neutral", "anger", "sadness", "happiness", "surprise", "fear", "disgust"]:
        q = s[s.emotion == e].sort_values("bin")
        if not len(q):
            continue
        first, last = q.iloc[0], q.iloc[-1]
        peak = q.loc[q["mean"].idxmax()]
        print(f"{e:10s} first {first['mean']:.2f} last {last['mean']:.2f} "
              f"max {q['mean'].max():.2f} at {peak['bin']*5:.0f}m")
