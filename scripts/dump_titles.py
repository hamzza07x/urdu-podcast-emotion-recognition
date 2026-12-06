import glob, os, sys, io, re
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
fs = sorted(glob.glob(os.path.join(BASE, "cleaned csvs", "*.csv")))
ds = []
for f in fs:
    d = pd.read_csv(f)
    d["srcfile"] = os.path.basename(f)
    ds.append(d)
D = pd.concat(ds, ignore_index=True).drop_duplicates(subset=["episode", "segment_id"])
D["g"] = D.genre.astype(str).str.strip().str.lower().replace("nan", None)
ep = D.groupby("episode").agg(
    g=("g", lambda s: s.dropna().mode().iloc[0] if s.notna().any() else None),
    n=("segment_id", "size"), src=("srcfile", "first")).reset_index()
ep = ep.sort_values("g", na_position="last")
with open(os.path.join(BASE, "phase2", "episode_titles.txt"), "w", encoding="utf-8") as fh:
    for _, r in ep.iterrows():
        fh.write(f"{r.g}\t{r.n}\t{r.episode}\n")
print("written", len(ep))
