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
    ng=("g", "nunique"), n=("segment_id", "size"), src=("srcfile", "first"))
print(ep.g.value_counts(dropna=False).to_string())
print("\nEpisodes with no genre:")
print(ep[ep.g.isna()][["src", "n"]].to_string())
print("\nGeneric-label episodes:")
for lab in ["podcast", "interview", "media", "news", "discussion", "commentary", "news & current affairs"]:
    sub = ep[ep.g == lab]
    print(f"\n=== {lab} ({len(sub)}) ===")
    for s in sub.src.tolist():
        print("  ", s[:110])
