import glob, os, sys, io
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
D = pd.concat(ds, ignore_index=True)

print("rows", len(D), "episodes", D.episode.nunique(), "files", len(fs))
print("\n--- human labels ---")
print(D.human_label.astype(str).str.strip().str.lower().value_counts().to_string())
print("\n--- review flags ---")
print(D.reviewed.astype(str).str.strip().str.lower().value_counts().to_string())
print("\n--- genre per episode nunique ---")
print(D.groupby("episode").genre.nunique(dropna=False).value_counts().to_string())
print("\n--- rows/episode ---")
print(D.groupby("episode").size().describe().to_string())
print("\n--- episode duration ---")
ep = D.groupby("episode").agg(start=("start_s", "min"), end=("start_s", "max"), n=("segment_id", "size"))
print(ep.describe().to_string())
print("\n--- duplicate episodes ---")
dup = D.groupby("episode").srcfile.nunique()
print(dup[dup > 1].to_string())
print("\n--- missing transcript ---")
print(D[["transcript", "human_transcript"]].isna().sum())
print("\n--- sample audio_features ---")
print(D.audio_features.dropna().iloc[0][:500])
print("\n--- speakers ---")
print(D.speaker.value_counts().head(20).to_string())
