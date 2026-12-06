"""Data harmonisation for DLP Phase 2.

Reads the released per-episode CSVs (``cleaned csvs``) and the four
student-annotated files (which retain the original ASR transcript), then
normalises emotion and genre labels and writes tidy tables used by the
whole experiment.
"""
import glob
import os
import re
import sys
import io
import unicodedata

import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(BASE, "phase2", "data")
os.makedirs(OUT, exist_ok=True)

# --------------------------------------------------------------------------
# Label spaces
# --------------------------------------------------------------------------
EMOTIONS = ["neutral", "anger", "sad", "happy", "hopeful", "sarcastic",
            "contempt", "excited", "surprise", "sympathetic", "disgust", "fear"]

# 13-genre label space used by the course.  Food is not part of this list:
# the released data contains no Food episode (the handout's table lists 14
# names but repeatedly refers to 13 genres).
GENRES = ["Politics", "Business", "Showbiz", "Social Cultural Issues",
          "Religious", "Crime", "Health", "Sports", "Information Technology",
          "Music", "Education", "Traveling", "Fitness"]
GENRE_ALIASES = {g.lower(): g for g in GENRES}

QWEN_CLASSES = ["neutral", "anger", "sadness", "happiness", "surprise", "fear", "disgust"]

# --------------------------------------------------------------------------
# Emotion mapping (free-text student labels -> 12 canonical emotions)
# --------------------------------------------------------------------------
EMO_MAP = {
    # sad
    "sad": "sad", "sadness": "sad", "disappointment": "sad", "disappointed": "sad",
    "disappoointment": "sad", "disappointmentت": "sad", "hopeless": "sad",
    "gloomy": "sad", "upset": "sad", "grief": "sad",
    # happy
    "happy": "happy", "happiness": "happy", "joy": "happy", "jolly": "happy",
    "playful": "happy", "funny": "happy", "relief": "happy", "proud": "happy",
    "grateful": "happy", "amused": "happy", "cheerful": "happy",
    # disgust
    "disgust": "disgust", "disgusted": "disgust", "disapproval": "disgust",
    "disapproving": "disgust", "condemnation": "disgust", "disge:": "disgust",
    "revulsion": "disgust", "distaste": "disgust",
    # surprise
    "surprise": "surprise", "surprised": "surprise", "astonished": "surprise",
    "shock": "surprise", "shocked": "surprise", "amazed": "surprise",
    # fear
    "fear": "fear", "fearful": "fear", "scared": "fear", "anxious": "fear",
    "concerned": "fear", "worried": "fear", "nervous": "fear", "afraid": "fear",
    # anger
    "anger": "anger", "angry": "anger", "frustration": "anger",
    "frustated": "anger", "frustation": "anger", "mad": "anger",
    "aggressive": "anger", "annoyance": "anger", "irritated": "anger",
    "rage": "anger",
    # contempt / sarcasm
    "contempt": "contempt", "critical": "contempt", "critcism": "contempt",
    "criticism": "contempt", "sarcastic": "sarcastic", "sarcasm": "sarcastic",
    "mocking": "sarcastic", "irony": "sarcastic", "taunt": "sarcastic",
    "contempt/sarcastic": "contempt",
    # neutral / no clear emotion
    "neutral": "neutral", "calm": "neutral", "polite": "neutral",
    "informative": "neutral", "analytical": "neutral", "serious": "neutral",
    "thoughtful": "neutral", "reflective": "neutral", "confident": "neutral",
    "questioning": "neutral", "curious": "neutral", "interested": "neutral",
    "discussion": "neutral",
    # excited
    "excited": "excited", "excitement": "excited", "enthusiastic": "excited",
    "eager": "excited", "energetic": "excited",
    # sympathetic
    "sympathetic": "sympathetic", "sympathy": "sympathetic",
    "empathetic": "sympathetic", "compassion": "sympathetic",
    "caring": "sympathetic", "warm": "sympathetic", "supportive": "sympathetic",
    # hopeful
    "hopeful": "hopeful", "hope": "hopeful", "optimism": "hopeful",
    "optimistic": "hopeful", "encouraging": "hopeful", "anticipation": "hopeful",
    "inspired": "hopeful",
}

QWEN_MAP = {
    "neutral": "neutral", "informative": "neutral", "opinionated": "neutral",
    "story telling": "neutral", "agreeing": "neutral", "appreciated": "neutral",
    "anger": "anger", "aggressive": "anger", "frustration": "anger",
    "sadness": "sadness", "sad": "sadness", "disappointment": "sadness",
    "happiness": "happiness", "happy": "happiness", "excited": "happiness",
    "pleasant": "happiness", "joy": "happiness",
    "surprise": "surprise", "fear": "fear",
    "disgust": "disgust", "critical": "disgust", "disapproving": "disgust",
}

# --------------------------------------------------------------------------
# Genre mapping (free-text student genre -> 13 canonical genres)
# --------------------------------------------------------------------------
GENRE_MAP = {
    "politics": "Politics", "political vlog": "Politics",
    "political and social commentary": "Politics", "political commentary": "Politics",
    "news/political podcast": "Politics", "governance": "Politics",
    "current affairs": "Politics", "geopolitical": "Politics",
    "international alliance affairs": "Politics",
    "military history, defense analysis, or geopolitics": "Politics",
    "military": "Politics", "judiciary and courts": "Politics",
    "law": "Politics", "legal": "Politics", "constitutional amendment": "Politics",
    "security": "Politics", "government speech": "Politics",
    "business": "Business", "business & economy": "Business", "economics": "Business",
    "economic": "Business", "economic analysis": "Business",
    "economic policy": "Business", "economy": "Business",
    "stock market and investing": "Business", "taxation and revenue": "Business",
    "digital banking and fintech": "Business", "financial inclusion": "Business",
    "lending and credit": "Business", "real estate and construction": "Business",
    "regulation and economy": "Business",
    "business and entrepreneurship": "Business", "agriculture and trade": "Business",
    "automotive": "Business", "workplace": "Business",
    "privatization and energy": "Business", "privatization and state enterprises": "Business",
    "infrastructure": "Business", "public finance, tax policy": "Business",
    "showbiz": "Showbiz", "media": "Showbiz", "interview": "Showbiz",
    "interview / talk show": "Showbiz", "personal life and career": "Showbiz",
    "biography": "Showbiz", "lifestyle": "Showbiz", "banter & lifestyle": "Showbiz",
    "personal story": "Showbiz",
    "social cultural issues": "Social Cultural Issues",
    "social cultural issuses": "Social Cultural Issues",
    "society & culture": "Social Cultural Issues", "cultural issues": "Social Cultural Issues",
    "social": "Social Cultural Issues", "social criticism": "Social Cultural Issues",
    "social issue": "Social Cultural Issues", "social issues": "Social Cultural Issues",
    "social commentary": "Social Cultural Issues", "social media": "Social Cultural Issues",
    "astrology": "Social Cultural Issues", "philosophy": "Social Cultural Issues",
    "religious": "Religious", "religion": "Religious",
    "religious & spirtuality": "Religious", "religion & ethics": "Religious",
    "health": "Health", "mental health": "Health",
    "education": "Education", "career": "Education",
    "information technology": "Information Technology",
    "technology and ai": "Information Technology", "technology": "Information Technology",
    "traveling": "Traveling", "sports": "Sports", "music": "Music",
    "crime": "Crime", "food": "Food", "fitness": "Fitness",
}

# Title keyword rules, used only for episodes with no usable genre label.
TITLE_RULES = [
    ("Sports", ["cricket", "asia cup", "norway cup", "babar", "rizwan", "saim ayub",
                "hafeez", "younis khan", "icc", "champions trophy", "pct", "match"]),
    ("Music", ["song", "singer", "malkoo", "music", "poet", "najmi"]),
    ("Religious", ["hajj", "quran", "islam", "mufti", "allama", "molana", "maulana",
                   "ramzan", "ramadan", "karbala", "spiritual", "jin", "jadu",
                   "black magic", "sultan bahu", "madaris", "aura healer", "wazifay"]),
    ("Health", ["health", "doctor", "dr.", "dr ", "hospital", "disease", "gut",
                "brain", "infertile", "pharma", "birth defects", "depression",
                "anxiety", "healthcare", "mind"]),
    ("Information Technology", ["cyber", "hacker", "chatgpt", " ai ", "artificial intelligence",
                                "microsoft", "netsol", "tech industry", "technology"]),
    ("Education", ["education", "university", "school", "student", "literature", "scientist"]),
    ("Crime", ["murder", "arrest", "jail", "prison", "police", "mafia", "smuggling",
               "fraud", "scam", "don ", "attack", "case"]),
    ("Business", ["economy", "economic", "budget", "tax", "pia", "bank", "stock",
                  "trade", "investment", "business", "ceo", "privatis", "fbr", "sifc",
                  "imf", "rupee", "inflation", "exports", "market", "gold", "oil",
                  "debt", "finance", "tariff", "real estate", "industry", "psx",
                  "agriculture", "energy", "counterfeit", "bareeze"]),
    ("Showbiz", ["tamasha", "actor", "actress", "drama", "film", "showbiz",
                 "kapil", "youtuber", "saba qamar", "warda malik", "usman virk",
                 "patlu", "kashif khan", "stardom"]),
    ("Social Cultural Issues", ["feminism", "patriarchy", "culture", "society", "marriage",
                                "relationship", "gen z", "youth", "women", "harassment",
                                "palmistry", "astrology", "tarot", "brain drain",
                                "loadshedding", "indigenous", "cities"]),
    ("Politics", ["imran khan", "pti", "pml", "ppp", "mqm", "election", "army",
                  "general", "modi", "trump", "kashmir", "gaza", "iran", "israel",
                  "taliban", "constitution", "amendment", "prime minister", "president",
                  "judiciary", "supreme court", "government", "minister", "diplomacy",
                  "border", "war", "defense", "zardari", "nawaz", "bilawal",
                  "establishment", "bureaucracy", "achakzai", "pakistan"]),
]


def norm_text(x):
    if pd.isna(x):
        return ""
    x = unicodedata.normalize("NFKC", str(x))
    return re.sub(r"\s+", " ", x).strip()


def map_emotion(x):
    return EMO_MAP.get(norm_text(x).lower().replace("_", " "))


def map_qwen(x):
    return QWEN_MAP.get(norm_text(x).lower())


def map_genre_raw(x):
    return GENRE_MAP.get(norm_text(x).lower())


def genre_from_title(title):
    t = " " + norm_text(title).lower().replace("_", " ") + " "
    for genre, keys in TITLE_RULES:
        for k in keys:
            if k in t:
                return genre
    return None


def read_csv_robust(path):
    for enc in ("utf-8", "utf-8-sig", "cp1252"):
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(path, encoding="utf-8", errors="replace")


# --------------------------------------------------------------------------
# Load released data
# --------------------------------------------------------------------------
files = sorted(glob.glob(os.path.join(BASE, "cleaned csvs", "*.csv")))
frames = []
for f in files:
    d = read_csv_robust(f)
    d["srcfile"] = os.path.basename(f)
    frames.append(d)
D = pd.concat(frames, ignore_index=True)

# Drop exact duplicate (episode, segment) rows created by overlapping uploads
D["segment_id"] = pd.to_numeric(D["segment_id"], errors="coerce")
D = D.dropna(subset=["segment_id"])
D["segment_id"] = D["segment_id"].astype(int)
D = D.sort_values(["episode", "segment_id", "srcfile"]).drop_duplicates(
    subset=["episode", "segment_id"], keep="first").reset_index(drop=True)

for c in ["start_s", "end_s", "duration_s"]:
    D[c] = pd.to_numeric(D[c], errors="coerce")

D["human_transcript"] = D["human_transcript"].map(norm_text)
D["genre_raw"] = D["genre"].map(norm_text).str.lower()
D["genre_raw"] = D["genre_raw"].replace("", np.nan)
D["human_label_raw"] = D["human_label"].map(norm_text).str.lower()
D["llm_label_raw"] = D["llm_label"].map(norm_text).str.lower()
D["human_label"] = D["human_label"].map(map_emotion)
D["qwen_label"] = D["llm_label"].map(map_qwen)

# Episode genre: majority vote over clip-level mapped labels
D["genre_clip"] = D["genre_raw"].map(map_genre_raw)

def episode_genre(g):
    vals = g.dropna()
    if len(vals):
        return vals.value_counts().idxmax()
    return None

ep_genre = D.groupby("episode")["genre_clip"].apply(episode_genre)
# fall back to title rules for episodes with no mapped label
fallback = {ep: genre_from_title(ep) for ep in ep_genre[ep_genre.isna()].index}
for ep, g in fallback.items():
    if g:
        ep_genre.loc[ep] = g
D["genre"] = D["episode"].map(ep_genre)

D["reviewed_bool"] = D["reviewed"].astype(str).str.strip().str.lower().isin(
    ["true", "yes", "done", "1", "1.0", "bm"])

D["word_count"] = D["human_transcript"].str.split().str.len()
D["char_count"] = D["human_transcript"].str.len()

KEEP = ["episode", "segment_id", "speaker", "start_s", "end_s", "duration_s",
        "human_transcript", "word_count", "char_count", "llm_label_raw", "qwen_label",
        "llm_confidence", "human_label_raw", "human_label", "genre_raw", "genre",
        "genre_clip", "reviewed_bool", "audio_features", "srcfile"]
T = D[KEEP].copy()
T.to_csv(os.path.join(OUT, "clips_all.csv"), index=False, encoding="utf-8")

# --------------------------------------------------------------------------
# Four assigned episodes: original ASR vs corrected transcript
# --------------------------------------------------------------------------
assigned = []
for f in sorted(glob.glob(os.path.join(BASE, "annotated csvs", "*.csv"))):
    d = read_csv_robust(f)
    d["srcfile"] = os.path.basename(f)
    assigned.append(d)
A = pd.concat(assigned, ignore_index=True)
A["segment_id"] = pd.to_numeric(A["segment_id"], errors="coerce").astype("Int64")
A = A.drop_duplicates(subset=["episode", "segment_id"], keep="first")
A["transcript"] = A["transcript"].map(norm_text)
A["human_transcript_a"] = A["human_transcript"].map(norm_text)
A["qwen_label"] = A["llm_label"].map(map_qwen)
A["human_label_1_c"] = A.get("human_label_1", pd.Series(index=A.index)).map(map_emotion)
A["human_label_2_c"] = A.get("human_label_2", pd.Series(index=A.index)).map(map_emotion)
A["genre_annot"] = A["genre"].map(norm_text).str.title().map(
    lambda x: GENRE_ALIASES.get(str(x).lower(), x))
# use the released, adjudicated label where available
released = T[["episode", "segment_id", "human_label", "genre"]].drop_duplicates(
    subset=["episode", "segment_id"])
A = A.drop(columns=[c for c in ["human_label", "genre"] if c in A.columns]).merge(
    released, on=["episode", "segment_id"], how="left")
A["genre"] = A["genre"].fillna(A["genre_annot"])
A["word_count_orig"] = A["transcript"].str.split().str.len()
A["word_count_corr"] = A["human_transcript_a"].str.split().str.len()
A.to_csv(os.path.join(OUT, "assigned_episodes.csv"), index=False, encoding="utf-8")

# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------
print("clips:", len(T), "episodes:", T.episode.nunique())
print("\nhuman emotion coverage (canonical):")
print(T.human_label.value_counts(dropna=False).to_string())
print("\nqwen emotion coverage (canonical):")
print(T.qwen_label.value_counts(dropna=False).to_string())
print("\ngenre coverage (episodes):")
print(T.groupby("genre").episode.nunique().sort_values(ascending=False).to_string())
print("\ngenre coverage (clips):")
print(T.genre_clip.value_counts(dropna=False).to_string())
print("\nepisodes with no genre:", T[T.genre.isna()].episode.nunique())
print("\nreviewed:", T.reviewed_bool.value_counts().to_string())
print("\nmissing human label:", T.human_label.isna().sum())
print("\nassigned episodes:", len(A), A.episode.nunique())
print(A.groupby("episode").agg(n=("segment_id", "size"),
                               wc_orig=("word_count_orig", "sum"),
                               wc_corr=("word_count_corr", "sum")).to_string())
