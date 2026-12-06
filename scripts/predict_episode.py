"""Generate the per-clip prediction CSV for an episode CSV.

This is the same inference path as ``streamlit_app/app.py``: E5 ONNX int8
embeddings + the trained 12-class logistic-regression model.

Usage:
    python phase2/scripts/predict_episode.py
    python phase2/scripts/predict_episode.py --input my_episode.csv --output my_predictions.csv
"""
import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import onnxruntime as ort
from tokenizers import Tokenizer

P2 = Path(__file__).resolve().parents[1]
APP = P2 / "streamlit_app"
CACHE = P2 / "cache" / "e5base"
MODEL = APP / "model"

EMOTIONS = ["neutral", "anger", "sad", "happy", "hopeful", "sarcastic",
            "contempt", "excited", "surprise", "sympathetic", "disgust", "fear"]


def embed(texts, tok, sess, batch=32):
    out = np.zeros((len(texts), 768), dtype=np.float32)
    for i in range(0, len(texts), batch):
        chunk = ["query: " + ("" if pd.isna(t) else str(t)) for t in texts[i:i + batch]]
        enc = tok.encode_batch(chunk)
        ids = np.array([e.ids for e in enc], dtype=np.int64)
        mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
        hidden = sess.run(None, {"input_ids": ids, "attention_mask": mask})[0]
        m = mask[..., None].astype(np.float32)
        pooled = (hidden * m).sum(1) / np.clip(m.sum(1), 1e-9, None)
        pooled /= np.clip(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-9, None)
        out[i:i + len(chunk)] = pooled
    return out


def predict(X, bundle):
    X = (X - bundle["mu"]) / (bundle["sd"] + 1e-6)
    z = bundle["model"].decision_function(X)
    z = z - z.max(1, keepdims=True)
    p = np.exp(z) / np.exp(z).sum(1, keepdims=True)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(APP / "demo_episode.csv"))
    ap.add_argument("--output", default=str(APP / "episode_predictions.csv"))
    args = ap.parse_args()

    t0 = time.time()
    df = pd.read_csv(args.input)
    if "transcript" not in df.columns and "human_transcript" in df.columns:
        df = df.rename(columns={"human_transcript": "transcript"})
    missing = [c for c in ("start_s", "transcript") if c not in df.columns]
    if missing:
        raise SystemExit(f"Missing required column(s): {', '.join(missing)}")
    if len(df) == 0:
        raise SystemExit("The input CSV is empty.")

    df = df.reset_index(drop=True)
    df["transcript"] = df["transcript"].fillna("")

    card = json.load(open(MODEL / "model_card.json", encoding="utf-8"))
    bundle = joblib.load(MODEL / "emotion_lr.joblib")
    tok = Tokenizer.from_file(str(CACHE / "tokenizer.json"))
    tok.enable_truncation(max_length=160)
    tok.enable_padding(pad_id=1, pad_token="<pad>")
    sess = ort.InferenceSession(str(CACHE / "model_quantized.onnx"),
                                providers=["CPUExecutionProvider"])

    print(f"encoding {len(df)} clips ...", flush=True)
    X = embed(df["transcript"].tolist(), tok, sess)
    proba = predict(X, bundle)
    df["emotion"] = [EMOTIONS[i] for i in proba.argmax(1)]
    df["confidence"] = proba.max(1)

    out = df.copy()
    if "true_emotion" in out.columns:
        out["correct"] = out["emotion"].eq(out["true_emotion"])

    out.to_csv(args.output, index=False, encoding="utf-8-sig")
    app_out = out.drop(columns=["correct"], errors="ignore")
    app_out.to_csv(APP / "emotion_predictions.csv", index=False, encoding="utf-8-sig")

    print(f"rows={len(out)}  dominant={out.emotion.mode().iloc[0]}  "
          f"mean_confidence={out.confidence.mean():.3f}  "
          f"time={time.time() - t0:.1f}s")
    if "true_emotion" in out.columns:
        from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
        y_true = out["true_emotion"].astype(str)
        y_pred = out["emotion"].astype(str)
        labels = sorted(set(y_true) | set(y_pred))
        print(f"accuracy={accuracy_score(y_true, y_pred):.4f}  "
              f"macro_f1={f1_score(y_true, y_pred, labels=labels, average='macro', zero_division=0):.4f}  "
              f"uar={balanced_accuracy_score(y_true, y_pred):.4f}")
    print("wrote", args.output)
    print("wrote", APP / "emotion_predictions.csv")


if __name__ == "__main__":
    main()
