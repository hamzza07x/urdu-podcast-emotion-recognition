"""DLP Phase-2 Streamlit app: emotion prediction and trends for a transcribed
Urdu podcast episode.

Run locally:
    streamlit run app.py

The app expects a CSV with at least ``start_s`` and ``transcript`` columns.
Model weights are small; the multilingual encoder is downloaded once from the
Hugging Face Hub and cached by Streamlit.
"""
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
MODEL_DIR = APP_DIR / "model"
EMOTIONS = ["neutral", "anger", "sad", "happy", "hopeful", "sarcastic",
            "contempt", "excited", "surprise", "sympathetic", "disgust", "fear"]
E2I = {e: i for i, e in enumerate(EMOTIONS)}
COLORS = plt.cm.tab20(np.linspace(0, 1, 20))

st.set_page_config(page_title="Urdu Podcast Emotion Analyser", layout="wide")


@st.cache_resource(show_spinner="Loading the text encoder (once per session)...")
def load_encoder():
    import onnxruntime as ort
    from tokenizers import Tokenizer
    cache = APP_DIR.parent / "cache" / "e5base"
    tok_path = cache / "tokenizer.json"
    model_path = cache / "model_quantized.onnx"
    if not (tok_path.exists() and model_path.exists()):
        from huggingface_hub import hf_hub_download
        tok_path = hf_hub_download("Xenova/multilingual-e5-base", "tokenizer.json")
        model_path = hf_hub_download("Xenova/multilingual-e5-base", "onnx/model_quantized.onnx")
    tok = Tokenizer.from_file(str(tok_path))
    tok.enable_truncation(max_length=160)
    tok.enable_padding(pad_id=1, pad_token="<pad>")
    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    return tok, sess


@st.cache_resource(show_spinner="Loading the emotion classifier...")
def load_classifier():
    with open(MODEL_DIR / "model_card.json", encoding="utf-8") as f:
        card = json.load(f)
    kind = card.get("model_type", "lr")
    if kind == "mlp":
        z = np.load(MODEL_DIR / "emotion_mlp.npz")
        return card, {k: z[k] for k in z.files}
    import joblib
    bundle = joblib.load(MODEL_DIR / "emotion_lr.joblib")
    return card, bundle


def embed(texts, tok, sess, progress=None):
    out = np.zeros((len(texts), 768), dtype=np.float32)
    batch = 32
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
        if progress is not None:
            progress.progress(min(1.0, (i + len(chunk)) / len(texts)))
    return out


def predict(X, card, model):
    if card.get("model_type", "lr") == "mlp":
        X = (X - model["mu"]) / (model["sd"] + 1e-6)
        h = np.maximum(X @ model["W1"] + model["b1"], 0)
        z = h @ model["W2"] + model["b2"]
    else:
        X = (X - model["mu"]) / (model["sd"] + 1e-6)
        z = model["model"].decision_function(X)
        if z.ndim == 1:
            z = np.vstack([-z, z]).T
    z = z - z.max(1, keepdims=True)
    p = np.exp(z) / np.exp(z).sum(1, keepdims=True)
    return p


def trend_figure(df, value_col="emotion"):
    d = df.copy()
    t = pd.to_numeric(d["start_s"], errors="coerce").fillna(0)
    d["bin"] = (t // 300).astype(int) * 5
    counts = d.groupby(["bin", value_col]).size().rename("n").reset_index()
    totals = counts.groupby("bin").n.transform("sum")
    counts["share"] = counts.n / totals
    fig, ax = plt.subplots(figsize=(11, 3.8))
    for i, e in enumerate(EMOTIONS):
        s = counts[counts[value_col] == e].sort_values("bin")
        if len(s):
            ax.plot(s.bin, s.share, marker="o", ms=3, lw=1.6, label=e, color=COLORS[i % 20])
    ax.set_xlabel("minutes from start")
    ax.set_ylabel("share of clips")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.25)
    ax.legend(ncol=6, fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.28))
    fig.tight_layout()
    return fig


def timeline_figure(df):
    d = df.copy()
    d["t"] = pd.to_numeric(d["start_s"], errors="coerce").fillna(0) / 60
    fig, ax = plt.subplots(figsize=(11, 2.6))
    for i, e in enumerate(EMOTIONS):
        s = d[d.emotion == e]
        ax.scatter(s.t, np.full(len(s), i), s=10, color=COLORS[i % 20], label=e)
    ax.set_yticks(range(len(EMOTIONS)), EMOTIONS, fontsize=8)
    ax.set_xlabel("minutes from start")
    ax.set_title("Per-clip emotion timeline")
    fig.tight_layout()
    return fig


def main():
    st.title("Urdu Podcast Emotion Analyser")
    st.caption("DLP Phase 2 - text-based emotion recognition for 24-second podcast clips")

    card, model = load_classifier()
    tok, sess = load_encoder()

    with st.sidebar:
        st.header("Model")
        st.write(f"**Encoder:** multilingual-e5-base (XLM-R base, ONNX int8)")
        st.write(f"**Classifier:** {card.get('model_type', 'lr').upper()}")
        st.write(f"**Test macro-F1:** {card.get('macro_f1', float('nan')):.3f}")
        st.write(f"**Test UAR:** {card.get('uar', float('nan')):.3f}")
        st.write("Trained on human-reviewed labels (12 emotions).")
        st.info("The model loads once per session. A 150-clip episode takes about 15-30 s on a free CPU.")

    up = st.file_uploader("Upload a transcribed episode CSV", type=["csv"])
    demo_mode = st.query_params.get("demo") == "1"
    if up is None and not demo_mode:
        st.markdown("**Required columns:** `start_s`, `human_transcript`. "
                    "Optional: `end_s`, `episode`, `speaker`.")
        return

    if up is not None:
        try:
            df = pd.read_csv(up)
        except Exception as exc:
            st.error(f"Could not read the CSV: {exc}")
            return
    else:
        demo_path = APP_DIR / "demo_episode.csv"
        if not demo_path.exists():
            st.error("Demo file not found. Upload a CSV instead.")
            return
        df = pd.read_csv(demo_path)
        st.info(f"Demo mode: loaded `{demo_path.name}` (a held-out episode).")

    missing = [c for c in ["start_s", "transcript"] if c not in df.columns]
    if missing:
        st.error(f"Missing required column(s): {', '.join(missing)}. "
                 "The file must contain `start_s` and `transcript`.")
        return
    if len(df) == 0:
        st.error("The uploaded CSV is empty.")
        return
    if df["transcript"].isna().all():
        st.error("The `transcript` column is empty.")
        return

    df = df.reset_index(drop=True)
    df["transcript"] = df["transcript"].fillna("")
    st.info(f"Loaded {len(df)} clips.")

    bar = st.progress(0.0)
    X = embed(df.transcript.tolist(), tok, sess, bar)
    proba = predict(X, card, model)
    df["emotion"] = [EMOTIONS[i] for i in proba.argmax(1)]
    df["confidence"] = proba.max(1)
    bar.progress(1.0)
    st.success("Predictions ready.")

    c1, c2, c3 = st.columns(3)
    c1.metric("Clips", len(df))
    c2.metric("Dominant emotion", df.emotion.mode().iloc[0])
    c3.metric("Mean confidence", f"{df.confidence.mean():.2f}")

    st.subheader("Predictions")
    show_cols = [c for c in ["start_s", "end_s", "speaker", "human_transcript", "emotion", "confidence"] if c in df.columns]
    st.dataframe(df[show_cols], width="stretch", height=320)
    st.download_button("Download predictions as CSV",
                       df.to_csv(index=False).encode("utf-8-sig"),
                       file_name="emotion_predictions.csv", mime="text/csv")

    st.subheader("Emotion trends (5-minute bins)")
    st.pyplot(trend_figure(df))

    st.subheader("Per-clip timeline")
    st.pyplot(timeline_figure(df))

    with st.expander("Class distribution"):
        st.bar_chart(df.emotion.value_counts())


if __name__ == "__main__":
    main()
