"""Generate and cache text embeddings.

Encoder A: multilingual-e5-base (XLM-R base architecture) exported to ONNX.
Encoder B: Word2Vec trained on the podcast corpus itself.

Run:  python phase2/scripts/embed.py [e5|w2v|all]
"""
import os
import re
import sys
import time
import io
import json

import numpy as np
import pandas as pd
from tokenizers import Tokenizer

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P2 = os.path.join(BASE, "phase2")
DATA = os.path.join(P2, "data")
CACHE = os.path.join(P2, "cache")
EMB = os.path.join(P2, "embeddings")
os.makedirs(EMB, exist_ok=True)

MAX_LEN = 160
BATCH = 32
E5_DIR = os.path.join(CACHE, "e5base")


def load_clips():
    return pd.read_csv(os.path.join(DATA, "clips_all.csv"))


def ensure_e5():
    """Return local tokenizer/model paths, downloading the ONNX export if needed."""
    tok_path = os.path.join(E5_DIR, "tokenizer.json")
    model_path = os.path.join(E5_DIR, "model_quantized.onnx")
    if os.path.exists(tok_path) and os.path.exists(model_path):
        return tok_path, model_path
    from huggingface_hub import hf_hub_download
    os.makedirs(E5_DIR, exist_ok=True)
    print("downloading multilingual-e5-base ONNX int8 to", E5_DIR, flush=True)
    tok_path = hf_hub_download("Xenova/multilingual-e5-base", "tokenizer.json",
                               local_dir=E5_DIR)
    model_path = hf_hub_download("Xenova/multilingual-e5-base",
                                 "onnx/model_quantized.onnx", local_dir=E5_DIR)
    return tok_path, model_path


def embed_e5(texts, out_path, prefix="query: ", log_every=50):
    import onnxruntime as ort

    tok_path, model_path = ensure_e5()
    tok = Tokenizer.from_file(tok_path)
    tok.enable_truncation(max_length=MAX_LEN)
    tok.enable_padding(pad_id=1, pad_token="<pad>")
    so = ort.SessionOptions()
    so.intra_op_num_threads = 8
    so.inter_op_num_threads = 2
    sess = ort.InferenceSession(model_path,
                                providers=["CPUExecutionProvider"], sess_options=so)

    n = len(texts)
    dim = 768
    if os.path.exists(out_path):
        print(f"{out_path} already exists; skipping")
        return
    out = np.zeros((n, dim), dtype=np.float32)
    start = 0
    # resume from a partial file (stored as the filled prefix)
    part = out_path + ".part.npy"
    idx_path = out_path + ".part.idx"
    if os.path.exists(part) and os.path.exists(idx_path):
        prev = np.load(part)
        start = int(np.load(idx_path)[0])
        if prev.ndim == 2 and prev.shape[1] == dim and prev.shape[0] <= n:
            m = min(prev.shape[0], start, n)
            out[:m] = prev[:m]
            start = m
            print(f"resuming at {start}/{n}")
        else:
            print("ignoring partial file with wrong shape")
    elif os.path.exists(part):
        print("ignoring orphan partial file (no index)")

    t0 = time.time()
    for i in range(start, n, BATCH):
        batch = [prefix + ("" if pd.isna(t) else str(t)) for t in texts[i:i + BATCH]]
        enc = tok.encode_batch(batch)
        ids = np.array([e.ids for e in enc], dtype=np.int64)
        mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
        hidden = sess.run(None, {"input_ids": ids, "attention_mask": mask})[0]
        m = mask[..., None].astype(np.float32)
        pooled = (hidden * m).sum(1) / np.clip(m.sum(1), 1e-9, None)
        pooled = pooled / np.clip(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-9, None)
        out[i:i + len(batch)] = pooled

        if (i // BATCH) % log_every == 0:
            done = min(i + BATCH, n)
            rate = (done - start) / max(time.time() - t0, 1e-9)
            eta = (n - done) / max(rate, 1e-9) / 60
            print(f"{done}/{n}  {rate:.1f}/s  ETA {eta:.1f} min", flush=True)
            # atomic checkpoint of the filled prefix only (much less I/O)
            tmp = part + ".tmp.npy"
            np.save(tmp, out[:done])
            os.replace(tmp, part)
            tmp_idx = idx_path + ".tmp.npy"
            np.save(tmp_idx, np.array([done]))
            os.replace(tmp_idx, idx_path)
    tmp = out_path + ".tmp.npy"
    np.save(tmp, out)
    os.replace(tmp, out_path)
    for f in [part, idx_path]:
        if os.path.exists(f):
            os.remove(f)
    print("saved", out_path, out.shape)


def tokenize_urdu(text):
    text = str(text).lower()
    return re.findall(r"[\w\u0600-\u06ff]+", text)


def train_w2v(texts, out_prefix, dim=300):
    from gensim.models import Word2Vec

    corpus = [tokenize_urdu(t) for t in texts]
    print("corpus docs", len(corpus), "tokens", sum(len(c) for c in corpus))
    model = Word2Vec(sentences=corpus, vector_size=dim, window=6, min_count=3,
                     sg=1, negative=10, epochs=8, workers=4, sample=1e-4, seed=42)
    model.wv.save(out_prefix + ".kv")
    print("w2v vocab", len(model.wv))

    def doc_vec(tokens):
        vs = [model.wv[w] for w in tokens if w in model.wv]
        if not vs:
            return np.zeros(dim, dtype=np.float32)
        v = np.mean(vs, axis=0)
        n = np.linalg.norm(v)
        return (v / n if n > 0 else v).astype(np.float32)

    # document vectors in chunks so memory stays flat
    n = len(corpus)
    out = np.zeros((n, dim), dtype=np.float32)
    for i, toks in enumerate(corpus):
        out[i] = doc_vec(toks)
        if i % 10000 == 0:
            print("doc", i, flush=True)
    np.save(out_prefix + ".npy", out)
    print("saved", out_prefix, out.shape)


def main(which="all"):
    D = load_clips()
    if which in ("e5", "all"):
        print("=== E5 embeddings (corrected transcripts) ===")
        embed_e5(D.human_transcript.tolist(), os.path.join(EMB, "e5.npy"))
        if which == "e5":
            return
    if which in ("w2v", "all"):
        print("=== Word2Vec embeddings ===")
        train_w2v(D.human_transcript.tolist(), os.path.join(EMB, "w2v"))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
