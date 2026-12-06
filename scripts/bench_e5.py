import os, sys, time
import numpy as np
import pandas as pd
from tokenizers import Tokenizer
import onnxruntime as ort

BASE = r"D:\p230577\DLP project"
E5 = os.path.join(BASE, "phase2", "cache", "e5base")
D = pd.read_csv(os.path.join(BASE, "phase2", "data", "clips_all.csv"))
texts = D.human_transcript.fillna("").tolist()[-512:]

tok = Tokenizer.from_file(os.path.join(E5, "tokenizer.json"))
tok.enable_truncation(max_length=160)
tok.enable_padding(pad_id=1, pad_token="<pad>")

for batch, threads in [(32, 8), (64, 8), (64, 12), (96, 12)]:
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 2
    sess = ort.InferenceSession(os.path.join(E5, "model_quantized.onnx"),
                                providers=["CPUExecutionProvider"], sess_options=so)
    n = 256
    t0 = time.time()
    for i in range(0, n, batch):
        chunk = ["query: " + t for t in texts[i:i + batch]]
        enc = tok.encode_batch(chunk)
        ids = np.array([e.ids for e in enc], dtype=np.int64)
        mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
        hidden = sess.run(None, {"input_ids": ids, "attention_mask": mask})[0]
        m = mask[..., None].astype(np.float32)
        pooled = (hidden * m).sum(1) / np.clip(m.sum(1), 1e-9, None)
    dt = time.time() - t0
    print(f"batch {batch} threads {threads}: {n/dt:.2f} clips/s ({dt:.1f}s)", flush=True)
