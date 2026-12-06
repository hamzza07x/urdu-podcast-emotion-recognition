"""TF-IDF (character n-gram) features: a third, fast text representation and
the encoder used by the Streamlit app."""
import os
import sys
import io

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dlp_core as C

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def main():
    D = C.load_clips()
    texts = D.human_transcript.fillna("").tolist()
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3,
                          max_features=250000, sublinear_tf=True, lowercase=True,
                          dtype=np.float32)
    X = vec.fit_transform(texts)
    print("tfidf", X.shape, "nnz", X.nnz, flush=True)
    import joblib
    joblib.dump(vec, os.path.join(C.EMB, "tfidf_vectorizer.joblib"), compress=3)
    from scipy import sparse
    sparse.save_npz(os.path.join(C.EMB, "tfidf.npz"), X)
    svd = TruncatedSVD(n_components=256, random_state=0, algorithm="randomized", n_iter=5)
    Z = svd.fit_transform(X).astype(np.float32)
    # L2 normalise for cosine-friendly models
    Z = Z / np.clip(np.linalg.norm(Z, axis=1, keepdims=True), 1e-9, None)
    np.save(os.path.join(C.EMB, "tfidf_svd.npy"), Z)
    C.save_json({"explained_variance": float(svd.explained_variance_ratio_.sum()),
                 "shape": list(X.shape)}, os.path.join(C.RES, "tfidf_svd.json"))
    print("svd", Z.shape, "evr", svd.explained_variance_ratio_.sum())


if __name__ == "__main__":
    main()
