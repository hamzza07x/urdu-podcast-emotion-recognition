"""A small NumPy MLP used for the Phase-2 experiments.

The same architecture is implemented with PyTorch in the notebook
(``EmotionMLP``); this module provides an identical forward/backward pass so
the experiments can run on machines where PyTorch DLLs are unavailable.

Features
--------
* one hidden layer, ReLU, dropout
* Adam + weight decay
* class-weighted cross-entropy
* focal loss
* optional class-balanced batch sampler
* optional forward loss correction for noisy labels (noise-transition matrix)
"""
import numpy as np


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def macro_f1(y_true, y_pred, labels):
    """Macro F1 over the given label ids (zero for absent classes)."""
    f1s = []
    for c in labels:
        tp = np.sum((y_true == c) & (y_pred == c))
        fp = np.sum((y_true != c) & (y_pred == c))
        fn = np.sum((y_true == c) & (y_pred != c))
        denom = 2 * tp + fp + fn
        f1s.append(2 * tp / denom if denom else 0.0)
    return float(np.mean(f1s))


def uar(y_true, y_pred, labels):
    recalls = []
    for c in labels:
        m = y_true == c
        if m.sum():
            recalls.append(np.mean(y_pred[m] == c))
    return float(np.mean(recalls)) if recalls else 0.0


class NumpyMLP:
    def __init__(self, n_in, n_hidden, n_out, dropout=0.2, seed=0):
        rng = np.random.default_rng(seed)
        self.W1 = (rng.standard_normal((n_in, n_hidden)) * np.sqrt(2.0 / n_in)).astype(np.float32)
        self.b1 = np.zeros(n_hidden, dtype=np.float32)
        self.W2 = (rng.standard_normal((n_hidden, n_out)) * np.sqrt(2.0 / n_hidden)).astype(np.float32)
        self.b2 = np.zeros(n_out, dtype=np.float32)
        self.dropout = dropout
        self.rng = rng

    def forward(self, X, training=False):
        h = X @ self.W1 + self.b1
        h = np.maximum(h, 0)
        if training and self.dropout > 0:
            self.mask = (self.rng.random(h.shape) > self.dropout).astype(np.float32)
            self.mask /= (1.0 - self.dropout)
            h = h * self.mask
        else:
            self.mask = None
        z = h @ self.W2 + self.b2
        return z, h

    def predict_proba(self, X, batch=4096):
        out = []
        for i in range(0, len(X), batch):
            z, _ = self.forward(X[i:i + batch], training=False)
            out.append(softmax(z))
        return np.vstack(out)

    def predict(self, X):
        return self.predict_proba(X).argmax(1)


def train_mlp(Xtr, ytr, Xval, yval, n_classes, hidden=256, dropout=0.25,
              lr=1e-3, batch_size=256, epochs=80, patience=10, weight_decay=1e-4,
              class_weight=None, focal_gamma=0.0, balanced_sampler=False,
              correction=None, seed=0, verbose=False):
    """Train the MLP.  ``correction`` is an optional (C, C) matrix T with
    T[j, k] = P(noisy label = k | true label = j)."""
    rng = np.random.default_rng(seed + 12345)
    model = NumpyMLP(Xtr.shape[1], hidden, n_classes, dropout=dropout, seed=seed)
    params = [model.W1, model.b1, model.W2, model.b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    b1, b2, eps = 0.9, 0.999, 1e-8

    if class_weight is None:
        class_weight = np.ones(n_classes, dtype=np.float32)
    class_weight = np.asarray(class_weight, dtype=np.float32)

    n = len(Xtr)
    steps_per_epoch = max(1, n // batch_size)
    best_f1, best_state, bad = -1.0, None, 0
    t = 0

    for ep in range(epochs):
        if balanced_sampler:
            # sample indices proportional to inverse class frequency
            freq = np.bincount(ytr, minlength=n_classes).astype(np.float64)
            p = (1.0 / np.maximum(freq, 1))[ytr]
            p /= p.sum()
            idx = rng.choice(n, size=steps_per_epoch * batch_size, replace=True, p=p)
        else:
            idx = rng.permutation(n)[:steps_per_epoch * batch_size]
        for s in range(steps_per_epoch):
            bi = idx[s * batch_size:(s + 1) * batch_size]
            Xb, yb = Xtr[bi], ytr[bi]
            z, h = model.forward(Xb, training=True)
            p = softmax(z)
            m_b = len(bi)

            if correction is not None:
                pn = p @ correction
                pn = np.clip(pn, 1e-9, None)
                loss = -np.log(pn[np.arange(m_b), yb] + 1e-9)
                # dL/dp = -T[:, y] / pn[y]
                dp = -correction[:, yb].T / np.clip(pn[np.arange(m_b), yb], 1e-9, None)[:, None]
                dp = dp / m_b
                # softmax jacobian
                dz = p * (dp - np.sum(p * dp, axis=1, keepdims=True))
                dz = dz * class_weight[yb][:, None]
            elif focal_gamma > 0:
                pt = np.clip(p[np.arange(m_b), yb], 1e-9, 1 - 1e-9)
                alpha = class_weight[yb]
                factor = alpha * (1 - pt) ** focal_gamma
                dz = factor[:, None] * (p - np.eye(n_classes, dtype=np.float32)[yb])
                dz *= (1 - focal_gamma * pt * np.log(pt) / (1 - pt + 1e-9))[:, None]
                dz = dz / m_b
            else:
                dz = (p - np.eye(n_classes, dtype=np.float32)[yb])
                dz = dz * class_weight[yb][:, None] / m_b

            dW2 = h.T @ dz + weight_decay * model.W2
            db2 = dz.sum(0)
            dh = dz @ model.W2.T
            if model.mask is not None:
                dh = dh * model.mask
            dh[h <= 0] = 0
            dW1 = Xb.T @ dh + weight_decay * model.W1
            db1 = dh.sum(0)
            grads = [dW1, db1, dW2, db2]

            t += 1
            for i, (p_, g_) in enumerate(zip(params, grads)):
                m[i] = b1 * m[i] + (1 - b1) * g_
                v[i] = b2 * v[i] + (1 - b2) * (g_ ** 2)
                mhat = m[i] / (1 - b1 ** t)
                vhat = v[i] / (1 - b2 ** t)
                p_ -= lr * mhat / (np.sqrt(vhat) + eps)

        pred = model.predict(Xval)
        f1 = macro_f1(yval, pred, np.unique(yval))
        if verbose:
            print(f"  epoch {ep + 1} val macro-F1 {f1:.4f}")
        if f1 > best_f1 + 1e-5:
            best_f1 = f1
            best_state = [p.copy() for p in params]
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    if best_state is not None:
        for p_, b_ in zip(params, best_state):
            p_[...] = b_
    return model, best_f1


class NumpyAutoencoder:
    def __init__(self, n_in, n_hidden=256, n_bottleneck=32, seed=0):
        rng = np.random.default_rng(seed)
        def init(a, b):
            return (rng.standard_normal((a, b)) * np.sqrt(2.0 / a)).astype(np.float32)
        self.W1, self.b1 = init(n_in, n_hidden), np.zeros(n_hidden, dtype=np.float32)
        self.W2, self.b2 = init(n_hidden, n_bottleneck), np.zeros(n_bottleneck, dtype=np.float32)
        self.W3, self.b3 = init(n_bottleneck, n_hidden), np.zeros(n_hidden, dtype=np.float32)
        self.W4, self.b4 = init(n_hidden, n_in), np.zeros(n_in, dtype=np.float32)

    def encode(self, X):
        h = np.maximum(X @ self.W1 + self.b1, 0)
        return np.maximum(h @ self.W2 + self.b2, 0)

    def forward(self, X):
        h1 = np.maximum(X @ self.W1 + self.b1, 0)
        z = np.maximum(h1 @ self.W2 + self.b2, 0)
        h2 = np.maximum(z @ self.W3 + self.b3, 0)
        out = h2 @ self.W4 + self.b4
        return out, (X, h1, z, h2)


def train_autoencoder(X, n_bottleneck=32, n_hidden=256, epochs=40, batch=256,
                      lr=1e-3, seed=0, verbose=False):
    rng = np.random.default_rng(seed)
    n, d = X.shape
    ae = NumpyAutoencoder(d, n_hidden, n_bottleneck, seed=seed)
    params = [ae.W1, ae.b1, ae.W2, ae.b2, ae.W3, ae.b3, ae.W4, ae.b4]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    b1, b2, eps = 0.9, 0.999, 1e-8
    t = 0
    losses = []
    for ep in range(epochs):
        idx = rng.permutation(n)
        tot = 0.0
        for s in range(0, n - batch + 1, batch):
            Xb = X[idx[s:s + batch]]
            out, (x, h1, z, h2) = ae.forward(Xb)
            err = out - Xb
            tot += float(np.mean(err ** 2))
            dout = 2 * err / (len(Xb) * d)
            dW4 = h2.T @ dout; db4 = dout.sum(0)
            dh2 = dout @ ae.W4.T; dh2[h2 <= 0] = 0
            dW3 = z.T @ dh2; db3 = dh2.sum(0)
            dz = dh2 @ ae.W3.T; dz[z <= 0] = 0
            dW2 = h1.T @ dz; db2 = dz.sum(0)
            dh1 = dz @ ae.W2.T; dh1[h1 <= 0] = 0
            dW1 = Xb.T @ dh1; db1 = dh1.sum(0)
            grads = [dW1, db1, dW2, db2, dW3, db3, dW4, db4]
            t += 1
            for i, (p_, g_) in enumerate(zip(params, grads)):
                m[i] = b1 * m[i] + (1 - b1) * g_
                v[i] = b2 * v[i] + (1 - b2) * (g_ ** 2)
                p_ -= lr * (m[i] / (1 - b1 ** t)) / (np.sqrt(v[i] / (1 - b2 ** t)) + eps)
        losses.append(tot / max(1, n // batch))
        if verbose:
            print(f"  ae epoch {ep + 1} mse {losses[-1]:.6f}")
    return ae, losses
