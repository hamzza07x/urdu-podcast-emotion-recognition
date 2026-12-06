import numpy as np
import sys
sys.path.insert(0, r"D:\p230577\DLP project\phase2\scripts")
from numpy_mlp import NumpyMLP, softmax

rng = np.random.default_rng(0)
n, d, h, c = 12, 5, 7, 4
X = rng.standard_normal((n, d)).astype(np.float64)
y = rng.integers(0, c, n)
T = rng.random((c, c)); T /= T.sum(1, keepdims=True)
cw = rng.random(c) + 0.5

m = NumpyMLP(d, h, c, dropout=0.0, seed=1)
m.W1 = m.W1.astype(np.float64); m.b1 = m.b1.astype(np.float64)
m.W2 = m.W2.astype(np.float64); m.b2 = m.b2.astype(np.float64)

def loss():
    z, _ = m.forward(X, training=False)
    p = softmax(z)
    pn = np.clip(p @ T, 1e-12, None)
    return float(np.mean(-cw[y] * np.log(pn[np.arange(n), y])))

def grads():
    z, hh = m.forward(X, training=False)
    p = softmax(z)
    pn = np.clip(p @ T, 1e-12, None)
    dp = -T[:, y].T / pn[np.arange(n), y][:, None]
    dp = dp * cw[y][:, None]
    dz = p * (dp - np.sum(p * dp, axis=1, keepdims=True)) / n
    dW2 = hh.T @ dz
    dh = dz @ m.W2.T
    dh[hh <= 0] = 0
    dW1 = X.T @ dh
    return dW1, dW2

dW1, dW2 = grads()
eps = 1e-6
err1 = 0.0
for i in range(3):
    for j in range(3):
        old = m.W1[i, j]
        m.W1[i, j] = old + eps; lp = loss()
        m.W1[i, j] = old - eps; lm = loss()
        m.W1[i, j] = old
        num = (lp - lm) / (2 * eps)
        err1 = max(err1, abs(num - dW1[i, j]))
err2 = 0.0
for i in range(3):
    for j in range(3):
        old = m.W2[i, j]
        m.W2[i, j] = old + eps; lp = loss()
        m.W2[i, j] = old - eps; lm = loss()
        m.W2[i, j] = old
        num = (lp - lm) / (2 * eps)
        err2 = max(err2, abs(num - dW2[i, j]))
print("max abs grad error W1:", err1)
print("max abs grad error W2:", err2)
