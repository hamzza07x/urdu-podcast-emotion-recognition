import json
import numpy as np

P = r"D:\p230577\DLP project\phase2\results\task4_transitions_human.json"
d = json.load(open(P))
M = np.array([np.array(v, dtype=float) for v in d.values()])
print("genres", len(M))
avg = M.mean(0)
names = ["neutral", "anger", "sadness", "happiness", "surprise", "fear", "disgust"]
print("avg transition to neutral:", {names[i]: round(float(avg[i, 0]), 3) for i in range(7)})
print("range to neutral across genres:", round(float(M[:, :, 0].min()), 3), round(float(M[:, :, 0].max()), 3))
print("avg diagonal:", np.round(np.diag(avg), 3).tolist())
print("strongest avg off-diagonal flows:")
for i in range(7):
    for j in range(7):
        if i != j and avg[i, j] > 0.08:
            print(f"  {names[i]} -> {names[j]}: {avg[i,j]:.3f}")
