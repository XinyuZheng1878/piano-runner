"""Synthetic check: project known 3D hand points with the real session calibration, add pixel noise and outliers,
triangulate back. Asserts median 3D error < 4 mm and that outliers are rejected."""
import json, numpy as np, os, sys
sys.path.insert(0, os.path.dirname(__file__))
import triangulate as T

calib = json.load(open(os.path.join(os.path.dirname(__file__), "../calib/sessions/20261202.json")))
P = T.cam_matrices(calib); rng = np.random.default_rng(0)
n = 40
X = np.zeros((n, 2, 21, 3))
X[..., 0] = rng.uniform(-0.02, 0.12, (n, 2, 21)); X[..., 1] = rng.uniform(-0.5, 0.5, (n, 2, 21)); X[..., 2] = rng.uniform(0.03, 0.12, (n, 2, 21))
kps = {}
for c in P:
    kp = np.zeros((n, 133, 2)); sc = np.ones((n, 133))
    for h, idx in T.HANDS.items():
        for j, q in enumerate(idx):
            for t in range(n):
                kp[t, q] = T.reproj(P[c], X[t, h, j]) + rng.normal(0, 1.5, 2)
    kps[c] = dict(kp=kp, score=sc)
out = rng.random((n, 133)) < 0.1          # 10 % gross outliers in CAM_5
kps["CAM_5"]["kp"][out] += 60
r = T.run(calib, kps, cutoff_hz=14.9)
e = np.linalg.norm(r["Xraw"] - X, axis=-1) * 1000
print("median mm", np.nanmedian(e), "p95 mm", np.nanpercentile(e, 95), "ok", r["ok"].mean())
assert np.nanmedian(e) < 4 and r["ok"].mean() > 0.95
