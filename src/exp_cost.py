import time
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from data_gen import make_data
from scalers import ALL_SCALERS

rows = []
for n in [1000, 10000, 100000]:
    for d in [10, 50, 200]:
        X, _, _ = make_data(n=n, d=d, scale_ratio=100, rho=0.5, seed=0)
        for S in ALL_SCALERS:
            times = []
            for _ in range(5):
                t0 = time.perf_counter(); S().fit_transform(X)
                times.append(time.perf_counter() - t0)
            rows.append(dict(n=n, d=d, scaler=S.name, seconds=float(np.median(times))))
            print(rows[-1])

df = pd.DataFrame(rows)
df.to_csv("../results/e4_scaling_time.csv", index=False)

fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
for ax, n in zip(axes, [1000, 10000, 100000]):
    for name, g in df[df.n == n].groupby("scaler"):
        ax.plot(g.d, g.seconds, marker="o", label=name)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_title(f"n = {n}")
    ax.set_xlabel("d (features)")
axes[0].set_ylabel("seconds"); axes[0].legend()
plt.tight_layout(); plt.savefig("../results/e4_scaling_time.png", dpi=150)
