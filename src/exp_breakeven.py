import csv
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data_gen import make_data
from scalers import Standardizer, Whitener
from gd import Problem, gradient_descent, solve_optimum


SEEDS = list(range(10))
N = 5000
DIMS = [10, 25, 50, 100, 200]
SCALE_RATIO = 100
RHO = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
TAG = f"rho{RHO:g}"
LAM = 0.01
MAX_ITER = 20000


def run():
    rows = []
    for d in DIMS:
        for seed in SEEDS:
            X, y, _ = make_data(
                n=N, d=d, scale_ratio=SCALE_RATIO, rho=RHO,
                task="linear", offset=5.0, seed=seed,
            )
            for S in (Standardizer, Whitener):
                t0 = time.perf_counter()
                sc = S()
                Xs = sc.fit_transform(X)
                t_scale = time.perf_counter() - t0

                prob = Problem(Xs, y, "linear", lam=LAM, P=sc.penalty_matrix())
                _, f_star = solve_optimum(prob)

                t0 = time.perf_counter()
                res = gradient_descent(prob, f_star=f_star, max_iter=MAX_ITER)
                t_gd = time.perf_counter() - t0

                rows.append({
                    "n": N,
                    "d": d,
                    "seed": seed,
                    "scaler": sc.name,
                    "iterations": res["n_iter"],
                    "converged": res["converged"],
                    "t_scale": t_scale,
                    "t_gd": t_gd,
                    "t_total": t_scale + t_gd,
                })
        print(f"d = {d} done")

    os.makedirs("results", exist_ok=True)
    with open(f"results/e4_breakeven_{TAG}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved results/e4_breakeven_{TAG}.csv")
    return pd.DataFrame(rows)


def summarize(df):
    med = df.groupby(["d", "scaler"])[["iterations", "t_scale", "t_gd", "t_total"]].median()
    out = []
    for d in DIMS:
        s = med.loc[(d, "standardize")]
        w = med.loc[(d, "whiten")]
        out.append({
            "d": d,
            "iters_standardize": s.iterations,
            "iters_whiten": w.iterations,
            "iterations_saved": s.iterations - w.iterations,
            "predicted_threshold": d / 4 + d ** 2 / (4 * N),
            "t_total_standardize": s.t_total,
            "t_total_whiten": w.t_total,
            "whiten_faster": bool(w.t_total < s.t_total),
        })
    out = pd.DataFrame(out)
    out.to_csv(f"results/e4_breakeven_{TAG}_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(out.round(4).to_string(index=False))
    print(f"saved results/e4_breakeven_{TAG}_summary.csv")
    return out


def plot(summary):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    ax = axes[0]
    ax.plot(summary.d, summary.iterations_saved, "o-", color="#2ca02c",
            label="iterations saved by whitening")
    ax.plot(summary.d, summary.predicted_threshold, "k--",
            label="predicted break-even  d/4 + d^2/(4n)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("number of features d")
    ax.set_ylabel("iterations")
    ax.set_title(f"Iterations saved vs break-even threshold (n = {N}, correlation {RHO:g})", fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    ax = axes[1]
    ax.plot(summary.d, summary.t_total_standardize, "o-", color="#1f77b4",
            label="standardize")
    ax.plot(summary.d, summary.t_total_whiten, "o-", color="#2ca02c", label="whiten")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("number of features d")
    ax.set_ylabel("total time (seconds, median over 10 seeds)")
    ax.set_title("Scaling time plus gradient descent time", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(f"results/e4_breakeven_{TAG}.png", dpi=200)
    plt.close(fig)
    print(f"saved results/e4_breakeven_{TAG}.png")


if __name__ == "__main__":
    data = run()
    plot(summarize(data))
