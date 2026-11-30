import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data_gen import make_data
from scalers import ALL_SCALERS
from gd import Problem, gradient_descent, solve_optimum


SEEDS = list(range(10))
TASK = "linear"
N = 2000
D = 10
SCALE_RATIO = 100
RHO = 0.5
LAM = 0.01
MAX_ITER = 5000
LRS = np.logspace(-6, 1, 29)

COLORS = {
    "none": "#7f7f7f",
    "min-max": "#d62728",
    "standardize": "#1f77b4",
    "whiten": "#2ca02c",
    "pca-whiten": "#ff7f0e",
}


def run():
    rows = []
    for seed in SEEDS:
        X, y, _ = make_data(
            n=N, d=D, scale_ratio=SCALE_RATIO, rho=RHO,
            task=TASK, offset=5.0, seed=seed,
        )
        for S in ALL_SCALERS:
            sc = S()
            Xs = sc.fit_transform(X)
            prob = Problem(Xs, y, TASK, lam=LAM, P=sc.penalty_matrix())
            _, f_star = solve_optimum(prob)
            L = prob.smoothness()
            for lr in LRS:
                res = gradient_descent(prob, lr=lr, f_star=f_star, max_iter=MAX_ITER)
                rows.append({
                    "seed": seed,
                    "scaler": sc.name,
                    "lr": lr,
                    "lr_times_L": lr * L,
                    "iterations": res["n_iter"],
                    "converged": res["converged"],
                })
        print(f"seed {seed} done")

    os.makedirs("results", exist_ok=True)
    with open("results/e3_seeds.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print("saved results/e3_seeds.csv")
    return pd.DataFrame(rows)


def summarize(df):
    print(f"\n{'scaler':12s} {'largest lr*L that converged in all seeds':>42s} "
          f"{'fewest steps (median)':>22s}")
    summary_rows = []
    for name in COLORS:
        g = df[df.scaler == name]
        by_lr = g.groupby("lr").agg(
            lrL=("lr_times_L", "median"),
            conv=("converged", "sum"),
            steps=("iterations", "median"),
        ).reset_index()
        all_ok = by_lr[by_lr.conv == len(SEEDS)]
        if all_ok.empty:
            print(f"{name:12s} {'never converged in all seeds':>42s}")
            summary_rows.append({"scaler": name, "max_lr_times_L_all_seeds": np.nan,
                                 "min_median_steps": np.nan})
            continue
        best = all_ok.loc[all_ok.steps.idxmin()]
        print(f"{name:12s} {all_ok.lrL.max():42.2f} {best.steps:22.0f}")
        summary_rows.append({"scaler": name, "max_lr_times_L_all_seeds": all_ok.lrL.max(),
                             "min_median_steps": best.steps})
    pd.DataFrame(summary_rows).to_csv("results/e3_seeds_summary.csv", index=False)
    print("saved results/e3_seeds_summary.csv")


def plot(df):
    fig, ax = plt.subplots(figsize=(7, 4.4))
    for name, color in COLORS.items():
        g = df[(df.scaler == name) & df.converged]
        if g.empty:
            continue
        by_lr = g.groupby("lr").agg(
            lrL=("lr_times_L", "median"),
            steps=("iterations", "median"),
            q25=("iterations", lambda s: s.quantile(0.25)),
            q75=("iterations", lambda s: s.quantile(0.75)),
            n=("seed", "count"),
        ).reset_index()
        by_lr = by_lr[by_lr.n >= 5]
        style = "--" if name == "pca-whiten" else "-"
        ax.plot(by_lr.lrL, by_lr.steps, style, color=color, marker="o", markersize=3,
                label=name)
        ax.fill_between(by_lr.lrL, by_lr.q25, by_lr.q75, color=color, alpha=0.15,
                        linewidth=0)
    ax.axvline(2, color="black", linestyle=":", linewidth=1)
    ax.text(2.05, ax.get_ylim()[1] * 0.5, "limit 2/L", fontsize=8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("learning rate times L (L = largest Hessian eigenvalue)")
    ax.set_ylabel("steps to converge")
    ax.set_title("E3: learning-rate sensitivity (median over 10 seeds, converged runs only)",
                 fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig("results/e3_seeds.png", dpi=200)
    plt.close(fig)
    print("saved results/e3_seeds.png")


if __name__ == "__main__":
    data = run()
    summarize(data)
    plot(data)
