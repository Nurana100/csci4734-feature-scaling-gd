import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data_gen import make_data
from scalers import Standardizer, Whitener
from gd import Problem, gradient_descent, solve_optimum


SEEDS = list(range(10))
N = 2000
D = 10
SCALE_RATIO = 100
LAM = 0.01
MAX_ITER = 20000
RHOS = [0.9, 0.99, 0.999, 0.9999, 0.99999]


def solve(scaler_cls, X, y):
    sc = scaler_cls()
    Xs = sc.fit_transform(X)
    prob = Problem(Xs, y, "linear", lam=LAM, P=sc.penalty_matrix())
    w_star, f_star = solve_optimum(prob)
    res = gradient_descent(prob, f_star=f_star, max_iter=MAX_ITER)
    w_raw = sc.A @ w_star[:-1]
    b_raw = w_star[-1] - sc.mu @ w_raw
    return sc.name, f_star, res, np.append(w_raw, b_raw)


def run():
    rows = []
    for rho in RHOS:
        for seed in SEEDS:
            X, y, _ = make_data(
                n=N, d=D, scale_ratio=SCALE_RATIO, rho=rho,
                task="linear", offset=5.0, seed=seed,
            )
            cond_corr = np.linalg.cond(np.corrcoef(X, rowvar=False))
            cov = np.cov(X, rowvar=False, bias=True)
            kappa_whiten = np.linalg.cond(np.eye(D) + LAM * np.linalg.inv(cov))
            name_s, f_s, res_s, w_s = solve(Standardizer, X, y)
            name_w, f_w, res_w, w_w = solve(Whitener, X, y)
            weight_diff = float(np.max(np.abs(w_s - w_w)))
            f_diff = abs(f_s - f_w) / abs(f_s)
            for name, res in ((name_s, res_s), (name_w, res_w)):
                rows.append({
                    "rho": rho,
                    "seed": seed,
                    "scaler": name,
                    "condition_number_of_correlation_matrix": cond_corr,
                    "iterations": res["n_iter"],
                    "converged": res["converged"],
                    "kappa_whiten_predicted": kappa_whiten,
                    "raw_weight_difference": weight_diff,
                    "relative_f_difference": f_diff,
                })
        print(f"rho = {rho} done")

    os.makedirs("results", exist_ok=True)
    with open("results/e7_robustness.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print("saved results/e7_robustness.csv")
    return pd.DataFrame(rows)


def summarize(df):
    out = []
    for rho in RHOS:
        d = df[df.rho == rho]
        s = d[d.scaler == "standardize"]
        w = d[d.scaler == "whiten"]
        out.append({
            "rho": rho,
            "cond_corr_median": s.condition_number_of_correlation_matrix.median(),
            "iters_standardize": s.iterations.median(),
            "converged_standardize": int(s.converged.sum()),
            "iters_whiten": w.iterations.median(),
            "converged_whiten": int(w.converged.sum()),
            "kappa_whiten_predicted": w.kappa_whiten_predicted.median(),
            "iters_whiten_over_kappa": (w.iterations / w.kappa_whiten_predicted).median(),
            "raw_weight_difference_median": w.raw_weight_difference.median(),
            "relative_f_difference_median": w.relative_f_difference.median(),
        })
    out = pd.DataFrame(out)
    out.to_csv("results/e7_robustness_summary.csv", index=False)
    pd.set_option("display.width", 220)
    print(out.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    print("saved results/e7_robustness_summary.csv")
    return out


def plot(summary):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    x = np.arange(len(summary))
    labels = [str(r) for r in summary.rho]

    ax = axes[0]
    ax.plot(x, summary.iters_standardize, "o-", color="#1f77b4", label="standardize")
    ax.plot(x, summary.iters_whiten, "o-", color="#2ca02c", label="whiten")
    ax.axhline(MAX_ITER, color="black", linestyle=":", linewidth=1)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("feature correlation")
    ax.set_ylabel("steps to converge (median over 10 seeds)")
    ax.set_title("Steps for nearly collinear features", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    ax = axes[1]
    ax.plot(x, summary.raw_weight_difference_median, "o-", color="#d62728")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("feature correlation")
    ax.set_ylabel("largest difference in raw weights")
    ax.set_title("Do whitening and standardization agree?", fontsize=10)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig("results/e7_robustness.png", dpi=200)
    plt.close(fig)
    print("saved results/e7_robustness.png")


if __name__ == "__main__":
    data = run()
    plot(summarize(data))
