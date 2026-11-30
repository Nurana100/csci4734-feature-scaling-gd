import csv
import os

import numpy as np
import pandas as pd

from data_gen import make_data
from scalers import ALL_SCALERS
from gd import Problem, gradient_descent, solve_optimum


SEEDS = list(range(10))
N_TRAIN = 2000
N_TEST = 1000
D = 10
LAM = 0.01
MAX_ITER = 20000
SETTINGS = [(100, 0.5), (100, 0.99)]


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))


def test_metrics(w, X_test, y_test, task):
    z = np.hstack([X_test, np.ones((X_test.shape[0], 1))]) @ w
    if task == "linear":
        return {"test_loss": float(np.mean((z - y_test) ** 2)), "test_accuracy": np.nan}
    loss = float(np.mean(np.logaddexp(0, z) - y_test * z))
    acc = float(np.mean((sigmoid(z) > 0.5) == (y_test > 0.5)))
    return {"test_loss": loss, "test_accuracy": acc}


def run():
    rows = []
    for task in ["linear", "logistic"]:
        for scale_ratio, rho in SETTINGS:
            for seed in SEEDS:
                X, y, _ = make_data(
                    n=N_TRAIN + N_TEST, d=D, scale_ratio=scale_ratio, rho=rho,
                    task=task, offset=5.0, seed=seed,
                )
                X_train, y_train = X[:N_TRAIN], y[:N_TRAIN]
                X_test, y_test = X[N_TRAIN:], y[N_TRAIN:]
                for S in ALL_SCALERS:
                    sc = S()
                    Xtr = sc.fit_transform(X_train)
                    Xte = sc.transform(X_test)
                    prob = Problem(Xtr, y_train, task, lam=LAM, P=sc.penalty_matrix())
                    w_star, f_star = solve_optimum(prob)
                    res = gradient_descent(prob, f_star=f_star, max_iter=MAX_ITER)
                    final = test_metrics(res["w"], Xte, y_test, task)
                    optimum = test_metrics(w_star, Xte, y_test, task)
                    rows.append({
                        "task": task,
                        "scale_ratio": scale_ratio,
                        "rho": rho,
                        "seed": seed,
                        "scaler": sc.name,
                        "iterations": res["n_iter"],
                        "converged": res["converged"],
                        "test_loss": final["test_loss"],
                        "test_loss_at_optimum": optimum["test_loss"],
                        "test_accuracy": final["test_accuracy"],
                        "test_accuracy_at_optimum": optimum["test_accuracy"],
                    })
            print(f"{task} scale_ratio={scale_ratio} rho={rho} done")

    os.makedirs("results", exist_ok=True)
    with open("results/e6_test_performance.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print("saved results/e6_test_performance.csv")
    return pd.DataFrame(rows)


def summarize(df):
    df = df.copy()
    df["loss_gap"] = df.test_loss - df.test_loss_at_optimum
    out = df.groupby(["task", "scale_ratio", "rho", "scaler"]).agg(
        converged_runs=("converged", "sum"),
        test_loss_median=("test_loss", "median"),
        test_loss_at_optimum_median=("test_loss_at_optimum", "median"),
        loss_gap_median=("loss_gap", "median"),
        test_accuracy_median=("test_accuracy", "median"),
    ).reset_index()
    out.to_csv("results/e6_test_performance_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(out.round(4).to_string(index=False))
    print("saved results/e6_test_performance_summary.csv")


if __name__ == "__main__":
    summarize(run())
