import os

import mlflow
import pandas as pd


TRACKING_URI = "sqlite:///mlflow.db"
EXPERIMENT_NAME = "feature-scaling-gd"

SUMMARY_CSV = "results/e1_e2_seeds_summary.csv"
ARTIFACTS = [
    "results/e1_seeds.png",
    "results/e2_seeds.png",
    "results/iterations_vs_condition_number.png",
    "results/e1_e2_seeds.csv",
    "results/e1_e2_seeds_summary.csv",
    "results/e3_seeds.csv",
    "results/e3_seeds.png",
    "results/e4_breakeven_rho0.5.csv",
    "results/e4_breakeven_rho0.5.png",
    "results/e4_breakeven_rho0.1.png",
    "results/e4_breakeven_rho0.png",
    "results/e5_table.txt",
    "results/e6_test_performance.csv",
]


def log_setting_runs(summary):
    for _, r in summary.iterrows():
        run_name = f"{r.experiment}-{r.task}-ratio{r.scale_ratio:g}-rho{r.rho:g}-{r.scaler}"
        with mlflow.start_run(run_name=run_name):
            mlflow.log_params({
                "experiment": r.experiment,
                "task": r.task,
                "scale_ratio": r.scale_ratio,
                "rho": r.rho,
                "scaler": r.scaler,
                "n_seeds": int(r.runs),
            })
            mlflow.log_metrics({
                "converged_runs": float(r.converged_runs),
                "iterations_median": float(r.iterations_median),
                "iterations_q25": float(r.iterations_q25),
                "iterations_q75": float(r.iterations_q75),
                "iterations_mean": float(r.iterations_mean),
                "iterations_std": float(r.iterations_std),
                "condition_number_median": float(r.condition_number_median),
            })


def log_artifacts():
    with mlflow.start_run(run_name="result-files"):
        for path in ARTIFACTS:
            if os.path.exists(path):
                mlflow.log_artifact(path)
            else:
                print("skipped (not found):", path)


if __name__ == "__main__":
    summary = pd.read_csv(SUMMARY_CSV)
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)
    log_setting_runs(summary)
    log_artifacts()
    print(f"Logged {len(summary)} runs and the result files.")
    print("View them with:  mlflow ui --backend-store-uri sqlite:///mlflow.db")
