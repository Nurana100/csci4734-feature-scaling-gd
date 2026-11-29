import time
import pandas as pd
from data_gen import make_data
from scalers import ALL_SCALERS
from gd import Problem, gradient_descent, solve_optimum

rows = []

for n, d in [(2000, 10), (20000, 50), (50000, 200)]:
    X, y, _ = make_data(n=n, d=d, scale_ratio=100, rho=0.5,
                        task="linear", offset=5.0, seed=0)

    for S in ALL_SCALERS:
        t0 = time.perf_counter()
        sc = S()
        Xs = sc.fit_transform(X)
        t_scale = time.perf_counter() - t0

        prob = Problem(Xs, y, "linear", lam=0.01,
                       P=sc.penalty_matrix())
        _, f_star = solve_optimum(prob)

        t0 = time.perf_counter()
        r = gradient_descent(prob, f_star=f_star, max_iter=5000)
        t_gd = time.perf_counter() - t0

        rows.append(dict(n=n, d=d, scaler=sc.name,
                         iters=r["n_iter"],
                         converged=r["converged"],
                         t_scale=t_scale,
                         t_gd=t_gd,
                         t_total=t_scale + t_gd))
        print(rows[-1])

pd.DataFrame(rows).to_csv("../results/e4_total_cost.csv", index=False)

