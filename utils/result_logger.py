"""Result files of one job (one hydra run), readable by summarize_res.py.

<savedir>/curve.csv         one row every `log_every` evaluations (and at the end of the budget):
                            evals, time_s, mean, std, median, min, max, q10, q25, q75, q90, dist_mean, dist_std,
                            inst_0, ..., inst_{I-1}
                            mean ... q90: statistics of the best-so-far score over the I x R runs (I instances x R
                            restarts); inst_i = mean over the R restarts of instance i;
                            dist_mean / dist_std: mean / standard deviation, over the lambda individuals of the current
                            population, of their Hamming distance to the best solution found so far in the run,
                            averaged over the I x R runs (Fig. 2b of the paper);
                            order_kl / ctx_tv (only with diagnostics=true, else empty), means over the runs of:
                            order_kl = k1 estimate, on lambda samples x ~ pi_theta(.|sigma_1), of
                            KL(pi_theta(.|sigma_1) || pi_theta(.|sigma_2)) in nats per sequence (two random orders;
                            0 for an order-invariant model), ctx_tv = mean total variation between the conditionals
                            pi_theta(.|sigma_1 ctx) and pi_theta(.|sigma_2 ctx) of each variable (0 for independent variables).
<savedir>/final_scores.csv  best score of each run at the end: instance, restart, score
<savedir>/summary.yaml      final statistics, runtime, score direction, architecture actually used

Scores are in the natural scale of the problem: NK / NK3 fitness (to maximize), QUBO energy x^T Q x (to minimize).
"""
import csv
import os
import time

import numpy as np
import yaml

STAT_COLS = ["mean", "std", "median", "min", "max", "q10", "q25", "q75", "q90"]


def _stats(x):
    q10, q25, q50, q75, q90 = np.percentile(x, [10, 25, 50, 75, 90])
    return dict(mean=np.mean(x), std=np.std(x), median=q50, min=np.min(x), max=np.max(x),
                q10=q10, q25=q25, q75=q75, q90=q90)


class CurveLogger:

    def __init__(self, savedir, nb_instances, nb_restarts, direction, curve_file="curve.csv"):
        os.makedirs(savedir, exist_ok=True)
        self.savedir = savedir
        self.nb_instances = nb_instances
        self.nb_restarts = nb_restarts
        self.direction = direction
        self.path = os.path.join(savedir, curve_file)
        self.t0 = time.time()
        self.header = ["evals", "time_s"] + STAT_COLS + ["dist_mean", "dist_std", "order_kl", "ctx_tv"] \
            + ["inst_%d" % i for i in range(nb_instances)]
        with open(self.path, "w", newline="") as f:
            csv.writer(f).writerow(self.header)

    def __call__(self, evals, scores, dist=None, diag=None):
        scores = np.asarray(scores, dtype=np.float64).reshape(self.nb_instances, self.nb_restarts)
        s = _stats(scores.ravel())
        if dist is None:
            d = ["", ""]
        else:   # dist: (runs, lambda)
            dist = np.asarray(dist, dtype=np.float64)
            d = ["%.6g" % dist.mean(axis=1).mean(), "%.6g" % dist.std(axis=1).mean()]
        if diag is None:
            d += ["", ""]
        else:
            d += ["%.6g" % np.mean(diag["order_kl"]), "%.6g" % np.mean(diag["ctx_tv"])]
        row = [int(evals), round(time.time() - self.t0, 3)] + ["%.8g" % s[c] for c in STAT_COLS] + d \
            + ["%.8g" % v for v in scores.mean(axis=1)]
        with open(self.path, "a", newline="") as f:  # one write per row: partial curves survive a time-out
            csv.writer(f).writerow(row)

    def close(self, scores, extra=None):
        scores = np.asarray(scores, dtype=np.float64).reshape(self.nb_instances, self.nb_restarts)
        with open(os.path.join(self.savedir, "final_scores.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["instance", "restart", "score"])
            for i in range(self.nb_instances):
                for r in range(self.nb_restarts):
                    w.writerow([i, r, "%.8g" % scores[i, r]])
        summary = {k: float(v) for k, v in _stats(scores.ravel()).items()}
        summary.update(direction=self.direction, runtime_s=round(time.time() - self.t0, 3),
                       nb_instances=self.nb_instances, nb_restarts=self.nb_restarts,
                       instance_means=[float(v) for v in scores.mean(axis=1)])
        if extra:
            summary.update(extra)
        with open(os.path.join(self.savedir, "summary.yaml"), "w") as f:
            yaml.safe_dump(summary, f, sort_keys=False)
        return summary
