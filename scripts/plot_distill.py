"""Curves of an xp directory of launcher.sh for the order distillation: one row per combination of the --rows keys
(default surrogate, kl), one curve per value of --vary (default distill_gamma), and one column per metric of curve.csv:
best-so-far score, Hamming distance to the best solution, and the diagnostics order_kl / ctx_tv (when logged).

    python scripts/plot_distill.py $WORK/rl_eda/xp/distill
    python scripts/plot_distill.py <xp dir> --vary distill_M --fix distill_gamma=1
    python scripts/plot_distill.py <xp dir> --rows surrogate kl gen_order --metrics mean order_kl

--vary KEY    key giving one curve per value (default distill_gamma)
--rows KEYS   keys giving one row per value combination (default surrogate kl)
--fix K=V     fixed values (filter on the resolved config of the jobs)
--metrics     columns of curve.csv to plot (default mean dist_mean order_kl ctx_tv; missing / empty ones are skipped)

Curves: values of curve.csv, i.e. means over the I x R runs of the job (band = +- one standard deviation over the runs
for the score). Jobs with the same (rows, vary) values (e.g. several seeds) are averaged at each step.
Outputs in <xp dir>/summaries/distill/: distill_curves.png and distill_final.csv (last point of every curve).
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

LABELS = {"mean": "best-so-far score", "median": "best-so-far score (median)",
          "dist_mean": "Hamming distance to best", "order_kl": "order_kl (nats / sequence)", "ctx_tv": "ctx_tv"}


def parse_value(v):
    try:
        return yaml.safe_load(v)
    except yaml.YAMLError:
        return v


def same(a, b):
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return str(a) == str(b)


def load_jobs(xp_dir):
    jobs = []
    for d in sorted(glob.glob(os.path.join(xp_dir, "results", "*"))):
        conf, curve = os.path.join(d, "setter_conf.yaml"), os.path.join(d, "curve.csv")
        if not (os.path.isfile(conf) and os.path.isfile(curve)):
            continue
        cv = pd.read_csv(curve)
        if cv.empty:
            continue
        jobs.append((yaml.safe_load(open(conf)), cv))
    return jobs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("xp_dir")
    ap.add_argument("--vary", default="distill_gamma")
    ap.add_argument("--rows", nargs="+", default=["surrogate", "kl"])
    ap.add_argument("--fix", nargs="*", default=[])
    ap.add_argument("--metrics", nargs="+", default=["mean", "dist_mean", "order_kl", "ctx_tv"])
    ap.add_argument("--out", default=None, help="output dir (default <xp dir>/summaries/distill)")
    ap.add_argument("--ext", default="png")
    args = ap.parse_args()

    fix = dict(kv.split("=", 1) for kv in args.fix)
    jobs = [(c, cv) for c, cv in load_jobs(args.xp_dir)
            if all(k in c and same(c[k], parse_value(v)) for k, v in fix.items())]
    if not jobs:
        raise SystemExit(f"no job with a curve.csv in {args.xp_dir}/results matching {fix}")
    for k in args.rows + [args.vary]:
        if k not in jobs[0][0]:
            raise SystemExit(f"unknown key {k} (not in setter_conf.yaml)")

    ## group the jobs by (row, vary) and average their curves at each step (e.g. over seeds)
    groups = {}
    for c, cv in jobs:
        row = tuple(c[k] for k in args.rows)
        groups.setdefault((row, c[args.vary]), []).append(cv)
    curves = {key: pd.concat(cvs).groupby("evals", as_index=False).mean(numeric_only=True) for key, cvs in groups.items()}

    metrics = [m for m in args.metrics if any(m in cv and cv[m].notna().any() for cv in curves.values())]
    rows = sorted({r for r, _ in curves}, key=str)
    values = sorted({v for _, v in curves}, key=lambda v: (not isinstance(v, (int, float)), v if isinstance(v, (int, float)) else str(v)))
    colors = dict(zip(values, plt.get_cmap("viridis" if len(values) > 6 else "tab10")(
        [i / max(1, len(values) - 1) for i in range(len(values))] if len(values) > 6 else range(len(values)))))

    fig, axes = plt.subplots(len(rows), len(metrics), figsize=(4.3 * len(metrics), 3.3 * len(rows)),
                             sharex=True, squeeze=False)
    final = []
    for i, row in enumerate(rows):
        for v in values:
            cv = curves.get((row, v))
            if cv is None:
                continue
            for j, m in enumerate(metrics):
                a = axes[i, j]
                if m not in cv or cv[m].isna().all():
                    continue
                a.plot(cv.evals, cv[m], color=colors[v], lw=1.8, label=f"{args.vary}={v}")
                if m in ("mean", "median") and "std" in cv:
                    a.fill_between(cv.evals, cv[m] - cv["std"], cv[m] + cv["std"], color=colors[v], alpha=.12)
            last = cv.iloc[-1]
            final.append({**dict(zip(args.rows, row)), args.vary: v, "n_jobs": len(groups[(row, v)]),
                          "evals": last.evals, **{m: last[m] for m in metrics if m in cv}})
        axes[i, 0].set_ylabel(" / ".join(map(str, row)), fontsize=10, fontweight="bold")
    for j, m in enumerate(metrics):
        axes[0, j].set_title(LABELS.get(m, m))
        if m == "order_kl":
            for a in axes[:, j]:
                a.set_yscale("symlog", linthresh=0.1)
    for a in axes[-1]:
        a.set_xlabel("evaluations")
    for a in axes.flat:
        a.grid(alpha=.3)
        a.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(fontsize=8)
    fixed = ", ".join(f"{k}={v}" for k, v in fix.items())
    fig.suptitle(f"{os.path.basename(os.path.abspath(args.xp_dir))}: one curve per {args.vary}"
                 + (f" ({fixed})" if fixed else ""), y=1.0)
    fig.tight_layout()

    out = args.out or os.path.join(args.xp_dir, "summaries", "distill")
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, f"distill_curves.{args.ext}"), dpi=110, bbox_inches="tight")
    pd.DataFrame(final).to_csv(os.path.join(out, "distill_final.csv"), index=False)
    print(f"distill_curves.{args.ext} and distill_final.csv in {out}")


if __name__ == "__main__":
    main()
