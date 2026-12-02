"""Figure 2 of the paper from an xp directory of launcher.sh: best-so-far score and Hamming distance to the best solution,
one curve per order configuration (gen_order, train_order), for each combination of the other variant keys.

    python scripts/plot_fig2.py $WORK/rl_eda/xp/fig2_noshare
    python scripts/plot_fig2.py <xp dir> --fix adv=ties surrogate=ratio_train kl=k1_cross      # a single figure
    python scripts/plot_fig2.py <xp dir> --vary adv --fix gen_order=sigma train_order=sigma surrogate=log kl=k1_cross

--vary KEYS   keys giving one curve per value (default gen_order,train_order)
--fix K=V     fixed values (filter)
--each KEYS   one figure per value combination of these keys (default: the other variant / problem keys that take
              several values in the xp)

Curves: mean over the runs of the job(s) (I instances x R restarts per job) of the best-so-far score, band = +- one
standard deviation over the runs (pooled over the jobs of a curve, e.g. several seeds); Hamming distance: mean over
runs of the mean distance between the individuals of the population and the best-so-far solution, band = +- the
within-population standard deviation (columns dist_mean, dist_std of curve.csv). As in the paper, when
train_order = delta the configurations equal for sigma_T = sigma_G are merged (see scripts/make_grid.py: canonical),
so e.g. (sigma,delta) with surrogate=ratio_train is read from the job run with surrogate=ratio_gen.

Outputs in <xp dir>/summaries/fig2/: one figure per combination (png by default) and fig2_final.csv (last point of
every curve).
"""
import argparse
import glob
import itertools
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_grid import canonical  # noqa: E402

VARIANT_KEYS = ["gen_order", "train_order", "adv", "surrogate", "kl"]
PROBLEM_KEYS = ["type_problem", "dim", "type_instance"]
OTHER_KEYS = ["share_params", "train_hidden", "beta", "nb_train", "learning_rate", "lambda_", "nh", "activation",
              "numberHiddenLayersG", "type_strategy", "budget"]
SYMB = {"sigma": "σ", "delta": "δ"}
# Okabe-Ito (colour-vision safe); same colours as the paper for (s,s) green, (d,s) blue, (s,d) yellow-orange
ORDER_COLORS = {("sigma", "sigma"): "#009E73", ("delta", "sigma"): "#0072B2", ("sigma", "delta"): "#E69F00",
                ("delta", "delta"): "#CC79A7"}
OTHER_COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#56B4E9", "#F0E442", "#000000"]
SCORE_LABEL = {"max": "best-so-far fitness", "min": "best-so-far energy $x^\\top Q x$"}


def load_jobs(xp):
    """One dict per job: the values of its resolved config (setter_conf.yaml), its curve and its score direction."""
    jobs = []
    for curve in sorted(glob.glob(os.path.join(xp, "results", "*", "curve.csv"))):
        d = os.path.dirname(curve)
        if not re.search(r"_(\d+)$", os.path.basename(d)):
            continue
        conf_f, sum_f = os.path.join(d, "setter_conf.yaml"), os.path.join(d, "summary.yaml")
        if not os.path.exists(conf_f):
            continue
        with open(conf_f) as f:
            conf = yaml.safe_load(f)
        direction = "max"
        if os.path.exists(sum_f):
            with open(sum_f) as f:
                direction = (yaml.safe_load(f) or {}).get("direction", "max")
        df = pd.read_csv(curve)
        if df.empty:
            continue
        job = {k: str(conf.get(k)) for k in VARIANT_KEYS + PROBLEM_KEYS + OTHER_KEYS + ["seed"]}
        job.update(curve=df, direction=direction, n_runs=int(conf["nb_instances_test"]) * int(conf["nb_restarts"]),
                   finished=os.path.exists(sum_f), dir=d)
        jobs.append(job)
    return jobs


def aggregate(sel):
    """Pool the runs of several jobs (same number of runs each): mean of means, total std = sqrt(E[std^2] + Var[mean])."""
    dfs = [j["curve"].set_index("evals") for j in sel]
    evals = sorted(set.intersection(*[set(d.index) for d in dfs]))
    if not evals:
        return None
    m = np.stack([d.loc[evals, "mean"].to_numpy(float) for d in dfs])
    s = np.stack([d.loc[evals, "std"].to_numpy(float) for d in dfs])
    out = pd.DataFrame({"evals": evals, "mean": m.mean(0), "std": np.sqrt((s ** 2).mean(0) + m.var(0))})
    if all("dist_mean" in d.columns for d in dfs):
        out["dist_mean"] = np.stack([d.loc[evals, "dist_mean"].to_numpy(float) for d in dfs]).mean(0)
        out["dist_std"] = np.stack([d.loc[evals, "dist_std"].to_numpy(float) for d in dfs]).mean(0)
    return out


def matches(job, desired):
    return all(job.get(k) == v for k, v in desired.items())


def curve_label(vary, values):
    if vary == ["gen_order", "train_order"]:
        return "(%s,%s)" % (SYMB.get(values[0], values[0]), SYMB.get(values[1], values[1]))
    return ", ".join("%s=%s" % (k, v) for k, v in zip(vary, values))


def setup_style():
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 7,
        "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "axes.titlelocation": "left", "xtick.direction": "out", "ytick.direction": "out", "savefig.dpi": 300,
        "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42, "lines.linewidth": 1.5,
    })


def k_fmt(x, _pos):
    return "%gk" % (x / 1000) if x >= 1000 else "%g" % x


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("xp", help="xp directory (containing results/)")
    p.add_argument("--vary", default="gen_order,train_order")
    p.add_argument("--fix", nargs="*", default=[], help="key=value filters")
    p.add_argument("--each", default=None, help="keys giving one figure per value combination")
    p.add_argument("--out", default=None, help="output directory (default <xp>/summaries/fig2)")
    p.add_argument("--format", default="png", choices=["png", "pdf", "svg"])
    args = p.parse_args()

    jobs = load_jobs(args.xp)
    if not jobs:
        sys.exit("no job with results/<..>_<config>/curve.csv and setter_conf.yaml in %s" % args.xp)
    vary = [k for k in args.vary.split(",") if k]
    fixed = dict(kv.split("=", 1) for kv in args.fix)
    # variant keys are matched after canonicalization (below), the other fixed keys filter the jobs here
    jobs = [j for j in jobs if all(j.get(k) == v for k, v in fixed.items() if k not in VARIANT_KEYS)]

    def distinct(keys, pool):
        return sorted({tuple(j[k] for k in keys) for j in pool})

    if args.each is None:
        each = [k for k in VARIANT_KEYS + PROBLEM_KEYS + OTHER_KEYS + ["seed"]
                if k not in vary and k not in fixed and len(distinct([k], jobs)) > 1 and k != "seed"]
    else:
        each = [k for k in args.each.split(",") if k]
    pooled = [k for k in ["seed"] if k not in vary and k not in each and k not in fixed]   # pooled over seeds

    # vary values in a fixed order: orders as in the paper, otherwise sorted
    vary_vals = distinct(vary, jobs)
    if vary == ["gen_order", "train_order"]:
        vary_vals = [v for v in ORDER_COLORS if v in vary_vals] + [v for v in vary_vals if v not in ORDER_COLORS]

    # one figure per combination of `each`, keeping only combinations that are canonical for the sigma_T != sigma_G
    # configurations (the merged ones are read from their canonical job)
    each_vals = distinct(each, jobs)
    out_dir = args.out or os.path.join(args.xp, "summaries", "fig2")
    os.makedirs(out_dir, exist_ok=True)
    setup_style()
    rows, n_fig = [], 0
    for ev in each_vals:
        curves = []
        for vv in vary_vals:
            desired = dict(fixed)
            desired.update(zip(each, ev))
            desired.update(zip(vary, vv))
            if all(k in desired for k in VARIANT_KEYS):
                desired.update(canonical({k: desired[k] for k in VARIANT_KEYS}))
            sel = [j for j in jobs if matches(j, desired)]
            if not sel:
                continue
            agg = aggregate(sel)
            if agg is not None:
                curves.append((vv, sel, agg))
        if not curves:
            continue
        # skip a combination whose curves are all borrowed from other combinations (e.g. surrogate=ratio_train
        # with only train_order=delta curves)
        if not any(all(c[1][0][k] == v for k, v in zip(each, ev)) for c in curves):
            continue

        ref = curves[0][1][0]
        direction = ref["direction"]
        has_dist = all("dist_mean" in c[2].columns for c in curves)
        n_runs = sorted({sum(j["n_runs"] for j in c[1]) for c in curves})
        unfinished = sum(not j["finished"] for c in curves for j in c[1])

        ncols = 2 if has_dist else 1
        fig, axes = plt.subplots(1, ncols, figsize=(7.2 if has_dist else 3.6, 2.8), squeeze=False)
        axes = axes[0]
        for i, (vv, sel, agg) in enumerate(curves):
            color = ORDER_COLORS.get(tuple(vv)) if vary == ["gen_order", "train_order"] else None
            color = color or OTHER_COLORS[i % len(OTHER_COLORS)]
            label = curve_label(vary, vv)
            x = agg["evals"].to_numpy(float)
            ax = axes[0]
            ax.plot(x, agg["mean"], color=color, label=label)
            ax.fill_between(x, agg["mean"] - agg["std"], agg["mean"] + agg["std"], color=color, alpha=0.15, lw=0)
            if has_dist:
                ax = axes[1]
                ax.plot(x, agg["dist_mean"], color=color, label=label)
                ax.fill_between(x, agg["dist_mean"] - agg["dist_std"], agg["dist_mean"] + agg["dist_std"],
                                color=color, alpha=0.15, lw=0)
            last = agg.iloc[-1]
            row = {k: v for k, v in zip(each, ev)}
            row.update({k: v for k, v in fixed.items()})
            row.update({k: v for k, v in zip(vary, vv)})
            row.update(read_from=";".join(os.path.basename(j["dir"]) for j in sel), evals=int(last["evals"]),
                       mean=last["mean"], std=last["std"], n_runs=sum(j["n_runs"] for j in sel))
            if has_dist:
                row.update(dist_mean=last["dist_mean"], dist_std=last["dist_std"])
            rows.append(row)

        axes[0].set_ylabel(SCORE_LABEL.get(direction, "best-so-far score"))
        axes[0].set_title(r"$\bf{a}$  Score", fontweight="normal")
        axes[0].annotate(("↑ higher = better" if direction == "max" else "↓ lower = better"),
                         xy=(0.02, 0.98), xycoords="axes fraction", va="top", fontsize=7, color="0.4")
        if has_dist:
            axes[1].set_ylabel("Hamming distance to best")
            axes[1].set_title(r"$\bf{b}$  Population diversity", fontweight="normal")
            axes[1].set_ylim(bottom=0)
        for ax in axes:
            ax.set_xlabel("evaluations")
            ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(k_fmt))
            ax.margins(x=0.01)
        pb = "%s n=%s, K=%s" % (ref["type_problem"], ref["dim"], ref["type_instance"])
        desc = ", ".join("%s=%s" % (k, v) for k, v in list(zip(each, ev)) + list(fixed.items())
                         if k not in PROBLEM_KEYS)
        sub = "%s%s  |  %s runs per curve (mean ± sd)%s" % (
            pb, ("  |  " + desc) if desc else "", "/".join(map(str, n_runs)),
            ("  |  %d job(s) unfinished" % unfinished) if unfinished else "")
        fig.suptitle(sub, x=0.01, ha="left", fontsize=8, color="0.25")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 4), bbox_to_anchor=(0.5, -0.06))
        fig.tight_layout(rect=(0, 0.06, 1, 0.95))
        name = "fig2_" + ("_".join("%s=%s" % (k, v) for k, v in zip(each, ev)) or "all")
        fig.savefig(os.path.join(out_dir, re.sub(r"[^\w=.,-]", "", name) + "." + args.format))
        plt.close(fig)
        n_fig += 1

    final = pd.DataFrame(rows)
    final.to_csv(os.path.join(out_dir, "fig2_final.csv"), index=False)
    print("%d figure(s) and fig2_final.csv in %s" % (n_fig, out_dir))


if __name__ == "__main__":
    main()
