"""Summaries of an xp directory created by launcher.sh (calls summarize_res.py for each result column).

    python summarize_allres.py $WORK/rl_eda/xp/<nom_xps>            # or ../xp/<nom_xps> after a --local run

For each problem (division by type_problem / dim / type_instance) and each column of curve.csv listed in COL_NAMES,
the jobs that differ only by their seed are grouped (one curve per configuration, mean +- std over the seeds of the
per-job statistic), and written in <xp dir>/summaries/curve/...:
    col_<c>/group_<i>_jobs_<...>.csv   per-group curves (mean, var, min, max, count over the jobs at each step)
    col_<c>/all_groups.csv             all groups side by side
    col_<c>/final_table.csv            last step of each group, sorted (NK: higher is better, QUBO: lower is better)
    col_<c>/mean_curves*.pdf           curves (raw, rolling mean +- std, splines); copies in summaries/recent_curves/
Legend: values of LEGEND_BASED_ON in configs.csv. Edit the constants below, or call summarize_res.py directly.
"""
import argparse
import csv
import os
import subprocess
import sys

RES_FILES = ["curve"]               # result files of each job (results/<array id>_<config>/curve.csv)
COL_NAMES = "mean;median;dist_mean;dist_std"   # columns of curve.csv to summarize (also: std, min, max, q10, q25, q75, q90, inst_<i>)
STEP_NAME = "evals"
GROUP_STATS = "config;seed"         # aggregated keys: one group = jobs differing only by these keys
DIVIDE_STATS = "type_problem;dim;type_instance"   # one summary directory per value of these keys (if in configs.csv)
# keys of configs.csv shown in the legends (only those present in configs.csv are used)
LEGEND_BASED_ON = ["gen_order", "train_order", "adv", "surrogate", "kl", "share_params", "train_hidden", "beta",
                   "nb_train", "learning_rate", "lambda_", "nh", "activation", "numberHiddenLayersG", "type_strategy"]
EXCLUDE_FROM_CURVES = None          # e.g. "[adv=old;kl=full_cross],[seed=2]"

p = argparse.ArgumentParser()
p.add_argument("dir", help="xp directory (containing configs.csv and results/)")
p.add_argument("--col-names", default=COL_NAMES)
p.add_argument("--sort-final", default="auto", choices=["auto", "desc", "asc", "none"],
               help="auto: from the score direction of each problem (NK: desc, QUBO: asc)")
args = p.parse_args()

with open(os.path.join(args.dir, "configs.csv"), newline="") as f:
    rows = list(csv.DictReader(f))
keys = rows[0].keys() if rows else []

divide = ";".join(k for k in DIVIDE_STATS.split(";") if k in keys) or None
legend = ";".join(k for k in LEGEND_BASED_ON if k in keys) or None

script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "summarize_res.py")
for res in RES_FILES:
    print("summarize res from", args.dir, "for", res)
    cmd = [sys.executable, script, "--dir", args.dir, "--resfile", res, "--col-names", args.col_names,
           "--step-name", STEP_NAME, "--group-stats", GROUP_STATS, "--xlabel", "evaluations",
           "--sort-final", args.sort_final]
    if divide is not None:
        cmd += ["--divide-stats", divide]
    if legend is not None:
        cmd += ["--legend-based-on", legend]
    if EXCLUDE_FROM_CURVES is not None:
        cmd += ["--exclude-from-curves", EXCLUDE_FROM_CURVES]
    subprocess.run(cmd)
