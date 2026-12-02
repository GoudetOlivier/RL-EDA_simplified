"""Generate the command lines of the variant comparison experiments.

Usage (from the repository root):
    python scripts/make_grid.py --stage core --out runs_core.sh
    python scripts/make_grid.py --stage full --problems "NK 256 4" "QUBO 128 0" --out runs_full.sh

Each line of the output script is one call to main_rl_eda.py (10 instances x 10 restarts by default, run in parallel
on the GPU). A CSV manifest with the configuration of each line is written next to the script.

Stages:
    orders     4 order configurations x {original variant, corrected variant}
    adv        (sigma, sigma) x surrogate {ratio_train, log} x advantages {old, ties, ties_pos}
    sur_kl     {(sigma, sigma), (delta, sigma)} x surrogate {ratio_gen, ratio_train, log} x 6 KL variants, tie-averaged advantages
    core       union of orders, adv and sur_kl restricted to (sigma, sigma)
    full       every distinct combination (configurations that coincide when sigma_T = sigma_G are counted once)

When the training order equals the generation order (train_order = delta), ratio_gen = ratio_train and the three
KL variants of each family coincide; only the cheapest canonical version is kept (ratio_gen, full_cross, k1_cross).
"""
import argparse
import csv
import itertools
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eda_strategies.RL_EDA import GEN_ORDERS, TRAIN_ORDERS, ADVANTAGES, SURROGATES, KLS  # noqa: E402

ORIGINAL = dict(adv="old", surrogate="ratio_gen", kl="full_cross")
CORRECTED = dict(adv="ties", surrogate="ratio_train", kl="k1_cross")
ORDER_CONFIGS = [("delta", "delta"), ("sigma", "delta"), ("delta", "sigma"), ("sigma", "sigma")]


def canonical(cfg):
    """Map configurations that are equivalent when sigma_T = sigma_G to a single representative."""
    cfg = dict(cfg)
    if cfg["train_order"] == "delta":
        if cfg["surrogate"] == "ratio_train":
            cfg["surrogate"] = "ratio_gen"
        if cfg["kl"].startswith("full"):
            cfg["kl"] = "full_cross"
        if cfg["kl"].startswith("k1"):
            cfg["kl"] = "k1_cross"
    return cfg


def stage_configs(stage):
    cfgs = []
    if stage in ("orders", "core"):
        for g, t in ORDER_CONFIGS:
            for variant in (ORIGINAL, CORRECTED):
                cfgs.append(dict(gen_order=g, train_order=t, **variant))
    if stage in ("adv", "core"):
        for su, a in itertools.product(("ratio_train", "log"), ADVANTAGES):
            cfgs.append(dict(gen_order="sigma", train_order="sigma", adv=a, surrogate=su, kl="k1_cross"))
    if stage in ("sur_kl", "core"):
        orders = [("sigma", "sigma")] if stage == "core" else [("sigma", "sigma"), ("delta", "sigma")]
        for (g, t), su, kl in itertools.product(orders, SURROGATES, KLS):
            cfgs.append(dict(gen_order=g, train_order=t, adv="ties", surrogate=su, kl=kl))
    if stage == "full":
        for g, t, a, su, kl in itertools.product(GEN_ORDERS, TRAIN_ORDERS, ADVANTAGES, SURROGATES, KLS):
            cfgs.append(dict(gen_order=g, train_order=t, adv=a, surrogate=su, kl=kl))

    # canonicalize and deduplicate while keeping the order
    seen, out = set(), []
    for c in map(canonical, cfgs):
        key = tuple(sorted(c.items()))
        if key not in seen:
            seen.add(key)
            out.append(c)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", default="core", choices=["orders", "adv", "sur_kl", "core", "full"])
    parser.add_argument("--problems", nargs="+", default=["NK 256 4"],
                        help='problems as "TYPE DIM TYPE_INSTANCE", e.g. "NK 256 4" "QUBO 128 0" "NK3 128 2"')
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--extra", default="", help="extra arguments passed to main_rl_eda.py (e.g. '--beta 1 --nb_train 50')")
    parser.add_argument("--tag", default="", help="tag added to the result file names")
    parser.add_argument("--out", default="runs.sh")
    args = parser.parse_args()

    cfgs = stage_configs(args.stage)
    lines, rows = [], []
    for pb, cfg, seed in itertools.product(args.problems, cfgs, args.seeds):
        cmd = ("python main_rl_eda.py %s --device %s --seed %d --gen_order %s --train_order %s --adv %s "
               "--surrogate %s --kl %s" % (pb, args.device, seed, cfg["gen_order"], cfg["train_order"],
                                           cfg["adv"], cfg["surrogate"], cfg["kl"]))
        if args.tag:
            cmd += " --tag %s" % args.tag
        if args.extra:
            cmd += " " + args.extra
        lines.append(cmd)
        rows.append(dict(problem=pb, seed=seed, **cfg))

    with open(args.out, "w") as f:
        f.write("#!/bin/bash\n# %d runs (stage %s)\n" % (len(lines), args.stage))
        f.write("\n".join(lines) + "\n")
    os.chmod(args.out, 0o755)
    manifest = os.path.splitext(args.out)[0] + "_manifest.csv"
    with open(manifest, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["problem", "seed", "gen_order", "train_order", "adv", "surrogate", "kl"])
        w.writeheader()
        w.writerows(rows)
    print("%d configurations x %d problems x %d seeds = %d runs -> %s (+ %s)"
          % (len(cfgs), len(args.problems), len(args.seeds), len(lines), args.out, manifest))


if __name__ == "__main__":
    main()
