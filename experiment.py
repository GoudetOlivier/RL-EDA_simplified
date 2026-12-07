"""One experiment = one strategy run on nb_instances_test instances x nb_restarts restarts (all runs in parallel).

Shared by main_rl_eda.py (argparse entry point) and main.py (hydra entry point used by launcher.sh).
"""
import math
import os
import random

import numpy as np
import torch

from eda_strategies.FactoryStrategyEA import FactoryStrategyEA
from environment.qubo import getTensorInstances_QUBO, get_Score_trajectoriesQUBO_cuda
from environment.nk import getTensorInstances_NK, get_Score_trajectoriesNK_cuda

# default values of the parameters (same as the argparse defaults of main_rl_eda.py)
DEFAULTS = dict(
    type_strategy="RL-EDA", seed=0, verbose=False, device="cuda:0", nb_instances_test=10, nb_restarts=10,
    budget=10000, lambda_=10, numberHiddenLayersG=-1, nh=None, activation=None, share_params=True,
    epsilon=0.001, beta=1.0, nb_train=50, learning_rate=0.001, gen_order="sigma", train_order="sigma",
    adv="old", surrogate="ratio_gen", kl="full_cross", train_hidden=True, mu=3, rho=0.1,
    instances_dir="instances", distill_gamma=0.0, distill_M=100, diagnostics=False,
)

# score direction of each problem (scores returned / logged in the natural scale of the problem)
SCORE_DIRECTION = {"NK": "max", "NK3": "max", "QUBO": "min"}


def resolve_architecture(N, dim_variables, share_params, nh, activation, numberHiddenLayersG):
    """Default architecture: 2 x 100 relu (shared parameters) or 1 x 20 Tanh per variable (paper's standard version)."""
    if nh is None:
        nh = 128 if share_params else 20
    if nh == -1:
        nh = N
    if activation is None:
        activation = "relu" if share_params else "Tanh"
    if numberHiddenLayersG == -1:
        L = round(math.log2(N / 64)) + max(dim_variables) - 3
        numberHiddenLayersG =  min(3, max(0, L))

    return nh, activation, numberHiddenLayersG


def run_experiment(type_problem, dim, type_instance, name_file=None, logger=None, log_every=100, **params):
    """Run the experiment and return (scores, resolved), where scores[r] is the best score of run r
    (runs ordered instance by instance: r = instance * nb_restarts + restart; NK: fitness to maximize,
    QUBO: energy to minimize) and resolved holds the architecture parameters actually used."""
    p = dict(DEFAULTS)
    unknown = set(params) - set(p)
    if unknown:
        raise ValueError("unknown parameters: %s" % sorted(unknown))
    p.update(params)

    torch.manual_seed(p["seed"])
    np.random.seed(p["seed"])
    random.seed(p["seed"])

    N = dim
    device = p["device"]
    lambda_ = p["lambda_"]
    inst = p["instances_dir"].rstrip("/") + "/"

    if type_problem == "QUBO":
        tensor_Q_test = getTensorInstances_QUBO(inst + "QUBO/", p["nb_instances_test"], p["nb_restarts"], N,
                                                type_instance, device, "test")
        dim_variables = [2] * N
    elif type_problem in ("NK", "NK3"):
        D = 2 if type_problem == "NK" else 3
        vectorIndex = np.array([D ** (type_instance - i) for i in range(type_instance + 1)], dtype=np.float64)
        vectorIndex_th = torch.tensor(vectorIndex, dtype=torch.float32).to(device)
        sub = "nk/" if type_problem == "NK" else "nk3/"
        tensor_matrix_locus, tensor_matrix_contrib, _ = getTensorInstances_NK(
            inst + sub + str(dim) + "/" + str(type_instance) + "/", p["nb_instances_test"], p["nb_restarts"],
            lambda_, dim, D, type_instance, device)
        dim_variables = [D] * N
    else:
        raise ValueError("unknown type_problem %s (QUBO, NK or NK3)" % type_problem)

    nh, activation, L = resolve_architecture(N, dim_variables, p["share_params"], p["nh"], p["activation"],
                                             p["numberHiddenLayersG"])

    strategy = FactoryStrategyEA().createStrategyEA(
        p["type_strategy"], dim, lambda_, p["mu"], p["rho"], p["beta"], device, L, nh, p["nb_train"],
        p["epsilon"], p["learning_rate"], dim_variables, activation,
        gen_order=p["gen_order"], train_order=p["train_order"], adv=p["adv"], surrogate=p["surrogate"],
        kl=p["kl"], train_hidden=p["train_hidden"], share_params=p["share_params"],
        distill_gamma=p["distill_gamma"], distill_M=p["distill_M"], diagnostics=p["diagnostics"])

    if type_problem == "QUBO":
        scores = get_Score_trajectoriesQUBO_cuda(strategy, N, p["nb_instances_test"], p["nb_restarts"], p["budget"],
                                                 lambda_, tensor_Q_test, device, p["verbose"], name_file,
                                                 logger=logger, log_every=log_every)
    else:
        scores = get_Score_trajectoriesNK_cuda(strategy, N, type_instance, D, p["nb_instances_test"],
                                               p["nb_restarts"], p["budget"], lambda_, vectorIndex_th,
                                               tensor_matrix_locus, tensor_matrix_contrib, device, p["verbose"],
                                               name_file, logger=logger, log_every=log_every)

    resolved = dict(nh=nh, activation=activation, numberHiddenLayersG=L)
    return scores, resolved
