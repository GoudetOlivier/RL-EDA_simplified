"""Quick CPU checks of the RL-EDA variant options.

Run from the repository root:  python -m tests.test_variants
"""
import itertools
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eda_strategies.RL_EDA import RL_EDA, GEN_ORDERS, TRAIN_ORDERS, ADVANTAGES, SURROGATES, KLS
from environment.nk import getTensorInstances_NK, get_Score_trajectoriesNK_cuda

DEVICE = "cpu"


def make_strategy(N=8, lambda_=6, **kw):
    s = RL_EDA(N, lambda_, 1.0, DEVICE, 0, 16, 2, 0.001, 0.001, [2] * N, "relu", **kw)
    s.reset_learned_parameters(3)
    return s


def test_advantages():
    s = make_strategy(lambda_=6, adv="ties")
    U = torch.tensor(np.linspace(-1, 1, 6))
    # one run without ties, one run with ties (positions 1-3 tied, 4-5 tied), one run fully tied
    scores = torch.tensor([[0., 1., 2., 3., 4., 5.],
                           [0., 1., 1., 1., 4., 4.],
                           [2., 2., 2., 2., 2., 2.]])
    a = s.compute_advantages(scores)
    assert torch.allclose(a[0], U)
    assert torch.allclose(a[1, 1:4], U[1:4].mean().expand(3))
    assert torch.allclose(a[1, 4:6], U[4:6].mean().expand(2))
    assert torch.allclose(a[2], torch.zeros(6, dtype=a.dtype), atol=1e-12)
    assert torch.allclose(a.sum(1), U.sum().expand(3).to(a.dtype), atol=1e-12)  # sum independent of ties

    s.adv = "ties_pos"
    a = s.compute_advantages(scores)
    Up = U.clamp(min=0)
    assert (a >= 0).all()
    assert torch.allclose(a[0], Up)
    assert torch.allclose(a[2], Up.mean().expand(6))

    s.adv = "old"
    a = s.compute_advantages(scores)
    assert torch.allclose(a, U.expand(3, 6))
    print("advantages: OK")


def test_identity_order():
    s = make_strategy(N=5, gen_order="delta")
    order, mask = s.get_generation_order()
    assert (order == torch.arange(5)).all()
    # mask[u, v] = 1 iff u is generated before v
    expected = torch.triu(torch.ones(5, 5), diagonal=1)
    assert (mask == expected).all()
    print("identity order: OK")


def test_train_hidden():
    n_params = {}
    for th in (True, False):
        s = RL_EDA(8, 6, 1.0, DEVICE, 1, 16, 2, 0.001, 0.001, [2] * 8, "relu", train_hidden=th)
        s.reset_learned_parameters(3)
        n_params[th] = len(list(s.generator.parameters()))
    # output layer only (weight + bias) vs input + 1 hidden + output layers
    assert n_params[False] == 2 and n_params[True] == 6, n_params
    print("train_hidden: OK", n_params)


def test_generation_training_consistency():
    """The probabilities computed during sequential generation must equal those recomputed in one pass during training
    with the generation masks (both forward paths of the generator), with and without shared parameters."""
    for share in (True, False):
        torch.manual_seed(0)
        s = RL_EDA(8, 6, 1.0, DEVICE, 1, 16, 2, 0.001, 0.001, [3] * 8, "Tanh", share_params=share)
        s.reset_learned_parameters(3)
        with torch.no_grad():
            pop = torch.zeros((3, 6, 8))
            order, dag = s.orderGenerator.get_order()
            mask = dag.long()
            gen_probas = torch.zeros((3, 6, 8, 3))
            for i in range(8):
                v = order[:, :, i]
                dag_input = mask.gather(3, v.unsqueeze(2).unsqueeze(3).repeat(1, 1, 8, 1))
                p = s.generator(pop, dag_input.squeeze(), v)
                gen_probas.scatter_(2, v.unsqueeze(2).unsqueeze(3).repeat(1, 1, 1, 3), p.unsqueeze(2))
                x = torch.distributions.Categorical(p).sample().float()
                pop.scatter_(2, v.unsqueeze(2), x.unsqueeze(2))
            train_probas = s.generator(pop, mask)
        assert torch.allclose(gen_probas, train_probas, atol=1e-5), share
        n = len(list(s.generator.parameters()))
        print("generation/training consistency (share_params=%s, %d parameter tensors): OK" % (share, n))


def test_ratio_train_is_one_at_start():
    """With the same-context ratio, ratios and KLs computed in the training context are 1 / 0 before the first step."""
    torch.manual_seed(0)
    s = make_strategy(N=8, lambda_=6)
    pop = s.sample_solutions().squeeze(3)
    _, train_mask = s.orderGenerator.get_order()
    p_new = s.clip_probas(s.generator(pop, train_mask))
    import copy
    old = copy.deepcopy(s.generator)
    p_old = s.clip_probas(old(pop, train_mask))
    assert torch.allclose(p_new, p_old)
    # whereas the cross-context ratio of the original code is not 1
    p_gen = s.clip_probas(s.generator(pop, s.mask_gen))
    tgt = pop.unsqueeze(3).long()
    r_cross = p_new.gather(3, tgt) / p_gen.gather(3, tgt)
    print("same-context ratio = 1 at start: OK  (cross-context ratio range: %.3f - %.3f)" % (r_cross.min(), r_cross.max()))


def smoke_all_combinations(budget=100, nb_train=2):
    import tempfile
    N, K, D, lambda_ = 32, 2, 2, 10
    tmp = tempfile.NamedTemporaryFile(suffix='.txt', delete=False).name
    nb_instances, nb_restarts = 1, 2
    vectorIndex_th = torch.tensor([D ** (K - i) for i in range(K + 1)], dtype=torch.float32)
    locus, contrib, _ = getTensorInstances_NK("instances/nk/%d/%d/" % (N, K), nb_instances, nb_restarts, lambda_, N, D, K, DEVICE)
    n = 0
    for g, t, a, su, kl, share in itertools.product(GEN_ORDERS, TRAIN_ORDERS, ADVANTAGES, SURROGATES, KLS, (True, False)):
        torch.manual_seed(0)
        s = RL_EDA(N, lambda_, 1.0, DEVICE, 0, 16, nb_train, 0.001, 0.001, [D] * N, "relu",
                   gen_order=g, train_order=t, adv=a, surrogate=su, kl=kl, share_params=share)
        scores = get_Score_trajectoriesNK_cuda(s, N, K, D, nb_instances, nb_restarts, budget, lambda_,
                                               vectorIndex_th, locus, contrib, DEVICE, False, tmp)
        assert all(math.isfinite(float(x)) for x in scores), (g, t, a, su, kl, scores)
        n += 1
    print("smoke test: %d combinations OK" % n)


if __name__ == "__main__":
    test_advantages()
    test_identity_order()
    test_train_hidden()
    test_generation_training_consistency()
    test_ratio_train_is_one_at_start()
    smoke_all_combinations()
