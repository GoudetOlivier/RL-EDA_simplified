import numpy as np
import argparse
import datetime
import os

from experiment import run_experiment, resolve_architecture, DEFAULTS

import warnings

warnings.filterwarnings("ignore")

if __name__ == '__main__':

    parser = argparse.ArgumentParser(
        description='Black-Box Combinatorial Optimization with Order-Invariant Reinforcement Learning')

    # General arguments
    parser.add_argument('type_problem', type=str, help='type_problem : QUBO, NK or NK3')
    parser.add_argument('dim', type=int, help='Instance size')
    parser.add_argument('type_instance', type=int, help='Type instance. Corresponding to K for NK landscape, or to the type of PUBOi distribution for QUBO instances')

    # General options
    parser.add_argument('--type_strategy', type=str, default="RL-EDA", help='type_strategy : RL-EDA, UMDA, PBIL')
    parser.add_argument('--seed', type=int, default=0, help='random seed')
    parser.add_argument('--verbose', action='store_true')
    parser.add_argument('--device', type=str, default="cuda:0", help='device')
    parser.add_argument('--nb_instances_test', type=int, default=10, help="Number of different instances for the test")
    parser.add_argument('--nb_restarts', type=int, default=10, help="Nb independent restarts to solve each instance")
    parser.add_argument('--budget', type=int, default=10000, help='number of calls to the objective function for each run')

    # Generator parameters
    parser.add_argument('--lambda_', type=int, default=10, help='lambda : size pop EDA')
    parser.add_argument('--numberHiddenLayersG', type=int, default=-1, help='number of hidden layers in the generator in addition to the input layer (-1: int(max(0, log2(N) + max_card - 8)) with shared parameters, 0 without)')
    parser.add_argument('--nh', type=int, default=None, help='number of neurons in each hidden layer of the generator (default: 128 with shared parameters, 20 without; -1: N)')
    parser.add_argument('--activation', type=str, default=None, help='activation function in generator: Tanh, relu, gelu, leaky_relu (default: relu with shared parameters, Tanh without)')
    parser.add_argument('--distill_gamma', type=float, default=0.0, help='weight of the optional order-distillation term (0 = off): + gamma * mean log pi_theta(x | sigma_T) on fresh samples x ~ pi_old(.|sigma_G)')
    parser.add_argument('--distill_M', type=int, default=100, help='samples of the old model drawn per update for the distillation term')
    parser.add_argument('--share_params', dest='share_params', action='store_true',
                        help='one network shared by all variables (default)')
    parser.add_argument('--no-share_params', dest='share_params', action='store_false',
                        help='one network per variable (standard version of the paper)')
    parser.set_defaults(share_params=True)
        
    parser.add_argument('--epsilon', type=float, default=0.001, help='probability threshold')


    # RL options
    parser.add_argument('--beta', type=float, default=1, help='beta : KL coefficient')
    parser.add_argument('--nb_train', type=int, default=50, help='nb epoch training at each iteration')
    parser.add_argument('--learning_rate', type=float, default=0.001, help='learning rate optimizer')

    # Variant options (defaults reproduce the original code, except --train_hidden which is on by default)
    parser.add_argument('--gen_order', type=str, default="sigma", choices=["sigma", "delta"], help='generation order: random (sigma) or fixed (delta)')
    parser.add_argument('--train_order', type=str, default="sigma", choices=["sigma", "delta"], help='training order: new random order at each epoch (sigma) or generation order (delta)')
    parser.add_argument('--adv', type=str, default="old", choices=["old", "ties", "ties_pos"], help='advantages: old (arbitrary tie-break), ties (tie-averaged), ties_pos (positive part of U, tie-averaged)')
    parser.add_argument('--surrogate', type=str, default="ratio_train", choices=["ratio_gen", "ratio_train", "log"], help='surrogate: ratio with old policy in generation context, ratio with old policy in training context, or log-likelihood (IGO-ML)')
    parser.add_argument('--kl', type=str, default="full_train", choices=["full_cross", "full_gen", "full_train", "k1_cross", "k1_gen", "k1_train"], help='KL regularization variant')
    parser.add_argument('--train_hidden', dest='train_hidden', action='store_true',
                        help='train the input and hidden layers of the generator (default)')
    parser.add_argument('--no-train_hidden', dest='train_hidden', action='store_false',
                        help='only the output layer is trained, as in the original code')
    parser.set_defaults(train_hidden=False)
    parser.add_argument('--tag', type=str, default="", help='optional tag added to the result file name')
    parser.add_argument('--instances_dir', type=str, default="instances", help='directory containing the QUBO, nk and nk3 instance folders')




    # UMDA and PBIL parameters
    parser.add_argument('--mu', type=int, default=3, help='mu parameter for UMDA and PBIL algorithms')
    parser.add_argument('--rho', type=float, default=0.1, help='rho parameter for PBIL algorithm')


    args = parser.parse_args()

    type_strategy = args.type_strategy
    type_problem = args.type_problem
    dim = args.dim
    type_instance = args.type_instance

    pathResult = os.path.join("results", type_strategy, type_problem, str(dim), str(type_instance)) + "/"
    os.makedirs(pathResult, exist_ok=True)

    dim_variables = [3 if type_problem == "NK3" else 2] * dim
    nh, activation, numberHiddenLayersG = resolve_architecture(dim, dim_variables, args.share_params, args.nh,
                                                               args.activation, args.numberHiddenLayersG)

    name_file_result = "Test_" + type_strategy + "_" + type_problem + "_N_" + str(dim) + "_t_" + str(
        type_instance) + "_lambda_" + str(args.lambda_) + "_beta_" + str(args.beta) + "_nb_train_" + str(
        args.nb_train) + "_L_" + str(numberHiddenLayersG) + "_nh_" + str(nh) + "_activation_" + str(activation) \
        + "_gen_" + args.gen_order + "_train_" + args.train_order + "_adv_" + args.adv + "_sur_" + args.surrogate \
        + "_kl_" + args.kl + "_trainhid_" + str(int(args.train_hidden)) + "_share_" + str(int(args.share_params)) \
        + (("_" + args.tag) if args.tag else "") + "_" + datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S") \
        + "_" + str(args.seed) + ".txt"

    params = {k: v for k, v in vars(args).items() if k in DEFAULTS}

    # Lancement des (nb_instances * nb_restarts) runs
    list_scores, _ = run_experiment(type_problem, dim, type_instance, name_file=pathResult + name_file_result,
                                    **params)

    print(list_scores)
    average_test_score = np.mean(list_scores)

    print("average_test_score : " + str(average_test_score))
