
import torch
from eda_strategies.Abstract_EDA import Abstract_EDA

import numpy as np
from torch.distributions import kl_divergence

from utils.rl_eda_utils import RL_EDA_generator, OrderGenerator
from torch.distributions import Categorical

import torch.nn.utils.prune as prune
import copy


# Variant options (defaults reproduce the behaviour of the original code, except train_hidden=True):
#   gen_order   : "sigma" (new random order per individual at each generation) | "delta" (fixed identity order)
#   train_order : "sigma" (new random order per individual at each training epoch) | "delta" (same order as generation)
#   adv         : "old"      -> linspace(-1, 1) over the sorted population (ties broken arbitrarily by the sort)
#                 "ties"     -> same utility, averaged over the ranks spanned by tied individuals (IGO-like)
#                 "ties_pos" -> utility truncated to its positive part, max(U, 0), then averaged over ties
#   surrogate   : "ratio_gen"   -> pi_theta(x_k | sigma_T ctx) / pi_old(x_k | sigma_G ctx)   (original code)
#                 "ratio_train" -> pi_theta(x_k | sigma_T ctx) / pi_old(x_k | sigma_T ctx)   (corrected version)
#                 "log"         -> log pi_theta(x_k | sigma_T ctx)                           (IGO-ML-like weighted log-likelihood)
#   kl          : "full_cross" -> KL(pi_old(.|sigma_G ctx) || pi_theta(.|sigma_T ctx)), exact per variable (original code)
#                 "full_gen"   -> KL(pi_old(.|sigma_G ctx) || pi_theta(.|sigma_G ctx)), exact per variable
#                 "full_train" -> KL(pi_old(.|sigma_T ctx) || pi_theta(.|sigma_T ctx)), exact per variable
#                 "k1_cross"   -> log pi_old(x_k|sigma_G ctx) - log pi_theta(x_k|sigma_T ctx)  (sequence-level KL, paper after correction)
#                 "k1_gen"     -> log pi_old(x_k|sigma_G ctx) - log pi_theta(x_k|sigma_G ctx)
#                 "k1_train"   -> log pi_old(x_k|sigma_T ctx) - log pi_theta(x_k|sigma_T ctx)
#   train_hidden: train the input and hidden layers (default) or only the output layer (original code)
#   share_params: one network shared by all variables (default, code of this repository) or one network per variable (standard version of the paper)
# All KL variants are averaged over (runs, individuals, variables), as in the original code, so that beta keeps the same scale.

GEN_ORDERS = ("sigma", "delta")
TRAIN_ORDERS = ("sigma", "delta")
ADVANTAGES = ("old", "ties", "ties_pos")
SURROGATES = ("ratio_gen", "ratio_train", "log")
KLS = ("full_cross", "full_gen", "full_train", "k1_cross", "k1_gen", "k1_train")


class RL_EDA(Abstract_EDA):

    def __init__(self, N,  lambda_,  beta,  device,  numberHiddenLayersG, nh,    nb_train, epsilon, learning_rate, dim_variables, activation,
                 gen_order="sigma", train_order="sigma", adv="old", surrogate="ratio_gen", kl="full_cross",
                 train_hidden=True, share_params=True):

        Abstract_EDA.__init__(self, N, lambda_, device)

        self.numberHiddenLayersG = numberHiddenLayersG
        self.nh = nh
        self.activation = activation
        self.nb_train = nb_train
        self.lambda_ = lambda_
        self.epsilon = epsilon
        self.learning_rate = learning_rate
        self.beta = beta

        assert gen_order in GEN_ORDERS, gen_order
        assert train_order in TRAIN_ORDERS, train_order
        assert adv in ADVANTAGES, adv
        assert surrogate in SURROGATES, surrogate
        assert kl in KLS, kl
        self.gen_order = gen_order
        self.train_order = train_order
        self.adv = adv
        self.surrogate = surrogate
        self.kl = kl
        self.train_hidden = train_hidden
        self.share_params = share_params

        # Creating functions to set thresholds for probabilities
        self.first_threshold = torch.nn.Threshold(self.epsilon, self.epsilon)
        self.second_threshold = torch.nn.Threshold(- 1 + self.epsilon, - 1 + self.epsilon)

        # Calculation of advantage scores for the lambdas individuals in each generation (scaled linearly between -1 and 1)
        self.advantages = torch.tensor(np.linspace(-1, 1, num=self.lambda_)).to(self.device)

        self.dim_variables = dim_variables

        self.max_dim = max(dim_variables)

    def toString(self):

        return "Strategy_RL_EDA_"

    # Initializing solution generators: order generator and value generator
    def reset_learned_parameters(self, nb_runs):

        self.nb_runs = nb_runs

        # Initializing order generator
        self.orderGenerator = OrderGenerator(self.device,  nb_runs, self.lambda_, self.N).to(self.device)

        # Initializing value generator
        self.generator = RL_EDA_generator((self.nb_runs, self.lambda_, self.N), self.nh,self.lambda_,numberHiddenLayersG=self.numberHiddenLayersG, device=self.device, cat_sizes= self.dim_variables, activation=self.activation, train_hidden=self.train_hidden, share_params=self.share_params).to(self.device)

        self.generator.reset_parameters()

    ## Thresholding of probabilities in [epsilon, 1 - epsilon], then renormalization.
    ## The renormalization makes the probabilities used in ratios, log-probabilities and KLs equal to the
    ## distribution actually used for sampling (Categorical normalizes its input). It has no effect for binary variables.
    def clip_probas(self, probas):

        probas = self.first_threshold(probas)
        probas = - self.second_threshold(-probas)

        return probas / probas.sum(-1, keepdim=True)

    ## Generation order for the current generation
    def get_generation_order(self):

        if self.gen_order == "sigma":
            return self.orderGenerator.get_order()
        else:
            return self.orderGenerator.get_identity_order()

    ## Solution Generation
    def sample_solutions(self):


        with torch.no_grad():

            ## Initializing the population. 0 means the value has not been assigned. We will set it to -1 or 1 once it has been assigned.
            ## We generate individuals in parallel for the nb_runs and lambda of each independent run.
            ## However, the generation of the N variables is sequential.
            new_pop = torch.zeros((self.nb_runs, self.lambda_, self.N)).to(self.device)

            ## Generating a random (or fixed) order, to which causal masks from the directed acyclic graph used for the generation correspond
            order_variables, dag = self.get_generation_order()

            order_variables = order_variables.long().data
            self.mask_gen = dag.long().data

            ## Sequential Generation Using the Autoregressive Model
            for i in range(0, self.N):

                 ## Retrieving the mask for the variable to be generated
                DAG_input = self.mask_gen.gather(3, order_variables[:, :, i].unsqueeze(2).data.unsqueeze(3).repeat(1, 1, self.N, 1))

                ## Calculating the probability of generating each value for the variable in question
                probas = self.generator(new_pop, DAG_input.squeeze(), order_variables[:, :, i])

                ## Application of the probability threshold [epsilon, 1 - epsilon]
                probas = self.clip_probas(probas)

                ## Sampling the actual value of the variable in question based on the probabilities
                categorical_dist = Categorical(probas)
                variable_ouput = categorical_dist.sample().float()


                ## Inserting the new variable value into each solution
                new_pop.scatter_(2, order_variables[:, :, i].unsqueeze(2), variable_ouput.unsqueeze(2))


        return new_pop.unsqueeze(3).data

    ## Advantages of the individuals, given their scores sorted in increasing order (shape: nb_runs x lambda)
    def compute_advantages(self, sorted_scores):

        U = self.advantages.unsqueeze(0).expand(sorted_scores.size(0), -1)

        if self.adv == "old":
            return U

        if self.adv == "ties_pos":
            U = U.clamp(min=0)

        ## Tied individuals are contiguous in the sorted population: identify the blocks of ties
        new_block = torch.ones_like(sorted_scores, dtype=torch.bool)
        new_block[:, 1:] = sorted_scores[:, 1:] != sorted_scores[:, :-1]
        block_id = torch.cumsum(new_block.long(), dim=1) - 1

        ## Average the utility over the ranks spanned by each block of ties
        sums = torch.zeros_like(U).scatter_add(1, block_id, U)
        counts = torch.zeros_like(U).scatter_add(1, block_id, torch.ones_like(U))

        return sums.gather(1, block_id) / counts.gather(1, block_id)

    def updateDistribution(self, solutionList, scoreList):


        ## Sorting solutions and sampling masks by fitness Value
        sorted_scores, indices = torch.sort(scoreList, dim=1)

        input_pop = (solutionList.squeeze(3)).gather(1, indices.unsqueeze(2).repeat([1, 1, self.N])).detach()
        target = input_pop.data

        sorted_mask_gen = self.mask_gen.gather(1, indices.unsqueeze(2).unsqueeze(3).repeat([1, 1, self.N, self.N]))

        ## Advantages (nb_runs x lambda), aligned with the sorted population
        advantages = self.compute_advantages(sorted_scores)

        ## Initializing the Adam optimizer
        optimizer = torch.optim.Adam(list(self.generator.parameters()), lr=self.learning_rate, maximize=True)

        ## Recalculation of the probabilities of sampling each value of variable in the generation contexts (pi_old(.|sigma_G ctx))
        with torch.no_grad():

            init_distributions = self.clip_probas(self.generator(input_pop.data, sorted_mask_gen).data)

            proba_action_init = init_distributions.gather(3, target.unsqueeze(3).long()).squeeze(3)

        ## Frozen copy of the old generator, used to evaluate pi_old in the training contexts (sigma_T ctx)
        need_old_train = self.surrogate == "ratio_train" or self.kl in ("full_train", "k1_train")
        need_new_gen = self.kl in ("full_gen", "k1_gen")

        if need_old_train:
            old_generator = copy.deepcopy(self.generator)
            for p in old_generator.parameters():
                p.requires_grad_(False)


        pbar = range(self.nb_train)


        ## Launch of the EDA Generator Update Loop
        for epoch in pbar:

            optimizer.zero_grad()

            ## Training masks: new random orders, or the generation orders
            if self.train_order == "sigma":
                _, train_mask = self.orderGenerator.get_order()
            else:
                train_mask = sorted_mask_gen

            ## Calculating probabilities using the training masks and the solutions that had been generated (pi_theta(.|sigma_T ctx))
            probas_g = self.clip_probas(self.generator(input_pop.data, train_mask))

            ## Retrieving the probability corresponding to the value generated for each variable
            generated_probas_action = probas_g.gather(3, target.unsqueeze(3).long()).squeeze(3)

            ## Old policy in the training contexts (pi_old(.|sigma_T ctx))
            if need_old_train:
                with torch.no_grad():
                    old_train_distributions = self.clip_probas(old_generator(input_pop.data, train_mask))
                    old_train_probas_action = old_train_distributions.gather(3, target.unsqueeze(3).long()).squeeze(3)

            ## New policy in the generation contexts (pi_theta(.|sigma_G ctx))
            if need_new_gen:
                new_gen_distributions = self.clip_probas(self.generator(input_pop.data, sorted_mask_gen))
                new_gen_probas_action = new_gen_distributions.gather(3, target.unsqueeze(3).long()).squeeze(3)

            ##  Surrogate term for each variable of each individual
            if self.surrogate == "ratio_gen":
                term = generated_probas_action / proba_action_init.data
            elif self.surrogate == "ratio_train":
                term = generated_probas_action / old_train_probas_action
            else:
                term = torch.log(generated_probas_action)

            ##  Weighting by Advantage Scores
            weighted_loss = term * advantages.unsqueeze(2)

            ### Calculation of the KL regularization between the old model and the new one
            if self.kl == "full_cross":
                d_kl = kl_divergence(Categorical(probs=init_distributions.data), Categorical(probs=probas_g)).mean()
            elif self.kl == "full_gen":
                d_kl = kl_divergence(Categorical(probs=init_distributions.data), Categorical(probs=new_gen_distributions)).mean()
            elif self.kl == "full_train":
                d_kl = kl_divergence(Categorical(probs=old_train_distributions), Categorical(probs=probas_g)).mean()
            elif self.kl == "k1_cross":
                d_kl = (torch.log(proba_action_init.data) - torch.log(generated_probas_action)).mean()
            elif self.kl == "k1_gen":
                d_kl = (torch.log(proba_action_init.data) - torch.log(new_gen_probas_action)).mean()
            else:
                d_kl = (torch.log(old_train_probas_action) - torch.log(generated_probas_action)).mean()


            ## Calculating the global loss
            global_loss = torch.mean(weighted_loss)  - self.beta * d_kl

            ## Gradient calculation
            global_loss.backward()

            ## Updating generator parameters
            optimizer.step()
