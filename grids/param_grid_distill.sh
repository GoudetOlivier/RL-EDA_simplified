#!/bin/bash
# Evaluation of the order distillation (distill_gamma, distill_M) with the diagnostics order_kl / ctx_tv.
# Same setting as param_grid_fig2.sh (config_base, NK 256 4, seed 0), orders (sigma, sigma), adv=ties.
# 3 (surrogate, kl) x 4 distill_gamma = 12 jobs ; distill_gamma=0 is the reference (same as fig2, + diagnostics).
# keys not listed here take their value in the hydra config (configs/config_base.yaml or --config)

declare -A parametres

parametres[type_problem:dim:type_instance]="NK:256:4"
parametres[seed]="0"
parametres[gen_order:train_order:adv]="sigma:sigma:ties"
parametres[surrogate:kl]="ratio_train:full_train;ratio_train:full_cross;ratio_gen:full_cross"
parametres[distill_gamma]="0;0.3;1;3"
parametres[distill_M]="100"
parametres[diagnostics]="true"
