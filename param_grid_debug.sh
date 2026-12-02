#!/bin/bash
# Tiny grid to test the pipeline locally:
#   bash launcher.sh test_pipeline --local --nb_parallel 2 --config config_debug --param_grid param_grid_debug.sh
#   python summarize_allres.py ../xp/test_pipeline

declare -A parametres

parametres[type_problem:dim:type_instance]="NK:64:4;QUBO:64:0"
parametres[seed]="0;1"
parametres[adv:surrogate:kl]="old:ratio_gen:full_cross;ties:ratio_train:k1_cross"
