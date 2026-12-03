#!/bin/bash
# Param grid sourced by launcher.sh (default file; another one with --param_grid grids/param_grid_xxx.sh, or --param_grid xxx).
#
#   parametres[key]="v1;v2;v3"            values separated by ';' -> cartesian product over all the keys
#   parametres[k1:k2]="a1:b1;a2:b2"       coupled keys: (k1,k2) take the values (a1,b1) or (a2,b2), never (a1,b2)
#
# Keys are those of configs/config_base.yaml (or of the yaml given with --config). Keys not listed take their value
# in that yaml. Values cannot contain spaces nor ','. One job per configuration, written in <xp dir>/configs.csv.
# Bigger grids of the variant comparison are generated with  python scripts/make_grid.py --param_grid ...
# (grids/param_grid_orders.sh, grids/param_grid_core.sh, grids/param_grid_full.sh).

declare -A parametres

parametres[type_problem:dim:type_instance]="NK:64:4;QUBO:128:0"
parametres[seed]="0;1"
parametres[adv:surrogate:kl]="old:ratio_gen:full_cross;ties:ratio_train:k1_cross"   # original vs corrected
parametres[train_hidden]="true;false"
