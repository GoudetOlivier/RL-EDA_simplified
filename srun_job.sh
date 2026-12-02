#!/bin/bash
# Run the configuration <idx> of ./configs.csv (called by launcher.sh, from the xp directory)
#   ./srun_job.sh <config idx> <array id | local> <nom_xps> <ref_dir> <tmp_dir var name> <hydra config name> <overrides>

indice_job=$1

find_config(){
  local id=$1
  local fic_csv=$2
  IFS=, read -ra headers < "$fic_csv"
  while IFS=, read -r -a line; do
      if [ "${line[0]}" == "$id" ]; then
          local colonnes=""
          for ((i=1; i<${#line[@]}; i++)); do
              colonnes+=" ${headers[i]}=${line[i]}"
          done
          echo "${colonnes:1}"
          return 0
      fi
  done < <(tail -n +2 "$fic_csv")
  echo "Aucune ligne trouvée avec id config=$id" >&2
  return 1
}

config=$(find_config "$indice_job" "./configs.csv") || exit 1
echo "config de $indice_job = $config"

tmp_dir=""
if [[ "$5" != "" ]]; then
  varname="$5"
  tmp_dir="tmp_dir=${!varname}"
fi

cn_flag=""
if [[ "$6" != "" ]]; then
  cn_flag="--config-name=$6"
fi

cmd="job='$2_$1' $config output='$3' $tmp_dir ref_dir='$4' $7"
echo "commande = python -u main.py $cn_flag $cmd"
python -u main.py ${cn_flag} ${cmd}
