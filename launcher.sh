#!/bin/bash
# Launch a grid of experiments (one job per configuration of the param grid), locally or with SLURM.
#
#   bash launcher.sh <nom_xps> [options]
#
# 1. copies the code (without .git, instances, results, xp, ...) into  $racine/xp/<nom_xps>/   (fails if it exists)
# 2. sources the param grid file and writes  configs.csv  (one line per configuration: config,key1,key2,...)
# 3. runs  srun_job.sh <config idx> ...  for every configuration: in background processes (--local) or as a SLURM
#    job array (Jean Zay by default, --hacienda, or any slurm cluster with --partition / --account)
# 4. each job writes in  $racine/xp/<nom_xps>/results/<array id>_<config idx>/  (local_<config idx> in local mode):
#    setter_conf.yaml, curve.csv, final_scores.csv, summary.yaml, main.log
# Then:  python summarize_allres.py $racine/xp/<nom_xps>      (or summarize_res.py, see README)
#        python cancel_jobs_as.py --dir $racine/xp/<nom_xps> --job <array id> --key_vals '[adv=old]'
#
# Options:
#   --local                 run on this machine (racine = ..), --nb_parallel jobs at a time (default 1)
#   --dev                   Jean Zay dev qos (10 min, 10 simultaneous jobs) / short hacienda test
#   --hacienda              hacienda cluster (no qos / account) ; --hacienda_partition P ; --hacienda_nodelist L
#   --cpu                   Jean Zay CPU partition (cpu_p1, account <account>@cpu) ; device=auto then uses the CPU
#   --gputype v100|a100|h100   Jean Zay GPU type (default v100)
#   --partition P           force a slurm partition
#   --account A             slurm account prefix (default kni -> kni@<gputype>) ; "none" to omit it
#   --timeout HH:MM:SS      time limit of each job (default 20:00:00 on Jean Zay, 40:00:00 on hacienda)
#   --nb_parallel N         max number of jobs running at the same time (local processes or slurm array %N)
#   --config NAME           hydra config of configs/ (default config_base)
#   --param_grid FILE       param grid file to source (default grids/param_grid.sh); looked for as given, then in
#                           grids/: --param_grid core = grids/param_grid_core.sh
#   --overrides "k=v k=v"   hydra overrides added to every job (not written in configs.csv, but in setter_conf.yaml)
#   --racine DIR            root of the xp directories (default $WORK/$nom_projet on clusters, .. in local mode)
#   --dry                   create the xp dir, configs.csv (and submit.slurm), print what would be launched, launch nothing

nom_projet="rl_eda"   # on Jean Zay: venv created with  python -m venv $WORK/envs/$nom_projet
account="kni"         # Jean Zay project (kni@v100, kni@a100, kni@h100, kni@cpu)

nom_xps=$1
if [[ -z "$nom_xps" || "$nom_xps" =~ ^-- ]]; then
    echo "Usage : bash launcher.sh <nom_xps> [--local] [--dev] [--hacienda] [--cpu] [--gputype a100] [--config config_xxx] [--param_grid core|grids/param_grid_xxx.sh] ..."
    exit 1
fi
shift

# Valeurs par défaut
local_mode=false
hacienda_mode=false
debug_mode=false
cpu_mode=false
dry_mode=false
gputype="v100"
tmp_dir=""
hacienda_partition=""
hacienda_nodelist=""
timeout=""
specif_partition=""
nb_parallel=""
racine=""
overrides=""
config_name=""                  # hydra --config-name  (empty => configs/config_base.yaml)
param_grid_file="grids/param_grid.sh" # which param grid file to source

need_arg() {  # $1 option, $2 value
    if [[ -z "$2" || "$2" =~ ^-- ]]; then
        echo "Erreur : l'option $1 nécessite un argument"
        exit 1
    fi
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --local) local_mode=true; shift ;;
        --hacienda) hacienda_mode=true; shift ;;
        --dev) debug_mode=true; shift ;;
        --cpu) cpu_mode=true; shift ;;
        --dry) dry_mode=true; shift ;;
        --hacienda_partition) need_arg "$1" "$2"; hacienda_partition="$2"; shift 2 ;;
        --hacienda_nodelist) need_arg "$1" "$2"; hacienda_nodelist="$2"; shift 2 ;;
        --gputype) need_arg "$1" "$2"; gputype="$2"; shift 2 ;;
        --partition) need_arg "$1" "$2"; specif_partition="SBATCH --partition=$2"; shift 2 ;;
        --account) need_arg "$1" "$2"; account="$2"; shift 2 ;;
        --timeout) need_arg "$1" "$2"; timeout="$2"; shift 2 ;;
        --nb_parallel) need_arg "$1" "$2"; nb_parallel="$2"; shift 2 ;;
        --config) need_arg "$1" "$2"; config_name="${2%.yaml}"; config_name="${config_name#configs/}"; shift 2 ;;
        --param_grid) need_arg "$1" "$2"; param_grid_file="$2"; shift 2 ;;
        --overrides) need_arg "$1" "$2"; overrides="$2"; shift 2 ;;
        --racine) need_arg "$1" "$2"; racine="$2"; shift 2 ;;
        *) echo "Option inconnue : $1"; exit 1 ;;
    esac
done

if $hacienda_mode; then
    local_mode=false
fi
if [[ -n "$config_name" && ! -f "configs/$config_name.yaml" ]]; then
    echo "Erreur : configs/$config_name.yaml n'existe pas"; exit 1
fi
for cand in "$param_grid_file" "grids/$param_grid_file" "grids/$param_grid_file.sh" "grids/param_grid_$param_grid_file.sh"; do
    if [[ -f "$cand" ]]; then param_grid_file="$cand"; break; fi
done
if [[ ! -f "$param_grid_file" ]]; then
    echo "Erreur : param grid $param_grid_file introuvable (ni tel quel, ni dans grids/)"; exit 1
fi

echo "Projet : $nom_projet"
echo "Nom Xps : $nom_xps"
echo "local mode : $local_mode"
echo "hacienda mode : $hacienda_mode"
echo "cpu mode : $cpu_mode"
echo "Debug : $debug_mode"
echo "Gpu Type : $gputype"

module_a100=""
specif_gpu=""
specif_nodes=""
specif_ntask_per_node=""
specif_gres=""
specif_cpus_per_task=""
specif_nodelist=""
gpu_exclude=""
qos=""

ref_dir=$(pwd)
if $local_mode; then
    [[ -z "$racine" ]] && racine=".."
    nb_simultaneous=${nb_parallel:-1}
else
    [[ -z "$racine" ]] && racine=$WORK/$nom_projet
    if $hacienda_mode; then
        if $debug_mode; then
            nb_simultaneous=${nb_parallel:-1}
            [[ -z "$timeout" ]] && timeout="00:10:00"
            specif_partition=""
        else
            nb_simultaneous=${nb_parallel:-6}
            [[ -z "$timeout" ]] && timeout="40:00:00"
            [ -n "$hacienda_partition" ] && specif_partition="SBATCH --partition=$hacienda_partition"
            [ -n "$hacienda_nodelist" ] && specif_nodelist="SBATCH --nodelist=$hacienda_nodelist"
            specif_gpu="SBATCH --gres=gpu:1"
            gpu_exclude="SBATCH --exclude=rodgers"
        fi
    elif $cpu_mode; then   # Jean Zay, partition CPU
        tmp_dir="JOBSCRATCH"
        nb_simultaneous=${nb_parallel:-90}
        if $debug_mode; then
            qos="qos_cpu-dev"; [[ -z "$timeout" ]] && timeout="00:10:00"
        else
            qos="qos_cpu-t3"; [[ -z "$timeout" ]] && timeout="20:00:00"
        fi
        [[ -z "$specif_partition" ]] && specif_partition="SBATCH --partition=cpu_p1"
        specif_nodes="SBATCH --nodes=1"
        specif_ntask_per_node="SBATCH --ntasks-per-node=1"
        specif_cpus_per_task="SBATCH --cpus-per-task=10"
        gputype="cpu"
    else                   # Jean Zay, GPU
        tmp_dir="JOBSCRATCH"
        if $debug_mode; then
            nb_simultaneous=${nb_parallel:-10}
            [[ -z "$timeout" ]] && timeout="00:10:00"
            qos="qos_gpu_$gputype-dev"
            [[ "$gputype" = "v100" ]] && qos="qos_gpu-dev"
        else
            nb_simultaneous=${nb_parallel:-90}
            [[ -z "$timeout" ]] && timeout="20:00:00"
            qos="qos_gpu_$gputype-t3"
            [[ "$gputype" = "v100" ]] && qos="qos_gpu-t3"
        fi
        specif_nodes="SBATCH --nodes=1"
        specif_ntask_per_node="SBATCH --ntasks-per-node=1"
        specif_gres="SBATCH --gres=gpu:1"
        specif_cpus_per_task="SBATCH --cpus-per-task=8"
        if [[ "$gputype" = "a100" ]]; then
            specif_gpu="SBATCH -C a100"
            module_a100="module load arch/a100"
        fi
        if [[ "$gputype" = "h100" ]]; then
            specif_gpu="SBATCH -C h100"
            module_a100="module load arch/h100"
        fi
    fi
fi
mkdir -p "$racine"
racine=$(realpath "$racine")
echo "Racine : $racine"

echo "Param grid   : $param_grid_file"
echo "Hydra config : ${config_name:-config_base}"
[[ -n "$overrides" ]] && echo "Overrides    : $overrides"

# getArgs <idx> : "key1=val1 key2=val2 ..." of the configuration idx of the cartesian product of the grid
# (a param grid file may redefine it)
getArgs() {
  local indice_job=$1
  local product=1
  local hyperparametres=("${!parametres[@]}")
  local indices=()
  for parametre in "${hyperparametres[@]}"; do
      local raw="${parametres[$parametre]}"
      local values=()
      IFS=';' read -r -a values <<< "$raw"
      local size=${#values[@]}
      local index=$(( indice_job / product % size ))
      indices+=($index)
      product=$((product * size))
  done
  local args=""
  for i in "${!hyperparametres[@]}"; do
      local parametre=${hyperparametres[$i]}
      local raw="${parametres[$parametre]}"
      local values=()
      IFS=';' read -r -a values <<< "$raw"
      args+="$parametre=${values[${indices[$i]}]} "
  done
  echo "${args% }"
}

declare -A parametres
[[ "$param_grid_file" = /* ]] || param_grid_file="./$param_grid_file"
source "$param_grid_file" || { echo "Erreur au chargement de $param_grid_file"; exit 1; }   # listes d'hyperparametres
if (( ${#parametres[@]} == 0 )); then
    echo "Erreur : $param_grid_file ne définit aucun parametres[...]"; exit 1
fi

xp_dir="$racine/xp/$nom_xps/"
echo "XPs dir : $xp_dir"
if [ -d "$xp_dir" ]; then
    echo "Le répertoire $xp_dir existe déjà. Arrêt du programme."
    exit 1
fi
mkdir -p "$xp_dir"

# copy of the code (instances are read from ref_dir through instances_dir=${ref_dir}/instances)
if command -v rsync > /dev/null; then
    rsync -a --exclude='exclude_from_copy' --exclude='.git' --exclude='__pycache__' --exclude='/instances' \
          --exclude='/results' --exclude='/xp' --exclude='/logs' --exclude='/summaries' --exclude='*.out' \
          ./ "$xp_dir" || { echo "Erreur de copie vers $xp_dir"; exit 1; }
else   # no rsync: same copy with tar
    tar --exclude='exclude_from_copy' --exclude='.git' --exclude='__pycache__' --exclude='./instances' \
        --exclude='./results' --exclude='./xp' --exclude='./logs' --exclude='./summaries' --exclude='*.out' \
        -cf - . | tar -xf - -C "$xp_dir" || { echo "Erreur de copie vers $xp_dir"; exit 1; }
fi

cd "$xp_dir" || exit 1
echo "On se trouve dans $(pwd)"
chmod u+w .
fichier_csv="./configs.csv"

hyperparametres=("${!parametres[@]}")
product=1
for parametre in "${hyperparametres[@]}"; do
    values=()
    IFS=';' read -r -a values <<< "${parametres[$parametre]}"
    product=$((product * ${#values[@]}))
done

for ((i = 0; i < product; i++)); do
    args=()
    IFS=' ' read -r -a args <<< "$(getArgs $i)"
    cles=""
    valeurs=""
    for paire in "${args[@]}"; do
        cle_brute="${paire%%=*}"
        valeur_brute="${paire#*=}"
        # coupled keys  a:b=1:2
        IFS=':' read -r -a subcles <<< "$cle_brute"
        IFS=':' read -r -a subvaleurs <<< "$valeur_brute"
        if (( ${#subcles[@]} != ${#subvaleurs[@]} )); then
            echo "Erreur : $cle_brute=$valeur_brute : nombre de clés et de valeurs différent"; exit 1
        fi
        for ((j=0; j<${#subcles[@]}; j++)); do
            cles+=",${subcles[$j]}"
            valeurs+=",${subvaleurs[$j]}"
        done
    done
    if [ "$i" -eq 0 ]; then
        echo "config$cles" > "$fichier_csv"
    fi
    echo "$i$valeurs" >> "$fichier_csv"
done

echo "$product jobs a lancer"
last_idx=$((product - 1))
chmod +x srun_job.sh

if $dry_mode; then
    echo "--dry : rien ne sera lancé. configs.csv :"
    cat "$fichier_csv"
fi

# -----------------------------
# Mode local
# -----------------------------
if $local_mode; then
    echo "Running in LOCAL mode ($nb_simultaneous simultaneous jobs), logs in $xp_dir/logs/"
    mkdir -p logs
    running_jobs=0
    pids=()
    cleanup() {
        echo "Ctrl+C détecté ! Killing jobs..."
        for pid in "${pids[@]}"; do
            pkill -TERM -P "$pid" 2>/dev/null
            kill -TERM "$pid" 2>/dev/null
        done
        exit 1
    }
    trap cleanup SIGINT
    if $dry_mode; then
        for ((i=0; i<product; i++)); do
            echo "./srun_job.sh $i local $nom_xps $ref_dir \"$tmp_dir\" \"$config_name\" \"$overrides\""
        done
        exit 0
    fi

    for ((i=0; i<product; i++)); do
        ./srun_job.sh "$i" "local" "$nom_xps" "$ref_dir" "$tmp_dir" "$config_name" "$overrides" > "logs/local_$i.out" 2>&1 &
        pids+=($!)
        ((running_jobs++))
        if (( running_jobs >= nb_simultaneous )); then
            wait -n
            ((running_jobs--))
        fi
    done
    wait
    echo "Tous les jobs locaux sont terminés."
    exit 0
fi

# -----------------------------
# Mode SLURM (job array)
# -----------------------------
sbatch_qos=""
sbatch_account=""
if ! $hacienda_mode; then
    [ -n "$qos" ] && sbatch_qos="#SBATCH --qos=$qos"
    [[ "$account" != "none" ]] && sbatch_account="#SBATCH --account=$account@$gputype"
fi

tmpfile=$(mktemp)
cat <<EOT > "$tmpfile"
#!/bin/bash
#SBATCH --job-name=$nom_xps
#$specif_gpu
#$specif_partition
#$specif_nodelist
#$specif_nodes
#$specif_ntask_per_node
#$specif_gres
#$gpu_exclude
#$specif_cpus_per_task
#SBATCH --hint=nomultithread
#SBATCH --time=$timeout
#SBATCH --output=logs/${nom_projet}_%x_%A_%a.out
#SBATCH --error=logs/${nom_projet}_%x_%A_%a.out
#SBATCH --array=0-$last_idx%$nb_simultaneous
$sbatch_qos
$sbatch_account

module purge
module load python/3.12.7
$module_a100
source \$WORK/envs/$nom_projet/bin/activate

set -x
srun ./srun_job.sh \${SLURM_ARRAY_TASK_ID} \${SLURM_ARRAY_JOB_ID} $nom_xps $ref_dir "$tmp_dir" "$config_name" "$overrides"
EOT

mkdir -p logs
cp "$tmpfile" ./submit.slurm
echo "===== SCRIPT SBATCH GÉNÉRÉ (copie dans $xp_dir/submit.slurm) ====="
cat "$tmpfile"
echo "================================"
if $dry_mode; then
    echo "--dry : sbatch non lancé (bash launcher.sh sans --dry, ou  cd $xp_dir && sbatch submit.slurm)"
else
    sbatch "$tmpfile"
fi
