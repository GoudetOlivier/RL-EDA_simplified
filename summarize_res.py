import argparse
import os
import shutil
from pathlib import Path
from matplotlib import cm
import pandas as pd
import matplotlib.pyplot as plt
import sys
from functools import reduce
from scipy.interpolate import make_interp_spline
import numpy as np
import re
import itertools
import csv

import yaml

# plot settings, set from the command line below (adapted from rl_adaptive_adversary, branch sylvain)
PLOT = dict(step="evals", xscale=1.0, xlabel="evaluations", ylabel="score", ylim_zero=False, legend_title="config")


def finish_axes():
    plt.xlabel(PLOT["xlabel"])
    plt.ylabel(PLOT["ylabel"])
    plt.grid(True)
    if PLOT["ylim_zero"]:
        ax = plt.gca()
        ymin, ymax = ax.get_ylim()
        ax.set_ylim(min(ymin*1.05,0), max(ymax*1.05, 0))

# ---- Bigger text everywhere (global defaults) ----
plt.rcParams.update({
    "font.weight": "bold",
    "axes.titleweight": "bold",
    "axes.labelweight": "bold",

    "font.size": 16,
    "axes.titlesize": 18,
    "axes.labelsize": 18,
    "xtick.labelsize": 15,
    "ytick.labelsize": 15,
    "legend.fontsize": 15,

    "lines.markersize": 12,
    "lines.linewidth": 2.5,
})

def make_label(donnees_globales, idx, fallback_col, job_params=None, keep_job_idx=True):
    """
    Builds the legend label for curve idx.
    - If Jobs_<idx> exists: starts from its string (e.g. "Jobs_12_13")
    - If job_params is provided: expands into:
        Jobs_12 :\n<params>\n\nJobs_13 :\n<params> ...
    """

    jobs_col = f"Jobs_{idx}"
    if jobs_col not in donnees_globales.columns:
        return fallback_col

    jobs_str = str(donnees_globales[jobs_col].iloc[0])  # e.g. "Jobs_12_13"
    if not job_params:
        return jobs_str

    nums = [int(x) for x in re.findall(r"\d+", jobs_str)]
    print("make_label for ",jobs_str," ",nums)
    blocks = []
    if keep_job_idx:
        blocks.append(f"\n{jobs_str}")
    ref_extra=None
    for n in nums:
        extra = job_params.get(n)
        if extra:
            if ref_extra is not None:

                if extra!=ref_extra:
                    raise RuntimeError("jobs have not same equal params for labelling ")
            else:
                blocks.append(f"{extra}")
            ref_extra=extra
        #else:
        #    blocks.append(f"Jobs_{n}")

    ret="\n".join(blocks)
    print("label = ",ret)
    return ret


def make_style_picker(*style_lists):
    """
    Create a style picker function that cycles independently through each list.

    Example:
        style_picker = make_style_picker(colors, linestyles, markers)
        color, linestyle, marker = style_picker(i)

    Notes:
    - Each dimension repeats only when its own list is exhausted.
    - Deterministic, no shuffle needed.
    """
    if not style_lists:
        raise ValueError("Provide at least one style list")
    if any(len(lst) == 0 for lst in style_lists):
        raise ValueError("Style lists must be non-empty")

    cycles = [itertools.cycle(lst) for lst in style_lists]

    def style_picker(i=None):
        # i is unused, kept for your desired call signature style_picker(i)
        return tuple(next(c) for c in cycles)

    return style_picker


def plot_raw(donnees_globales,output,test_attack_name,col_name="mean", job_params=None):
    plt.figure(figsize=(10, 6))
    x = donnees_globales[PLOT["step"]]
    pattern = rf"^{col_name}_(\d+)$"
    target_cols = [c for c in donnees_globales.columns if re.fullmatch(pattern, c)]
    #target_cols = sorted(target_cols,key=lambda c: int(re.search(r'_(\d+)$', c).group(1)))
    colors = [plt.get_cmap('tab20')(i / 20) for i in range(20)]
    linestyles = ['-', '--', '-.', ':']
    markers = ['o', 's', '^', 'v', 'D', 'p', '*', '+', 'x', '<', '>', 'h'] 
    style_picker = make_style_picker(colors, linestyles, markers)
    for i, col in enumerate(target_cols):
        # Déterminer l'index i à partir du nom de la colonne
        idx = int(re.search(r'_(\d+)$', col).group(1))
        # Chercher la colonne Jobs correspondante
        label = make_label(donnees_globales, idx, col, job_params)

        color, linestyle, marker = style_picker(i)
        plt.plot(
            x/PLOT["xscale"],
            donnees_globales[col],
            color=color,
            linestyle=linestyle,
            marker=marker,    
            label=label
        )
        #plt.plot(x, donnees_globales[col], label=col)

    plt.title("")#f"Raw eval mean rewards vs Training steps :\n{test_attack_name}")
    plt.legend(title=PLOT["legend_title"], bbox_to_anchor=(1.05, 1), loc='upper left', labelspacing=1.2)  # légende à côté
    finish_axes()
    plt.tight_layout()
    plt.savefig(output, dpi=300, bbox_inches="tight")
    #plt.ylabel("Mean reward")
    #plt.title("Mean reward per cycle")
    #plt.legend()
    #plt.grid(True)
    #plt.tight_layout()
    #plt.savefig(output, dpi=300, bbox_inches="tight")
    plt.close()


def plot_rolling_mean(donnees_globales,output, window=5, col_name="mean", var_colname="var", var_mode="bar", job_params=None,
                      legend_threshold=3,   # nb max de courbes avant de passer la légende en dessous
                    max_legend_cols=5,     # nb max de colonnes pour la légende du bas
                     ):
    plt.figure(figsize=(10, 6))
    x = donnees_globales[PLOT["step"]]
    pattern = rf"^{col_name}_(\d+)$"
    target_cols = [c for c in donnees_globales.columns if re.fullmatch(pattern, c)]
    #if var_col is not None:
    #    var_pattern = rf"^{var_col}_(\d+)$"
    #    var_cols = [c for c in donnees_globales.columns if re.fullmatch(var_pattern, c)]
    #target_cols = sorted(target_cols,key=lambda c: int(re.search(r'_(\d+)$', c).group(1)))
    colors = [plt.get_cmap('tab20')(i / 20) for i in range(20)]
    linestyles = ['-', '--', '-.', ':']
    markers = ['o', 's', '^', 'v', 'D', 'p', '*', '+', 'x', '<', '>', 'h']
    style_picker = make_style_picker(colors, linestyles, markers)
    for i, col in enumerate(target_cols):
        # Déterminer l'index i à partir du nom de la colonne
        idx = int(re.search(r'_(\d+)$', col).group(1))
        # Chercher la colonne Jobs correspondante
        label = make_label(donnees_globales, idx, col, job_params)
        

        y_smooth = donnees_globales[col].rolling(window=window, min_periods=1).mean()
        color, linestyle, marker = style_picker(i)
        plt.plot(x/PLOT["xscale"], y_smooth, color=color,
            linestyle=linestyle,
            marker=marker,    
            label=label)
        
        # ----- VARIANCE -----
        if var_colname is not None: 
            var_col = f"{var_colname}_{idx}"
            if var_col in donnees_globales.columns:
                var = donnees_globales[var_col]

                # Vérifie s'il y a au moins une variance exploitable
                if var.notna().any() and (var > 0).any():
                    std = np.sqrt(var)

                    std_smooth = std.rolling(
                        window=window,
                        min_periods=1
                    ).mean()

                    if not var_mode=="bar":
                        plt.fill_between(
                            x / PLOT["xscale"],
                            y_smooth - std_smooth,
                            y_smooth + std_smooth,
                            color=color,
                            alpha=0.2,
                            linewidth=0
                        )
                    else:
                        # --------- sous-échantillonnage ----------
                        step = max(1, len(x) // 40)  # ~40 barres max
                        xs = (x / PLOT["xscale"]).iloc[::step]
                        ys = y_smooth.iloc[::step]
                        yerrs = std_smooth.iloc[::step]

                        plt.errorbar(
                            xs,
                            ys,
                            yerr=yerrs,
                            fmt='none',          # pas de double courbe
                            ecolor=color,
                            elinewidth=1,
                            capsize=2,
                            alpha=0.7
                        )
    
    plt.title("")#f"Rolling eval mean rewards vs Training steps :\n{test_attack_name}")
    #plt.legend(title=PLOT["legend_title"], bbox_to_anchor=(1.05, 1), loc='upper left', labelspacing=1.2)  # légende à côté
    finish_axes()
    #plt.tight_layout()
    #plt.savefig(output, dpi=300, bbox_inches="tight")

    n_curves = len(target_cols)

    if n_curves <= legend_threshold:
        # Légende à droite
        plt.legend(
            title=PLOT["legend_title"],
            bbox_to_anchor=(1.05, 1),
            loc="upper left",
            labelspacing=1.2
        )
        plt.tight_layout()

    else:
        # Légende en dessous
        ncol = min(max_legend_cols, n_curves)

        plt.legend(
            title=PLOT["legend_title"],
            loc="upper center",
            bbox_to_anchor=(0.5, -0.2),
            ncol=ncol,
            fontsize=9,
            frameon=False
        )

        plt.subplots_adjust(bottom=0.3)

    # Sauvegarde
    plt.savefig(output, dpi=300, bbox_inches="tight")

    plt.close()

def plot_splines(donnees_globales,output, col_name="mean",job_params=None):
    plt.figure(figsize=(10, 6))
    #x = donnees_globales[PLOT["step"]]
    pattern = rf"^{col_name}_(\d+)$"
    target_cols = [c for c in donnees_globales.columns if re.fullmatch(pattern, c)]
    #target_cols = sorted(target_cols,key=lambda c: int(re.search(r'_(\d+)$', c).group(1)))
    colors = [plt.get_cmap('tab20')(i / 20) for i in range(20)]
    linestyles = ['-', '--', '-.', ':']
    markers = ['o', 's', '^', 'v', 'D', 'p', '*', '+', 'x', '<', '>', 'h'] 
    style_picker = make_style_picker(colors, linestyles, markers)
    for i, col in enumerate(target_cols):
        # Déterminer l'index i à partir du nom de la colonne
        idx = int(re.search(r'_(\d+)$', col).group(1))
        # Chercher la colonne Jobs correspondante
        label = make_label(donnees_globales, idx, col, job_params)
        
        y = donnees_globales[col].dropna()
        x_valid = donnees_globales.loc[y.index, PLOT["step"]] / PLOT["xscale"]

        if len(x_valid) > 3:  # besoin d'au moins 4 points pour une spline cubique
            # Création de la spline
            spline = make_interp_spline(x_valid, y, k=3)
            x_smooth = np.linspace(x_valid.min(), x_valid.max(), 500)
            y_smooth = spline(x_smooth)
            color, linestyle, marker = style_picker(i)
            plt.plot(x_smooth, y_smooth, color=color,
            linestyle=linestyle,
            marker=marker,    
            label=label)
        else:
            # Si trop peu de points, on trace directement
            #plt.plot(x_valid, y, label=f"{col} (données brutes)")
            print("not enough points for splines")
            plt.close()
            return 

    plt.title("")#f"Splines eval mean rewards vs Training steps :\n{test_attack_name}")
    plt.legend(title=PLOT["legend_title"], bbox_to_anchor=(1.05, 1), loc='upper left', labelspacing=1.2)  # légende à côté
    finish_axes()
    plt.tight_layout()
    plt.savefig(output, dpi=300, bbox_inches="tight")
    plt.close()






# Nom des fichiers CSV à rechercher
#nom_fichier = 'average success.csv'
#step_name = 'cycle' # 'step'

p = argparse.ArgumentParser(description="Exemple d'utilisation d'argparse")

p.add_argument("--step-name", type=str, default='evals', help="nom de la colonne d'entete qui compte les step")
p.add_argument("--x-scale", type=float, default=1.0, help="les steps sont divisés par ce facteur dans les figures")
p.add_argument("--xlabel", type=str, default=None, help="label de l'axe x (defaut: step-name)")
p.add_argument("--ylabel", type=str, default=None, help="label de l'axe y (defaut: nom de la colonne)")
p.add_argument("--ylim-zero", action="store_true", help="force l'axe y à contenir 0")
p.add_argument("--legend-title", type=str, default="config", help="titre de la légende")
p.add_argument("--sort-final", type=str, default="auto", choices=["auto", "desc", "asc", "none"], help="tri de final_table.csv selon la moyenne finale (desc: maximisation, asc: minimisation, auto: selon la direction écrite dans summary.yaml)")
p.add_argument("--dir", type=str, required=True, help="chemin_vers_repertoire de resultats")
p.add_argument("--resfile", type=str, required=True, help="nom des fichiers csv de resultats à traquer")
p.add_argument("--col-names", type=str, required=True, help="nom des colonnes des csv dont on veut les stats, séparés par des ;")
p.add_argument("--group-stats", type=str, default="config", help="liste d'attributs séparés par des ';'. si chaine vide, on groupe tout dans chaque résumé (après division éventuelle via -divide-stats). sinon on fait les stats en groupant selon tous les noms de params non spécifiés dans cette liste (exemple group='seed', goupe les données par nuplets de params aux valeurs similaires sauf sur les differentes seeds qui sont regroupées)")
p.add_argument("--divide-stats", type=str, default=None, help="liste d'attributs séparés par des ';'. si pas spécifié, on groupe tout dans les mêmes résumés. sinon on fait des stats par groupes de ces attributs similaires (exemple group='xp_setting', on fait des stats en produisant un repertoire résumé par xp_setting)")
#p.add_argument("--configs", nargs="*", default=[], help="Keys to read from configs.csv and show in legend")
p.add_argument("--legend-based-on", type=str, default=None, help="Keys to read from configs.csv and show in legend")
p.add_argument("--exclude-from-curves", type=str, default=None, help="(key,value) lists of pairs to read from configs.csv and exclude curves having these lists of key-values, formatted as '[key1=value1;key2=value2]', each list separated by ','")


# 3️⃣ Analyse les arguments passés au script
args = p.parse_args()

cfg_keys = None
if args.legend_based_on is not None:
    cfg_keys = args.legend_based_on.split(";")  # list[str]

exclude_from_curves = None
if args.exclude_from_curves is not None:
    # transform an str with lists of lists of the form '[k1=v1;...;kN=vN],[k1=v1;...;kN=vN],...' , each list separated by ',', in a list of dictionnaries
    exclude_from_curves = args.exclude_from_curves.replace("[", "").replace("]", "")
    exclude_from_curves = [dict(item.split("=") for item in group.split(";")) for group in exclude_from_curves.split(",")]
    
    print(exclude_from_curves)

step_name = args.step_name
PLOT.update(step=step_name, xscale=args.x_scale, xlabel=args.xlabel or step_name, ylim_zero=args.ylim_zero,
            legend_title=args.legend_title)

# Vérifier si le nombre d'arguments est correct
#if len(sys.argv) < 3:
#    print("Utilisation: python summarize_res.py chemin_vers_repertoire nom_fichier liste_col_names [group_params] \n goup_params une liste d'attributs séparés par des ';'. si pas spécifié, on groupe tout. sinon on fait les stats en groupant selon tous les noms de params non spécifiés dans cette liste (exemple group='seed', goupe les données par nuplets de params aux valeurs similaires sauf sur les differentes seeds qui sont regroupées) ")
#    sys.exit(1)

# Chemin du répertoire contenant les fichiers CSV (argument du programme)
repertoire = args.dir

nom_fichier=args.resfile

col_names=args.col_names                   # nom de colonnes d'intérêt séparés par des ;
col_names = col_names.split(";")


output_dir=Path(repertoire)/f"summaries/{nom_fichier}"
output_dir.mkdir(parents=True, exist_ok=True)
output_dir_curves=Path(repertoire)/f"summaries/recent_curves"
output_dir_curves.mkdir(parents=True, exist_ok=True)

group=args.group_stats
divide=args.divide_stats

divisions_vals=None
if divide is not None: 
    divides=divide.split(";")
    filepath = os.path.join(repertoire, "configs.csv")
    if os.path.exists(filepath):
        df = pd.read_csv(filepath, keep_default_na=False)
        #df['config'] = df['config'].fillna('null')
        # Obtention des configurations avec des valeurs similaires dans les colonnes spécifiées dans 'divides'
        col_divides = [col for col in df.columns if col in divides]
        #similar_divisions = df.groupby(col_divides)['config'].unique().reset_index()
        #print("similar_divisions=",similar_divisions)
        #similar_divisions = similar_divisions.iloc[:, -1].tolist()   #apply(lambda x: ','.join(str(x))).reset_index()
        # Groupement et récupération des configs
        grouped = df.groupby(col_divides)['config'].unique().reset_index()
        #print("grouped =",grouped )
        # Structure similaire à ton code précédent : liste de listes de configs
        #similar_divisions = grouped['config'].apply(lambda x: x.tolist()).tolist()
        similar_divisions = grouped.iloc[:, -1].tolist()  # apply(lambda x: ','.join(str(x))).reset_index()

        #print(f"similar_divisions = {similar_divisions}")
        print(f"indexs de jobs de configs à traiter dans la même division :{similar_divisions}")
        # Nouvelle structure parallèle : chaîne des valeurs communes des colonnes de groupement
        divisions_vals = grouped[col_divides].apply(lambda row: "_".join(str(col)+"="+str(row[col]) for col in col_divides),
                                                axis=1).tolist()
        print(f"divisions_vals = {divisions_vals}")
        output_dir=output_dir/f"divide_by_{divide}"
        output_dir.mkdir(parents=True, exist_ok=True)
    else:
        divide=None
        print(f"Fichier {filepath} absent, on ne divise pas.")

if group is not None:
    
    filepath = os.path.join(repertoire, "configs.csv")
    if os.path.exists(filepath):

        df = pd.read_csv(filepath, keep_default_na=False)
        #df['config'] = df['config'].fillna('null')
        groups=group.split(";")
        groups.append("config")

        # Obtention des configurations avec des valeurs similaires dans les colonnes non spécifiées dans 'groups'
        non_groups = [col for col in df.columns if col not in groups]
        print("df=",df)
        #print("df grouped by=", df.groupby(non_groups)['config'])
        similar_configs = df.groupby(non_groups)['config'].unique().reset_index()   #
        print("similar_configs:",similar_configs)
        similar_configs = similar_configs.iloc[:, -1].tolist()   #apply(lambda x: ','.join(str(x))).reset_index()
        print(f"indexs de jobs de configs à grouper :{similar_configs}")
        output_dir=output_dir/f"group_by_{group}"
        output_dir.mkdir(parents=True, exist_ok=True)
    else:
        group=None
        print(f"Fichier {filepath} absent, on groupe tout.")



############ Lucas : match jobs num to jobs config
job_dirs = {}  # numB -> set of full paths to "<numA>_<numB>"
############ Lucas



# Liste pour stocker les chemins des fichiers CSV
chemins_fichiers = {}

# Parcourir récursivement le répertoire et trouver les fichiers CSV
for dossier_parent, _, fichiers in os.walk(repertoire):
    for fichier in fichiers:
        #print(fichier)
        if fichier.endswith('.csv') and fichier.startswith(nom_fichier):
            # = os.path.basename(dossier_parent)
            rel_path = os.path.relpath(dossier_parent, repertoire)
            repertoire_parent = rel_path.split(os.sep)[1] if os.sep in rel_path else None

            if "_" in repertoire_parent:
                # Récupérer ce qu'il y a après le "_"
                num = repertoire_parent.split("_")[1]
                if num.isdigit():
                    num=int(num)
                    

                    ############ Lucas : match jobs num to jobs config
                    # Find the directory named "<numA>_<numB>" above dossier_parent (robust to nesting)
                    job_dir = None
                    p = Path(dossier_parent)
                    for parent in [p, *p.parents]:
                        m = re.fullmatch(r"(\d+)_(\d+)", parent.name)
                        if m and int(m.group(2)) == num:
                            job_dir = parent
                            break

                    if job_dir is None:
                        job_dir = p  # fallback if pattern wasn't found

                    job_dirs.setdefault(num, set()).add(str(job_dir.resolve()))
                    ############ Lucas


                    chemins_fichiers[num]=os.path.join(dossier_parent, fichier)
                else:
                    print(f"Erreur : Le répertoire parent  {dossier_parent} de nom {repertoire_parent} contient un '_' qui devrait permettre de retrouver le numero du job, mais {num}  n'est pas un entier, il est ignoré.")
                #print("Ce qu'il y a après le '_' dans le répertoire parent:", nom_repertoire_parent)
            else:
                print(f"Erreur : Le répertoire parent  {dossier_parent} de nom {repertoire_parent} ne contient pas de '_', il est ignoré.")



############ Lucas : match jobs num to jobs config
def get_by_path(d, key: str):
    """Support dotted keys like 'a.b.c'."""
    cur = d
    for part in key.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur

job_params = {}

"""
if cfg_keys:
    for num, dirs in job_dirs.items():
        job_dir = Path(sorted(dirs)[0])
        conf_path = job_dir / "setter_conf.yaml"

        conf = {}
        if conf_path.exists():
            with open(conf_path, "r", encoding="utf-8") as f:
                conf = yaml.safe_load(f) or {}

        lines = []
        for k in cfg_keys:
            v = get_by_path(conf, k)
            if v is not None:
                lines.append(f"{k}={v}")
        job_params[num] = "\n".join(lines)
"""

if cfg_keys is not None or exclude_from_curves is not None:
    filepath = os.path.join(repertoire, "configs.csv")
    with Path(filepath).open("r", encoding="utf-8", newline="") as f:
        cfg_by_job = {
            int(r["config"]): {k: yaml.safe_load(v) for k, v in r.items()}
            for r in csv.DictReader(f)
        }

    for num in job_dirs:
        row = cfg_by_job.get(int(num), {})
        
        if exclude_from_curves is not None:
            for exclude_kv in exclude_from_curves:
                #print("Vérification de l'exclusion pour le job ", num)
                #print("avec les paires clé-valeur ", exclude_kv)
                #print("données du job ", row)
                if all(
                    str(row.get(k)) == str(v)
                    for k, v in exclude_kv.items()
                ):
                    print("Suppression du job ", num)
                    del chemins_fichiers[num] #excluded[num]=True
                    break

        if cfg_keys is not None: 
            job_params[num] = "\n".join(
                f"{k}={row.get(k)}" for k in cfg_keys if row.get(k) is not None
            )

    print("Job params = ",job_params)
############ Lucas





print("fichiers à traiter : ",chemins_fichiers)
if len(chemins_fichiers)==0:
    print("aucun fichier resultat, on zappe la suite.")
    sys.exit(1)




#df_concatenated = pd.DataFrame()

# faire les division
divisions=[]
if divide is not None:
    for d in similar_divisions:
        division={}
        for num in d.tolist():
            if num in chemins_fichiers: # and not num in excluded:
                division[num]=chemins_fichiers[num]
            else:
                print(f"Job {num} absent des fichiers récupérés")
        divisions.append(division)
else:
    divisions=[chemins_fichiers]


# faire les groupes
groups=[]
for d in divisions:
    div_groups=[]


    if group is not None:
        for g in similar_configs:
            group={}
            for num in g.tolist():
                if num in chemins_fichiers:
                    if num in d:
                        group[num]=chemins_fichiers[num]
                else:
                    print(f"Job {num} absent des fichiers récupérés")
            if len(group)>0:
                div_groups.append(group)
    else:
        div_groups.append(d)
    groups.append(div_groups)

print(groups)
#exit(1)

div_groups=groups

i_div=0
for groups in div_groups:
    str_div_vals=""
    if divisions_vals is not None:
        str_div_vals = divisions_vals[i_div]
    i_div+=1

    jobs_div=[str(num) for g in groups for num,_ in g.items()]
    if len(jobs_div)==0:
        print(f"nobody in division {i_div}, skip")
        continue
    if len(jobs_div)>50:
                jobs_div=jobs_div[:50]+["etc"]
    jobs_div="_".join(jobs_div)
    print("Jobs div = ",jobs_div)
    
    output_dir_div=output_dir/f"division_{i_div}_jobs_{jobs_div}"
    output_dir_div.mkdir(parents=True, exist_ok=True)
    for col_name in col_names:
        PLOT["ylabel"] = args.ylabel or col_name
        dfs=[]
        i_group=0
        groups = sorted(groups, key=lambda d: min(d.keys()))
        for g in groups:
            
            i_group+=1
            # DataFrame pour stocker les données de tous les fichiers CSV
            donnees_globales = pd.DataFrame()

            # Dictionnaire pour stocker les données individuelles des fichiers
            donnees_fichiers = {}
            donnees=[]
            jobs=""
            # Lire chaque fichier CSV, aligner les données et concaténer
            #for num,chemin_fichier in g.items():
            for num, chemin_fichier in sorted(g.items(), key=lambda x: x[0]):

                jobs+=str(num)+"_"
                df=pd.read_csv(chemin_fichier)
                
                colonnes = df.columns.tolist()

                if step_name not in colonnes:
                    raise RuntimeError(f"Step name {step_name} not in headers of the csv {chemin_fichier}")
                if col_name not in colonnes: 
                    raise RuntimeError(f"Col name {col_name} not in headers of the csv {chemin_fichier}")
                df = df[[step_name, col_name]]
                #df = df.rename(columns={'A': 'X'})
                df = df.rename(columns={df.columns[1]: chemin_fichier})
                donnees.append(df)
                #donnees_globales = pd.concat([donnees_globales, donnees], axis=1)
                chemin_relatif = os.path.relpath(chemin_fichier, repertoire)
                donnees_fichiers[chemin_relatif] = donnees
            if len(jobs)>0:
                jobs=jobs[:-1]
                donnees_globales = reduce(lambda left, right: pd.merge(left, right, on=step_name, how='outer'), donnees)



            # Vérifier si des données ont été chargées
            if donnees_globales.empty:
                print("Aucune donnée trouvée dans les fichiers CSV pour le groupe "+str(i_group)+". jobs trouvés: ",jobs,". ce groupe est ignoré.")
                continue
                #sys.exit(1)

            print(donnees_globales.head())



            # Trier les données par le numéro d'itération
            donnees_globales = donnees_globales.sort_values(by=step_name)
            df=donnees_globales
            # Trier les données par la première colonne (numéro d'itération)
            #donnees_globales = donnees_globales.sort_values(by=donnees_globales.columns[0])
            #donnees_globales = donnees_globales.sort_values(by=donnees_globales.columns[0], axis=1)

            # Calculer la moyenne par numéro d'itération
            #resume = donnees_globales.groupby(nom_colonne_iteration).agg(['mean', 'var', 'max', 'min'])
            # Calculer la moyenne, la variance, le max et le min de chaque ligne

            mean_row = df.drop(step_name, axis=1).mean(axis=1)
            var_row = df.drop(step_name, axis=1).var(axis=1)
            max_row = df.drop(step_name, axis=1).max(axis=1)
            min_row = df.drop(step_name, axis=1).min(axis=1)
            count_row = df.drop(step_name, axis=1).count(axis=1)
            # On remplace les NaN par des 0 => pas de raison d'avantager les versions qui plantent (çà se discute...)
            df = df.fillna(0)
            mean_row_nn = df.drop(step_name, axis=1).mean(axis=1)
            var_row_nn = df.drop(step_name, axis=1).var(axis=1)
            min_row_nn = df.drop(step_name, axis=1).min(axis=1)
            df.insert(1, "mean_nn", mean_row_nn)
            df.insert(2, "mean", mean_row)
            df.insert(3, "var_nn", var_row_nn)
            df.insert(4, "var", var_row)
            df.insert(5, "max", max_row)
            df.insert(6, "min_nn", min_row_nn)
            df.insert(7, "min", min_row)
            df.insert(8, "count", count_row)


            #resume = pd.concat([mean_row, var_row, max_row, min_row, df], axis=1)
            resume=df
            # Extraire la colonne 'A'
            #step = df.pop('step')

            df = df.iloc[:, :9]

            df.insert(1,'Jobs','Jobs_'+jobs) #'Jobs_'+jobs)
            df = df.rename(columns={col: col + "_" + str(i_group) if col != step_name else col for col in df.columns})
            # Ajouter une colonne avec le nom du fichier d'origine
            #df['Jobs'] = jobs
            
            #df[' '] = ''
            dfs.append(df)


            # Insérer la colonne 'A' à la première position
            #df.insert(0, step.name, step)

            #resume = donnees_globales.groupby(donnees_globales.columns[0]).agg(['mean', 'var', 'max', 'min'])
            #
            # # Ajouter les valeurs individuelles des fichiers dans le résumé
            # for chemin_relatif, donnees_fichier in donnees_fichiers.items():
            #     for colonne in donnees_fichier.columns[1:]:
            #         nom_colonne = f"{chemin_relatif}_{colonne}"
            #         resume[nom_colonne] = donnees_fichier[colonne]

            # Enregistrer le résumé dans un fichier CSV dans le même répertoire
            #filename=os.path.join(repertoire, 'resume_'+os.path.basename(repertoire)+'.csv')
            if len(jobs)>50:
                jobs=jobs[:50]+"_etc"
            #filename = os.path.join(repertoire, 'resume_colname='+col_name+ '_' + os.path.basename(repertoire) + "_"+ nom_fichier + "_jobs_"+jobs+'.csv')
            output_col = output_dir_div/f"col_{col_name}"
            output_col.mkdir(parents=True, exist_ok=True)
            filename=output_col/f"group_{i_group}_jobs_{jobs}.csv"
            
            resume.to_csv(filename,sep='\t')
            #
            # # Tracer la courbe résumé
            # plt.figure(figsize=(10, 6))
            # for colonne in resume['mean'].columns:
            #     plt.plot(resume.index, resume['mean'][colonne], label=colonne)
            #
            # plt.xlabel('Numéro d\'itération')
            # plt.ylabel('Valeur moyenne')
            # plt.title('Résumé des données')
            # plt.legend()
            # plt.grid(True)
            # plt.tight_layout()
            #
            # # Enregistrer le graphique dans le même répertoire
            # plt.savefig(os.path.join(repertoire, 'resume_plot.pdf'))
            #
            # # Afficher le graphique
            # plt.show()

            print(f"Résumé pour {col_name} enregistré dans {filename}")
            #print("Graphique du résumé enregistré dans 'resume_plot.pdf'")

        donnees_globales = reduce(lambda left, right: pd.merge(left, right, on=step_name, how='outer'), dfs)

        # On remplace les NaN par des 0 => pas de raison d'avantager les versions qui plantent (çà se discute...)
        #donnees_globales = donnees_globales.fillna(0)
        # Concaténer avec le DataFrame global
        #df_concatenated = pd.concat(dfs, axis=1)
        #filename = os.path.join(repertoire, 'resume_colname='+col_name+ '_' + os.path.basename(repertoire) +'_' + nom_fichier+ '_all.csv')
        filename=output_col/'all_groups.csv'
        donnees_globales.to_csv(filename,sep='\t')
        print(f"Résumé global pour {col_name} enregistré dans {filename}")

        # final_table.csv : last step of each group (mean / std over the jobs of the group), one line per group
        rows = []
        for c in donnees_globales.columns:
            m = re.fullmatch(r"mean_(\d+)", c)
            if not m:
                continue
            idx = int(m.group(1))
            serie = donnees_globales[[step_name, c]].dropna()
            if serie.empty:
                continue
            last = serie.index[-1]
            jobs_str = str(donnees_globales[f"Jobs_{idx}"].dropna().iloc[0])
            nums = [int(x) for x in re.findall(r"\d+", jobs_str)]
            row = {"group": idx, step_name: donnees_globales.loc[last, step_name],
                   "mean": donnees_globales.loc[last, c],
                   "std": float(np.sqrt(donnees_globales.loc[last, f"var_{idx}"])) if pd.notna(donnees_globales.loc[last, f"var_{idx}"]) else np.nan,
                   "min": donnees_globales.loc[last, f"min_{idx}"], "max": donnees_globales.loc[last, f"max_{idx}"],
                   "count": donnees_globales.loc[last, f"count_{idx}"], "jobs": jobs_str}
            if nums and job_params.get(nums[0]):
                for kv in job_params[nums[0]].splitlines():
                    k, v = kv.split("=", 1)
                    row[k] = v
            rows.append(row)
        if rows:
            final = pd.DataFrame(rows)
            sort_final = args.sort_final
            if sort_final == "auto":   # direction written by main.py in the summary.yaml of the jobs
                sort_final = "none"
                for g in groups:
                    for _, chemin in g.items():
                        fsum = Path(chemin).parent / "summary.yaml"
                        if fsum.exists():
                            with open(fsum) as fy:
                                direction = (yaml.safe_load(fy) or {}).get("direction")
                            sort_final = {"max": "desc", "min": "asc"}.get(direction, "none")
                        break
                    break
            if sort_final != "none":
                final = final.sort_values("mean", ascending=(sort_final == "asc"))
            final.to_csv(output_col/'final_table.csv', index=False)
            print(f"Table finale pour {col_name} ({str_div_vals}) :")
            print(final.drop(columns=["jobs"]).to_string(index=False))
        

        #plt.figure(figsize=(10, 6))

        #for col in donnees_globales.columns:
        #    if col.startswith("mean_"):
        #        plt.plot(donnees_globales[PLOT["step"]], donnees_globales[col], label=col)

        #plt.xlabel("Cycle")
        #plt.ylabel("Mean reward")
        #plt.title("Mean reward per cycle")
        #plt.legend()
        #plt.grid(True)

        # 🔹 Sauvegarde la figure
        #plt.savefig(output_col/"mean_curves.pdf", dpi=300, bbox_inches='tight')
        test_attack_name=f"{Path(nom_fichier).stem}_{str_div_vals}"
        plot_raw(donnees_globales, output_col/f"mean_curves_{test_attack_name}.pdf", test_attack_name=test_attack_name, job_params=job_params)
        plot_rolling_mean(donnees_globales, output_col/f"mean_curves_rolling_{test_attack_name}.pdf", job_params=job_params)
        plot_splines(donnees_globales, output_col/f"mean_curves_splines_{test_attack_name}.pdf", job_params=job_params)
        shutil.copy(output_col/f"mean_curves_rolling_{test_attack_name}.pdf", Path(output_dir_curves)/f"col_{col_name}_{test_attack_name}.pdf")




print("\n==============================")
print("Jobs_<B>  ->  <A>_<B> directory paths + selected config params")
print("==============================")

if not job_dirs:
    print("(empty)")
else:
    for num in sorted(job_dirs):
        dirs = sorted(job_dirs[num])
        print(f"\nJobs_{num}:")

        params = job_params.get(num)
        if params:
            for line in params.splitlines():
                print(f"  {line}")
        else:
            print("  (no params found)")

        for d in dirs:
            print(f"  - {d}")

        if len(dirs) > 1:
            print(f"  ! WARNING: multiple <A>_<B> directories found for Jobs_{num}")

print("\n==============================\n")
