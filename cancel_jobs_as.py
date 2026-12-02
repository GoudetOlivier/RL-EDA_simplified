import argparse
import os
import pandas as pd
import matplotlib.pyplot as plt
import sys
from functools import reduce
import subprocess

# Vérifier si le nombre d'arguments est correct
#if len(sys.argv) < 4:
#    print("Utilisation: python cancel_jobs_as.py chemin_vers_repertoire job id features_a_exclure \n", 
#          "# avec chemin le repertoire où les xps ecrivent \n",
#          "# avec job le nom du job concerné (ce qui s'affiche dans la liste squeue -u, sous JOB_ID, sans le suffixe après _) \n",
#          "# avec id l'id du job de reference de laquelle on va tirer la config pour extraire les ids des jobs qui ont les mêmes valeurs que lui \n",
#          "# avec features une chaine contenant des noms de paramètres (séparés par des ';') sur lesquels ignorer les valeurs pour grouper avec id avec suppression ")

          #" valeurs d'attributs concernées, sous la forme : param_x=val_x sep par des ','.")
#    sys.exit(1)


# Cancel (scancel) the SLURM array tasks of an xp whose configuration matches given values (from <dir>/configs.csv).
#   python cancel_jobs_as.py --dir $WORK/rl_eda/xp/<nom_xps> --job <array id> --key_vals '[adv=old;kl=full_cross],[seed=2]'
#   python cancel_jobs_as.py --dir $WORK/rl_eda/xp/<nom_xps> --job <array id> --id 12 --features 'seed'
#       (all tasks with the same configuration as task 12, whatever their seed)
# (copied from rl_adaptive_adversary, branch sylvain)

p = argparse.ArgumentParser(description="scancel des jobs d'une xp selon leur configuration")
p.add_argument("--dir", type=str, required=True, help="chemin_vers_repertoire de resultats")
p.add_argument("--job", type=str, required=True, help="job le nom du job concerné (ce qui s'affiche dans la liste squeue -u, sous JOB_ID, sans le suffixe après _)")
p.add_argument("--id", type=str, default=None, help="id du job de reference de laquelle on va tirer la config pour extraire les ids des jobs qui ont les mêmes valeurs que lui")
p.add_argument("--features", type=str, default=None, help="(uniquement si id not None) chaîne contenant des noms de paramètres (séparés par des ';') sur lesquels ignorer les valeurs pour grouper avec id avec suppression")
p.add_argument("--key_vals", type=str, default=None, help="(uniquement si id None) delete jobs with config corresponding to one list of  (key,value) pairs given as argument, formatted as '[key_a1=value_a1;key_a2=value_a2],[key_b1=value_b1;key_b2=value_b2],...', each list separated by ','")
args = p.parse_args()


# Chemin du répertoire contenant les fichiers CSV (argument du programme)
repertoire = args.dir #sys.argv[1]
job=args.job #sys.argv[2]
id=args.id #sys.argv[3]
features=args.features #sys.argv[4]
key_vals=args.key_vals

if id is None and key_vals is None:
    raise ValueError("Soit id soit key_vals doit être spécifié.")

if id is not None and key_vals is not None:
    raise ValueError("id et key_vals ne peuvent pas être utilisés ensemble.")

if features is not None and id is None:
    raise ValueError("features ne peut être utilisé que si id est spécifié.")

if key_vals is not None and features is not None:
    raise ValueError("features et key_vals ne peuvent pas être utilisés ensemble.")



filepath = os.path.join(repertoire, "configs.csv")
if os.path.exists(filepath):
    df = pd.read_csv(filepath)
    if id is not None:
        features=features.split(";")
        features.append("config")
        ref = df[df['config'] == int(id)]
        print(ref)
        if ref.empty:
            print("Aucune config ne correspond a la demande. Job = "+str(id)+" n'existe pas dans le fichier de configs.")
            sys.exit(1)

        ref=ref.iloc[0].to_dict()
        features=[{k:v for k,v in ref.items() if k not in features}]
    else:
        features = key_vals.replace("[", "").replace("]", "")
        features = [dict(item.split("=") for item in group.split(";")) for group in features.split(",")]
    
    print("Supprime tous les jobs dont les valeurs sont :",features)
    #features = dict(map(lambda x: x.split('='), features))

    all_ids=[]
    for lf in features: 
        # Construire la condition dynamiquement en itérant sur les éléments du dictionnaire
        condition = pd.Series(True, index=df.index)

        for cle, valeur in lf.items():
            col = df[cle]

            # Conversion automatique selon le type de la colonne
            if pd.api.types.is_numeric_dtype(col):
                valeur = pd.to_numeric(valeur, errors="coerce")
            elif pd.api.types.is_bool_dtype(col):
                valeur = str(valeur).lower() in ("true", "1", "yes")
            else:
                valeur = str(valeur)
            
            condition &= (df[cle] == valeur)

        resultat = df.loc[condition, "config"]
        print(resultat)
        ids = resultat.tolist() #.pop(resultat.columns[0]).tolist() #resultat.iloc[:, 0].tolist()
        all_ids.extend(ids)

    ids=all_ids

    #print("ceci supprimera tous les jobs d'indentifiants : ",ids,". Continuer ?")
    confirmation = input(
        f"ceci supprimera tous les jobs {job} d'indentifiants : {ids}. Continuer ? (Oui/Non): ").strip().lower()

    # Vérifier la réponse de l'utilisateur
    if confirmation == 'oui' or confirmation == 'o':
        # Exécuter la commande bash avec l'ID
        for id in ids:
            commande_bash = "scancel "+job+"_"+str(id)
            print(commande_bash)
            subprocess.run(commande_bash, shell=True)

else:

    print("Fichier ",filepath," non trouvé.")