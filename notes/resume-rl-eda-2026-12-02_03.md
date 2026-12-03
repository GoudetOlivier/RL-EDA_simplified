# Résumé — RL-EDA, branche `launcher-hydra` (2–3 déc. 2026)

Sources : sessions Claude Code « Clone RL-EDA et checkout branche launcher hydra » (session lancée sur la machine locale, puis reprise dans le cloud).

## Notations

- $n = 256$ : nombre de variables binaires ; $K = 4$ : paramètre d'épistasie des instances NK ; $f$ : fitness NK (score dans $[0,1]$).
- $\lambda = 10$ : taille de la population ; $x^{(i)} \in \{0,1\}^n$, $i = 1,\dots,\lambda$ : les individus, évalués par $f$ ; $A_i$ : leur avantage.
- $E = 50$ (`nb_train`) : nombre d'époques par mise à jour.
- $\pi_\theta$ : générateur autorégressif en cours d'entraînement ; $\pi_{\theta^t}$ (ou $\pi_{\text{old}}$) : générateur gelé au début de la mise à jour.
- $\sigma_G$, $\sigma_T$ : ordres de génération et d'entraînement des variables. `sigma` ($\sigma$) = ordre aléatoire retiré à chaque tirage ; `delta` ($\delta$) = ordre fixe. Une config d'ordre est notée $(\text{gen}, \text{train})$.
- $c^T_{ik}$ : contexte (variables déjà fixées) de la variable $k$ de $x^{(i)}$ selon $\sigma_T$ ; $\mathrm{KL}_k(c) = \mathrm{KL}\big(\pi_{\theta^t}(\cdot \mid c)\,\|\,\pi_\theta(\cdot \mid c)\big)$.
- $\pi(x \mid \sigma) = \prod_{k=1}^n \pi(x_k \mid c^\sigma_k)$ : vraisemblance jointe de $x$ sous l'ordre $\sigma$ ; $R = \pi_\theta(x \mid \sigma_T) / \pi_{\theta^t}(x \mid \sigma_G)$ : ratio de séquence.
- $\beta$ : poids de la KL ; $\gamma$ (`distill_gamma`) : poids de la distillation ; $M$ (`distill_M`) : nombre de séquences de distillation par mise à jour.
- Surrogates : `ratio_gen` $= \pi_\theta(x\mid\sigma_T)/\pi_{\theta^t}(x\mid\sigma_G)$ ; `ratio_train` $= \pi_\theta(x\mid\sigma_T)/\pi_{\theta^t}(x\mid\sigma_T)$ ; `log` $= \log \pi_\theta(x\mid\sigma_T)$.
- KL : `full_*` = KL exacte par variable, sommée sur les valeurs ; `k1_*` = estimateur $\log\pi_{\theta^t}(x) - \log\pi_\theta(x)$ sur les individus tirés. Suffixe : contextes utilisés (`cross` = $\pi_{\theta^t}$ en $\sigma_G$ vs $\pi_\theta$ en $\sigma_T$ ; `gen` = $\sigma_G$ ; `train` = $\sigma_T$).
- Avantages : `old` (utilité de référence), `ties` (gestion des égalités, proche d'IGO), `ties_pos` ($\max(U,0)$, avantages négatifs coupés).
- Erreur standard (ES) du score moyen d'un job : $\approx 0{,}002$ (100 runs = 10 instances × 10 restarts, seed 0).

## 1. Infrastructure

- Dépôt : `slamprier/RL-EDA_simplified`, branche `launcher-hydra`. Local : `/media/slamprier/datapart/projets/RL-EDA_simplified`.
- Jean Zay : clone dans `$WORK/RL-EDA_simplified` (référence code + instances) ; venv `$WORK/envs/rl_eda` (python/3.12.7, torch 2.5.0 cu124, hydra, pandas, scipy, nevergrad) ; sorties dans `$WORK/rl_eda/xp/<nom>/` (`configs.csv`, `submit.slurm`, `logs/`, `results/<jobid>_<i>/`).
- Lancement : `bash launcher.sh fig2 --gputype v100 --param_grid grids/param_grid_fig2.sh` (`--dry` pour vérifier). QOS `qos_gpu-t3`, compte `kni@v100`, 20 h, array `%90`.
- `git fetch` depuis Jean Zay passe par le proxy IDRIS, uniquement dans un shell de login.
- Le `.bashrc` de Jean Zay affiche « Chargement d'alias… » en non interactif, ce qui casse `scp`/`rsync`. Correctif : entourer l'`echo` de `[[ $- == *i* ]]`.
- Suivi : `ssh -t -o ClearAllForwardings=yes jeanzay 'tail -f $WORK/rl_eda/xp/fig2/logs/*.out'`.
- Les grilles fig2 et distill tournent en `config_base` (réseau partagé), **pas** en `config_paper_standard` (un réseau par variable) comme l'indique le README pour fig2. Les conclusions ci-dessous valent pour la version à paramètres partagés.

## 2. Grille fig2 (job 1131793, 132 tâches, V100)

Toutes terminées sans erreur (≈ 40–80 min/tâche sur V100, contre ≈ 1,3 s/éval en local sur RTX 5000 → run local arrêté ; 4 jobs locaux gardés dans `/media/slamprier/datapart/projets/xp/fig2/`). Local et Jean Zay donnent les mêmes courbes à nombre d'évaluations égal (écart à la 3ᵉ décimale, non-déterminisme CUDA).

Figures : `fig2/` (54 figures), `fig2_kl/` (9), `curve/`, `recent_curves/`, `final_table.csv` ; copie locale dans `/media/slamprier/datapart/projets/xp/fig2_jz/summaries/`.

### 2.1 KL

Score final, $\text{train} = \sigma$, moyenne sur adv :

| gen | surrogate | full_cross | full_gen | full_train |
|---|---|---|---|---|
| $\sigma$ | ratio_gen | **0,731** | 0,636 | 0,689 |
| $\sigma$ | ratio_train | **0,734** | 0,713 | 0,729 |
| $\sigma$ | log | 0,702 | 0,633 | 0,702 |
| $\delta$ | ratio_gen | 0,655 | 0,632 | **0,691** |
| $\delta$ | ratio_train | 0,676 | 0,699 | **0,717** |
| $\delta$ | log | 0,688 | 0,687 | **0,707** |

- `full_gen` est le moins bon. Avec $\text{gen}=\sigma$, `full_cross` gagne (nettement avec `ratio_gen`, +0,005 seulement avec `ratio_train`) ; avec $\text{gen}=\delta$, `full_train` gagne.
- **k1 : toutes les variantes plafonnent à 0,55–0,57.** Pas de bug d'implémentation (signe correct, Adam avec `maximize=True`, donc `global_loss` est un objectif maximisé). Cause : $\log\pi_{\theta^t}$ est constant en $\theta$, donc le terme $-\beta\,\mathrm{k1}$ revient à maximiser $\beta \cdot \frac{1}{\lambda}\sum_i \log\pi_\theta(x^{(i)})$, la vraisemblance non pondérée des $\lambda = 10$ individus, optimisée $E = 50$ fois sur le même batch. Son optimum est la loi empirique de la population, pas $\pi_\theta = \pi_{\theta^t}$ → effondrement de l'entropie (distance de Hamming ≈ 31 dès 100 évals, contre ≈ 97 avec full). Équivaut aussi à pondérer chaque individu par $A_i + \beta$.
- Alternatives par échantillons, minimales en $R = 1$ : $\mathrm{k3} = R - 1 - \log R$ (instable : $\log R$ somme $n = 256$ termes, à clipper ou normaliser) et $\mathrm{k2} = \tfrac12 (\log R)^2$ (plus stable). Pour `cross`, seul le ratio de séquence $R$ a un sens (les ratios par variable comparent des conditionnelles dans des contextes différents).

### 2.2 Surrogate

Avec $\text{train} = \sigma$ (seul cas où `ratio_gen` ≠ `ratio_train` ; avec $\text{train}=\delta$, $\sigma_T = \sigma_G$ et les deux surrogates, ainsi que les trois `full_*`, coïncident) :

| gen | KL | ratio_gen | ratio_train | log |
|---|---|---|---|---|
| $\sigma$ | full_cross | 0,731 | **0,734** | 0,702 |
| $\sigma$ | full_train | 0,689 | **0,729** | 0,702 |
| $\sigma$ | full_gen | 0,636 | **0,713** | 0,633 |
| $\delta$ | full_cross | 0,655 | 0,676 | **0,688** |
| $\delta$ | full_train | 0,691 | **0,717** | 0,707 |
| $\delta$ | full_gen | 0,632 | **0,699** | 0,687 |

- **`ratio_train` est meilleur ou égal dans 18 paires sur 18** (17 victoires, 1 égalité), ce qui va dans le sens de la théorie.
- Sur la meilleure config ($(\sigma,\sigma)$ + `full_cross`) : 0,7453 contre 0,7407, écart ≈ 1,3 ES de la différence → non significatif.
- `ratio_gen` ne marche bien qu'avec `full_cross` (couple cohérent : même paire de contextes). `ratio_train` reste entre 0,71 et 0,73 quelle que soit la KL.

### 2.3 Avantage

- `ties` ≡ `old` : écart moyen −0,0006, 17 paires sur 22 à moins de 0,002. La fitness NK est continue, donc il n'y a quasiment jamais d'égalité parmi 10 individus. `ties` ne pourrait différer que sur une fitness à plateaux.
- `ties_pos` : −0,02 en moyenne, moins bon dans 17 paires sur 22 ; sur la meilleure config, 0,745 → 0,710. Couper les avantages négatifs supprime le signal qui repousse les mauvais individus.
- Pour le papier : `old` ou `ties` indifféremment (`ties` plus propre en théorie, proche d'IGO) ; écarter `ties_pos`.

### 2.4 Ordres

- $(\sigma,\sigma)$ ≈ 0,74 ; $(\delta,\sigma)$ ≈ 0,73 ; $(\delta,\delta)$ ≈ 0,64 (apprend vite puis s'effondre, diversité → 0) ; $(\sigma,\delta)$ ≈ 0,60.
- $(\sigma,\delta)$ : la diversité reste à 105–115 (≈ 128 pour l'uniforme), donc le modèle n'apprend presque pas. **Hypothèse non testée** : chaque individu est réentraîné uniquement dans le contexte de son ordre de génération ; le réseau ajuste des conditionnelles propres à ces 10 contextes, qui ne réapparaîtront pas (≈ $256!$ ordres), sans bouger les marginales. $(\sigma,\sigma)$ voit chaque $x_k$ dans 50 contextes différents, ce qui force des conditionnelles valables quel que soit l'ordre (entraînement order-agnostic, comme MADE).
- Tests proposés : log-vraisemblance des élites avec leur masque de génération vs un masque aléatoire ; entropie moyenne des probabilités de génération au fil des générations (attendue ≈ $\log 2$ pour $(\sigma,\delta)$).

**Meilleure config fig2 : $(\sigma,\sigma)$ + `ratio_train` + `full_cross` + `old`/`ties` → 0,745.**

### 2.5 Seeds

Une seed de plus n'apporte presque rien : chaque job compte déjà 100 runs ; écart-type d'un run ≈ 0,014 ; ES ≈ 0,0014 (runs indépendants) à 0,002 (instances comme unités). Ce qui manque est la diversité de problèmes : autres $K$, autres $n$, QUBO.

## 3. Distillation sur l'ordre (nouvelle option)

### 3.1 Objectif

À l'époque $e$, avec $\mathcal B_e$ le paquet de $\lambda$ séquences de distillation utilisé à cette époque :

$$
\mathcal L_e(\theta) = \text{surrogate} \;-\; \beta\,\frac{1}{\lambda n}\sum_{i=1}^{\lambda}\sum_{k=1}^{n}\mathrm{KL}_k\big(c^T_{ik}\big) \;+\; \gamma\,\frac{1}{\lambda n}\sum_{m \in \mathcal B_e}\sum_{k=1}^{n}\log\pi_\theta\big(x^{(m)}_k \mid c^T_{mk}\big)
$$

- Deuxième terme = `full_train` (région de confiance).
- Troisième terme : $x^{(m)} \sim \pi_{\theta^t}(\cdot \mid \sigma^{(m)}_G)$, séquences **neuves**, non évaluées par $f$, avec $\sigma^{(m)}_G$ aléatoire ; $c^T_{mk}$ = contexte de la variable $k$ de $x^{(m)}$ selon un ordre $\sigma_T$ retiré à chaque époque. C'est un k1_cross à l'échelle de la séquence, mais sur des échantillons neufs, sans décalage des avantages, et avec son propre poids $\gamma$. Avec $\gamma = 0$, on retrouve exactement `full_train`.
- En espérance, le terme vaut $\mathbb E_{\sigma_G,\sigma_T}\,\mathbb E_{x \sim \pi_{\theta^t}(\cdot\mid\sigma_G)}\big[\log\pi_\theta(x\mid\sigma_T)\big]$ (avec $\sigma_G$, $\sigma_T$ uniformes et indépendants sur les permutations). Il est maximal quand $\pi_\theta(\cdot\mid\sigma_T) = \mathbb E_{\sigma_G}\big[\pi_{\theta^t}(\cdot\mid\sigma_G)\big]$ pour tout $\sigma_T$ : un modèle invariant à l'ordre, sans pousser vers l'indépendance des variables.
- Implémentation : au début de la mise à jour, $B = \lceil M/\lambda \rceil$ paquets sont tirés et restent fixes ; l'époque $e$ prend $\mathcal B_{(e \bmod B)+1}$. Chaque séquence sert $E\lambda/M$ fois (5 fois avec $M = 100$, une fois avec $M = 500$). La normalisation est $\frac{1}{\lambda n}$ et non $\frac1M$ : $M$ ne change pas le poids du terme, seulement la réutilisation (diviser par $M$ donnerait un poids effectif $\gamma\lambda/M$).
- Diagnostics (`diagnostics=true`, colonnes de `curve.csv`, état du RNG sauvegardé puis restauré) :
  - `order_kl` : estimation k1 de $\mathrm{KL}\big(\pi_\theta(\cdot\mid\sigma_1)\,\|\,\pi_\theta(\cdot\mid\sigma_2)\big)$ en nats par séquence, avec $x \sim \pi_\theta(\cdot\mid\sigma_1)$ et $\sigma_1,\sigma_2$ deux ordres aléatoires indépendants ; vaut 0 pour un modèle invariant à l'ordre.
  - `ctx_tv` : distance en variation totale entre $\pi_\theta(\cdot\mid c_1)$ et $\pi_\theta(\cdot\mid c_2)$, moyennée sur les variables ($c_1$, $c_2$ : contextes de la variable sous $\sigma_1$, $\sigma_2$) ; vaut 0 pour un modèle à variables indépendantes.
- Commits sur `launcher-hydra` : 2d301ec (option), b3da563 (grille `grids/param_grid_distill.sh`), dd10833 / 242ff80 / 4cdf980 / c1c7bc2 (README : options, tableau corrigé, formules en LaTeX, rôle de $M$), 86357ac (`scripts/plot_distill.py`).

### 3.2 Grille distill (job 1143797, 12 tâches, V100)

$(\sigma,\sigma)$, `adv=ties`, `config_base`, $M = 100$, `diagnostics=true`, $\gamma \in \{0;\,0{,}3;\,1;\,3\}$.

Score final (10 000 évals) :

| surrogate + KL | $\gamma=0$ | $\gamma=0{,}3$ | $\gamma=1$ | $\gamma=3$ |
|---|---|---|---|---|
| ratio_gen + full_cross | 0,741 | **0,751** | 0,741 | 0,707 |
| ratio_train + full_cross | 0,745 | **0,748** | 0,740 | 0,705 |
| ratio_train + full_train | 0,738 | **0,751** | 0,744 | 0,710 |

Score à 5 000 évals :

| surrogate + KL | $\gamma=0$ | $\gamma=0{,}3$ | $\gamma=1$ | $\gamma=3$ |
|---|---|---|---|---|
| ratio_gen + full_cross | 0,646 | 0,669 | **0,739** | 0,706 |
| ratio_train + full_cross | 0,669 | 0,709 | **0,738** | 0,705 |
| ratio_train + full_train | 0,681 | 0,631 | **0,739** | 0,709 |

- La distillation accélère surtout la convergence : $\gamma = 1$ atteint ≈ 0,74 dès 4 000–5 000 évals.
- Tous les $\gamma > 0$ finissent concentrés sur un point (Hamming finale ≈ 1,3–1,7, contre 13–26 sans distillation) ; le plafond baisse quand $\gamma$ augmente.
- Au budget complet, $\gamma = 0{,}3$ gagne +0,010 et +0,013 (3–4 ES) sur deux couples ; +0,003 (bruit) avec ratio_train + full_cross.
- `order_kl` à 1 000 évals : 2,9 → 1,6 → 1,0 → 0,23 quand $\gamma$ augmente ; 0 en fin de run pour $\gamma > 0$ (trivial pour un modèle dégénéré).
- Sans distillation, `full_cross` rend déjà le modèle cohérent entre ordres (`order_kl` ≈ 0,1–3 nats, contre 10–30 avec `full_train`).
- Coût : ×2 à ×3 en temps (2,2–3,5 h par job contre 0,8–1,3 h).
- Sorties : `$WORK/rl_eda/xp/distill/` ; local : `/media/slamprier/datapart/projets/xp/distill_jz/` (`distill_curves.png`, `summaries/distill/`).

## 4. À faire

- `git pull` dans `$WORK/RL-EDA_simplified` sur Jean Zay pour récupérer `scripts/plot_distill.py` (86357ac).
- Option `distill_every` (distiller une époque sur $k$) proposée, non implémentée.
- Pistes non lancées : autres $(n, K)$ ou QUBO ; tests de l'hypothèse $(\sigma,\delta)$ (log-vraisemblance avec masque de génération vs aléatoire, entropie) ; k2/k3 de séquence ; refaire fig2 en `config_paper_standard`.
- Corriger le `.bashrc` de Jean Zay (test `[[ $- == *i* ]]`).
