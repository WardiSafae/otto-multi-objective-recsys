# OTTO – Multi-Objective Recommender System

> Solution à la compétition Kaggle **[OTTO – Multi-Objective Recommender System](https://www.kaggle.com/competitions/otto-recommender-system)** :
> prédire, à partir du début d'une session e-commerce, les prochains **clics**, **ajouts au panier** et **commandes**.

| En bref | |
|---|---|
| **Résultat (soumission tardive, v0.4.1)** | **0,54718 (privé) / 0,54858 (public)** |
| **Méthode** | graphes de co-visitation + embeddings item2vec pour générer des candidats, puis mélange linéaire de scores dont les poids sont réglés sur des sessions disjointes |
| **Pas de modèle appris** | chaque composant est évalué par une ablation avec intervalles de confiance |
| **Données** | 12,9 M de sessions d'entraînement (216,7 M d'événements), 1,67 M de sessions de test |
| **Code** | Python (pandas, numpy, pyarrow, gensim), 20 tests unitaires, notebook Kaggle prêt à lancer |

### Table des matières

1. [Formulation du problème](#1-formulation-du-problème)
2. [Architecture de la solution](#2-architecture-de-la-solution)
3. [Approche et justification des choix](#3-approche-et-justification-des-choix)
4. [Workflow d'exécution](#4-workflow-dexécution)
5. [Mise en œuvre (fichier – rôle – mécanisme)](#5-mise-en-œuvre-fichier--rôle--mécanisme)
6. [Choix des hyperparamètres et paramètres fixés](#6-choix-des-hyperparamètres-et-paramètres-fixés)
7. [Résultats et interprétations](#7-résultats-et-interprétations)
8. [Limites et améliorations](#8-limites-et-améliorations)
9. [Conformité au règlement](#9-conformité-au-règlement)
10. [Guide de réutilisation du dépôt](#10-guide-de-réutilisation-du-dépôt)
11. [Données, licence et crédits](#11-données-licence-et-crédits)

---

## 1. Formulation du problème

**Contexte.** OTTO est le plus grand site de vente en ligne allemand. La compétition demande un système de recommandation *multi-objectifs* : à partir des événements observés au début d'une session, prédire ce qui se passe **après** le point de troncature. La compétition est terminée (clôture le 31 janvier 2023) ; les soumissions tardives restent possibles et sont évaluées.

**Données.**

| Fichier | Contenu | Volume |
|---|---|---|
| `train.jsonl` | sessions complètes | 12 899 779 sessions, 216,7 M d'événements, 11,3 Go |
| `test.jsonl` | sessions tronquées à un instant aléatoire | 1 671 803 sessions, 6,9 M d'événements, 0,4 Go |
| `sample_submission.csv` | exemple de format | 5 015 409 lignes |

Un événement est un triplet `(aid, ts, type)` : identifiant de l'article, horodatage Unix (ms) et type ∈ {`clicks`, `carts`, `orders`}.

**Tâche.** Pour chaque session de test et pour chacun des trois types, produire une liste ordonnée d'au plus **20 articles** qui surviendront après la troncature.

| Type | Vérité terrain |
|---|---|
| `clicks` | le **prochain** article cliqué (un seul) |
| `carts` | **tous** les articles ajoutés au panier après la troncature |
| `orders` | **tous** les articles commandés après la troncature |

**Métrique.** Recall@20 par type, puis moyenne pondérée :

```
score = 0,10 · R_clics + 0,30 · R_paniers + 0,60 · R_commandes
R_type = Σ_sessions |prédits ∩ vérité terrain| / Σ_sessions min(20, |vérité terrain|)
```

Le rappel est micro-moyenné (les sessions riches en cibles pèsent davantage) ; **les commandes comptent pour 60 %**.

**Format de soumission.** Un CSV `session_type,labels` : une ligne par couple (session, type), soit 1 671 803 × 3 = 5 015 409 lignes, et au plus 20 identifiants séparés par des espaces.

**Difficultés.**

1. Sessions **courtes et anonymes** : pas de profil utilisateur, peu d'historique.
2. Catalogue de l'ordre du million d'articles : impossible de scorer tout le catalogue pour chaque session.
3. **Trois objectifs** de sémantiques différentes (explorer, mettre de côté, acheter) avec des poids très inégaux.
4. Volume : 11 Go de JSONL, à traiter avec une mémoire et un temps de calcul bornés (CPU Kaggle).

---

## 2. Architecture de la solution

![Architecture de la solution](figures/architecture.png)

*Source LaTeX : [`figures/architecture.tex`](figures/architecture.tex) — compilation : `pdflatex architecture.tex`, puis, pour un PNG : `pdftoppm -png -r 200 -singlefile architecture.pdf architecture`.*

**Lecture de la figure.**

| Couche | Entrée | Sortie | Code |
|---|---|---|---|
| Données | JSONL bruts | parquet à types compacts | `data.py` |
| 1. Sources de candidats | événements (train, ou train + test observé) | six graphes « article → voisins pondérés » | `covisitation.py`, `embeddings.py` |
| 2. Profil de session et candidats | début de session + graphes | une table de candidats avec un score par source | `candidates.py` |
| 3. Score par objectif | scores de sources + poids | top-20 par session et par type | `scoring.py` |
| Réglage | cache des candidats + vérité terrain | poids du mélange (`weights.json`) | `tune.py` |
| Évaluation / sortie | prédictions | ablation, couverture, IC / `submission.csv` | `metrics.py`, `submission.py` |

Les deux modes partagent les couches 1 à 3 : ce qui est validé est exactement ce qui est soumis. En `validate`, les graphes sont construits sur les trois premières semaines du train ; en `predict`, sur tout le train **plus** les événements observés du test (ce sont des entrées, pas des cibles).

---

## 3. Approche et justification des choix

### 3.1 Idée générale

Les sessions n'ont pas d'identité d'utilisateur : le signal disponible est (a) **ce que la session a déjà fait** et (b) **ce que les autres sessions ont fait avec les mêmes articles**. La solution génère donc des **candidats** à partir de graphes de voisinage, puis les **ordonne** par un mélange linéaire de scores. Aucun modèle n'est entraîné : chaque décision est lisible et peut être testée par ablation.

### 3.2 Décisions de conception

| Décision | Justification | Statut |
|---|---|---|
| **Co-visitation** (graphes article–article) | la session joue le rôle de l'utilisateur ; méthode peu coûteuse, explicable, adaptée au volume | pratique publique |
| **Un graphe par type de relation** : `browse` (24 h), `cart` (24 h, voisin pondéré par son type), `buy` (paniers/commandes, 14 jours) | navigation, intention d'ajout et co-achat n'ont pas la même sémantique ; mélanger noie le signal d'achat, rare, dans la navigation, abondante | hypothèse testée : **non confirmée** (§7.2) |
| **Graphe dirigé `next`** (A puis B), poids 1/écart de position | on prédit le *prochain* événement : les graphes symétriques mélangent « avant » et « après » ; le successeur immédiat pèse le plus | mesuré (§7.3) |
| **Normalisation par la popularité** (`browse_n`) : `w / (deg_sortant(x)^0,5 · deg_entrant(y)^0,5)` | sans elle, les meilleurs voisins sont les best-sellers, liés à presque tout ; avec 0,5 on obtient une similarité de type cosinus | mesuré (§7.3) |
| **Embeddings item2vec** (`i2v`) : Word2Vec skip-gram, session = phrase | relie des articles jamais vus ensemble mais qui apparaissent dans des contextes proches, ce que la co-visitation (co-occurrence directe) ne capture pas | mesuré (§7.3) |
| **Profil de session pondéré** : `0,85^âge × poids du type` (clic 1, panier/commande 3) | l'intention dérive (le dernier article est le meilleur indice) ; un panier ou une commande est un signal plus fort qu'un clic | choix de conception |
| **Les articles déjà vus sont des candidats** | on revient souvent sur un article déjà consulté, surtout pour les clics et les commandes | mesuré (`history_only`, §7.2) |
| **Scores normalisés par session** (max = 1) | rend les sources comparables entre elles et indépendantes du volume de données (3 semaines en validation, 4 en test) | choix de conception |
| **Mélange linéaire** | chaque poids se lit comme une importance relative : défendable et explicable | choix de conception |
| **Réglage des poids par `tune`** (réglage sur une moitié des sessions de validation, contrôle sur l'autre) | l'ablation montre que les poids par défaut sont mal spécifiés ; un réglage sur sessions disjointes mesure le gain honnêtement | mesuré (§7.5) |
| **Validation temporelle** (dernière semaine du train, sessions tronquées au hasard) | imite le test (qui suit le train dans le temps) et évite de laisser fuiter l'avenir | choix de méthode |
| **Complétion par les articles populaires** | garantit 20 articles distincts par ligne sans coût | choix de conception |

### 3.3 Alternatives écartées

- **Réseau de neurones / modèle de séquence** : coût de calcul élevé sur 216 M d'événements et peu d'explicabilité ; piste d'extension (§8).
- **Reranker appris (LightGBM)** : essayé en exploration (hors dépôt) ; gain de précision réel en validation locale mais complexité plus grande et pas de soumission ; le choix de ce dépôt est l'explicabilité (§7.6, §8).

---

## 4. Workflow d'exécution

```
prepare  ->  validate (+ cache)  ->  tune  ->  predict  ->  submission.csv  ->  dépôt sur Kaggle
```

| # | Étape | Commande | Entrée → sortie | Durée mesurée (CPU Kaggle) |
|---|---|---|---|---|
| 1 | Conversion | `python -m otto.cli prepare --raw-dir <OTTO> --parquet-dir data/parquet` | JSONL → parquet (1,8 Go) | ≈ 9 min |
| 2 | Validation | `python -m otto.cli validate --parquet-dir data/parquet --cache-dir cache --train-every 4` | parquet → `reports/metrics.json` + cache (graphes, candidats) | ≈ 33 min (1/4 des sessions) |
| 3 | Réglage des poids | `python -m otto.cli tune --cache-dir cache --out reports/weights.json` | cache → `weights.json` | quelques secondes |
| 4 | Prédiction | `python -m otto.cli predict --parquet-dir data/parquet --cache-dir cache --train-every 4 --weights reports/weights.json --out submission.csv --sample-submission <OTTO>/sample_submission.csv` | parquet → `submission.csv` | ≈ 72 min sans cache, ≈ 20 min avec les graphes en cache |
| 5 | Contrôles | cellule de contrôle du notebook | 5 015 409 lignes, 20 identifiants par ligne, aucun doublon | secondes |
| 6 | Dépôt | page « Late Submission » de la compétition | `submission.csv` → score privé / public | – |

**Exécution sur Kaggle** (aucun téléchargement de 11 Go : les données sont montées dans `/kaggle/input`) : le notebook `notebooks/run_on_kaggle.ipynb` enchaîne les étapes ci-dessus (copie du code, vérification de `gensim`, conversion ou réutilisation des parquets, `validate`, `tune`, `predict`, contrôles).

**Exécutions réalisées pour ce dépôt.**

| Version | Configuration | Temps de la validation | Temps de la prédiction |
|---|---|---|---|
| 0.2 | 3 graphes, poids par défaut, toutes les sessions | ≈ 1 h 30 | ≈ 2 h 25 |
| 0.4.1 | 6 sources, poids réglés, 1 session sur 4 | ≈ 33 min | ≈ 72 min (≈ 20 min avec cache) |

---

## 5. Mise en œuvre (fichier – rôle – mécanisme)

| Fichier | Rôle | Mécanisme |
|---|---|---|
| `src/otto/config.py` | constantes de la tâche et hyperparamètres | `TYPES`, `METRIC_WEIGHTS = {0,10 ; 0,30 ; 0,60}`, `TOP_N = 20` ; dataclass `Config` (toutes les valeurs de la section 6), modifiables en ligne de commande |
| `src/otto/data.py` | préparation des données et validation | `jsonl_to_parquet` : lecture ligne à ligne, aplatissement, `ts` en secondes (int32), un parquet par tranche de 100 000 sessions ; `load_events` / `ensure_sorted` : vérifie en O(n) que les sessions sont contiguës ; `iter_session_chunks` : blocs de sessions entières ; `make_validation_split` : coupure à `ts_max − 7 j`, sessions démarrant après, troncature uniforme dans [1, n−1], cibles = prochain clic / paniers / commandes futurs ; `sample_sessions` |
| `src/otto/covisitation.py` | graphes de co-visitation | `SPECS` (`browse`, `cart`, `buy`, `next`) ; `_chunk_pairs` : garde les 30 derniers événements de chaque session, auto-jointure sur la session, filtre fenêtre et sens (graphe dirigé), déduplique les couples par session, applique le poids (temps, type, 1/écart ou 1) ; `accumulate_pairs` : agrège par blocs, fusionne tous les 8 blocs, élague au-delà de 150 M de lignes ; `normalize_pairs` ; `_topk` : garde les 40 meilleurs voisins par article ; `build_covisitation_pair` : graphe brut et normalisé en **une seule passe** |
| `src/otto/embeddings.py` | embeddings item2vec | `_write_corpus` : une session par ligne (100 derniers événements, sessions d'au moins 2 articles) ; `train_item2vec` : `gensim.Word2Vec(corpus_file=…, sg=1, negative=5)` ; `knn_graph` : produit matriciel par blocs de 500 requêtes, `argpartition` pour les 40 plus proches par cosinus, restreint aux 200 000 articles les plus fréquents |
| `src/otto/candidates.py` | profil de session et candidats | `build_context` : construit ou recharge les graphes (cache avec **empreinte** : paramètres, taille et dates des données) ; `_hist_table` : poids `0,85^âge × type`, normalisé par session ; `_graph_scores` : `Σ hist × poids d'arête`, top-20, normalisé par session ; `build_candidates` : union (historique, sources de base, populaires, sources supplémentaires) puis une colonne de score par source ; `top_popular` : 7 derniers jours (clic 1, panier 3, commande 6) |
| `src/otto/scoring.py` | score final | `WEIGHTS` (poids par défaut), `VARIANTS` (ablation : `history_only`, `graphs_only`, `single_graph`, `final`), `load_weights`, `score` (mélange linéaire), `top_n_per_session` (tri stable), `pad_with_popular` (jointure croisée + anti-jointure pour 20 articles distincts) |
| `src/otto/tune.py` | réglage des poids | `split_halves` (rang pair / impair des sessions) ; `FastEval` : évalue un vecteur de poids en une seconde environ (`lexsort`, `reduceat`) ; `coordinate_ascent` : recherche par coordonnées sur une grille (3 passes) ; `run_tune` : réglage sur la moitié A, contrôle sur la moitié B, écart au réglage par défaut avec IC bootstrap |
| `src/otto/metrics.py` | évaluation | `recall_at_20` (micro-moyenne), `weighted_score`, `evaluate`, `candidate_coverage` (borne supérieure), `coverage_by_source`, `hits_and_cap`, `bootstrap_from_arrays` (rééchantillonnage de sessions **appariés** entre variantes) |
| `src/otto/pipeline.py` | orchestration | `run_validation` (split, graphes, candidats, ablation, couverture, bootstrap, écriture du cache) et `run_prediction` (graphes sur train + test observé, candidats par blocs, complétion, écriture) |
| `src/otto/submission.py` | fichier de soumission | `to_labels` (concatène les identifiants), `write_submission`, `check_submission` (colonnes, unicité, ≤ 20 identifiants, clés identiques à `sample_submission.csv`) |
| `src/otto/cli.py` | interface | sous-commandes `prepare`, `validate`, `tune`, `predict` ; options `--train-every`, `--extra-sources`, `--cache-dir`, `--weights`, etc. |
| `scripts/make_synthetic.py` | données synthétiques | génère un mini jeu au format OTTO (catégories d'articles, popularité en loi de puissance) pour tester sans les vraies données |
| `tests/test_otto.py` | 20 tests unitaires | métrique, poids de la métrique, co-visitation (poids d'une paire, graphe `buy`, graphe dirigé, normalisation), absence de fuite du split, complétion, top-n, poids par objectif, équivalence de `FastEval` avec la métrique officielle, bootstrap, cache de graphes, item2vec, absence de `gensim`, couverture par source, équilibre du split de `tune` |
| `notebooks/run_on_kaggle.ipynb` | exécution Kaggle | 7 cellules : code, `gensim`, parquets, validation, réglage, prédiction, contrôles |
| `figures/architecture.tex/.pdf/.png` | schéma d'architecture | source TikZ compilable avec `pdflatex` |
| `reports/` | résultats | `RESULTS.md` (provenance de chaque chiffre), `weights.json`, `metrics_v02_full.json` |
| `requirements.txt`, `pyproject.toml`, `.gitignore`, `LICENSE` | projet | dépendances, disposition `src/`, exclusion des données (règle 7.B), licence MIT |

---

## 6. Choix des hyperparamètres et paramètres fixés

> **Principe.** Seuls les **poids du mélange** ont été réglés à partir des données (`tune`, §7.5). Toutes les autres valeurs sont fixées a priori, par conception ou d'après des pratiques publiques ; **aucune recherche d'hyperparamètres** n'a été menée.

### 6.1 Paramètres de `Config`

| Paramètre | Valeur | Rôle | Justification | Statut |
|---|---|---|---|---|
| `covis_max_events` | 30 | derniers événements gardés par session pour former les paires | borne le nombre de paires par session (≤ 870 ordonnées) : coût linéaire en nombre de sessions | fixé |
| `covis_top_k` | 40 | voisins conservés par article | la matrice complète est trop grande ; seuls les voisins forts servent | fixé |
| `covis_max_rows` | 150 000 000 | seuil d'élagage intermédiaire | borne la mémoire pendant l'agrégation | fixé |
| `covis_chunk_sessions` | 50 000 | taille de bloc pour les paires | compatible avec la mémoire de Kaggle | fixé |
| `hist_len` | 20 | événements de session utilisés | l'intention dérive : les vieux événements apportent peu | fixé |
| `hist_decay` | 0,85 | décroissance par événement | poids 0,44 à 5 événements, 0,20 à 10 | fixé |
| `cand_top_n` | 20 | voisins gardés par source | autant que la taille de sortie, sans exploser le nombre de lignes | fixé |
| `n_popular_fill` / `n_popular_list` | 10 / 100 | populaires ajoutés / liste de complétion | filet de sécurité pour les sessions sans voisin | fixé |
| `chunk_sessions` | 50 000 | taille de bloc pour les candidats | mémoire | fixé |
| `pop_norm_alpha` | 0,5 | exposant de la normalisation par la popularité | 0,5 donne une similarité de type cosinus | fixé |
| `i2v_dim` | 64 | dimension des embeddings | compromis qualité / mémoire | fixé |
| `i2v_window` | 5 | fenêtre de contexte | contexte local d'une session | fixé |
| `i2v_epochs` | 3 | passes d'entraînement | compromis qualité / temps | fixé |
| `i2v_min_count` | 5 | fréquence minimale d'un article | vecteurs peu fiables en dessous | fixé |
| `i2v_max_items` | 200 000 | articles ayant des voisins | la recherche exacte est quadratique | fixé |
| `i2v_max_events` | 100 | derniers événements par session pour l'entraînement | borne la taille du corpus | fixé |
| `val_days` | 7 | durée de la période de validation | reproduit l'écart entre train et test | fixé |
| `val_sessions` | 100 000 | sessions de validation évaluées | compromis précision / temps | fixé |
| `seed` | 42 | graine aléatoire | reproductibilité | fixé |
| `train_every` | 1 (défaut) ; **4** pour la version soumise | garde 1 session de train sur k | contrainte de temps de calcul | fixé |
| `extra_sources` | `next, browse_n, i2v` | sources de candidats supplémentaires | voir §3.2 | fixé |

### 6.2 Constantes inscrites dans le code

| Constante | Valeur | Fichier |
|---|---|---|
| Fenêtres : `browse`, `cart`, `next` / `buy` | 24 h / 14 jours | `covisitation.py` |
| Poids de `browse` | `1 + 3·(ts − t0)/(t1 − t0)` (de 1 à 4 selon la date) | `covisitation.py` |
| Poids de `cart` selon le type du voisin | clic 1, panier 6, commande 3 | `covisitation.py` |
| Poids de `next` | 1/écart de position (successeur immédiat = 1) | `covisitation.py` |
| Poids de l'historique selon le type | clic 1, panier 3, commande 3 | `candidates.py` |
| Populaires | 7 derniers jours ; clic 1, panier 3, commande 6 | `candidates.py` |
| Word2Vec | skip-gram (`sg=1`), `negative=5`, tous les cœurs | `embeddings.py` |
| Grille de `tune` | {0 ; 0,25 ; 0,5 ; 1 ; 2 ; 4}, 3 passes | `tune.py` |
| Bootstrap | 300 rééchantillonnages, IC à 95 %, graine 0 | `metrics.py` |

### 6.3 Poids du mélange

| Objectif | Poids par défaut (conception) | Poids réglés par `tune` (version soumise) |
|---|---|---|
| `clicks` | hist 1,0 ; browse 0,5 | hist 1 ; browse 0,0625 ; next 0,0625 |
| `carts` | hist 0,5 ; browse 0,5 ; cart 1,0 | hist 1 ; browse 0,0625 ; cart 0,0625 ; next 0,0625 |
| `orders` | hist 0,5 ; cart 0,5 ; buy 1,0 | hist 1 ; cart 0,0625 |

Les sources non citées ont un poids nul. La grille grossière explique les valeurs 0,0625 (= 0,25 / 4).

---

## 7. Résultats et interprétations

> Tous les chiffres viennent d'exécutions sur Kaggle (CPU). Le détail et la provenance de chaque valeur sont dans [`reports/RESULTS.md`](reports/RESULTS.md). « Local » désigne la validation locale (dernière semaine du train, 100 000 sessions).

### 7.1 Récapitulatif

| Version | Configuration | Local (pondéré) | Kaggle privé / public |
|---|---|---|---|
| 0.2 | 3 graphes, poids par défaut, toutes les sessions | 0,4273 | 0,46663 / 0,46715 |
| **0.4.1** | 6 sources, poids réglés, 1 session sur 4 | ≈ 0,518 (contrôle) | **0,54718 / 0,54858** |

Les deux versions diffèrent par plusieurs facteurs à la fois (poids, sources, part des données) : le gain n'est pas attribuable à un seul. L'écart entre score privé et public est faible (0,0014 pour la version 0.4.1).

### 7.2 Ablation (version 0.2, toutes les sessions, Recall@20)

| Variante | Clics | Paniers | Commandes | Pondéré |
|---|---|---|---|---|
| `popular` | 0,0073 | 0,0062 | 0,0045 | 0,0053 |
| `history_only` | 0,3277 | 0,3089 | **0,5522** | **0,4568** |
| `graphs_only` | 0,2603 | 0,1705 | 0,1547 | 0,1700 |
| `single_graph` | 0,5053 | 0,3441 | 0,4644 | 0,4324 |
| `final` (poids par défaut) | 0,5091 | 0,3436 | 0,4556 | 0,4273 |
| couverture des candidats | 0,5395 | 0,4327 | 0,6267 | – |

**Interprétation.**

1. **La personnalisation est le facteur dominant** : de 0,005 (articles populaires) à environ 0,43.
2. **L'hypothèse « un graphe par objectif » n'est pas confirmée** : `single_graph` (un seul graphe) fait mieux que `final` (écart pondéré +0,005 avec toutes les sessions ; **+0,0215, IC à 95 % [+0,0175 ; +0,0253]** en version 0.4).
3. **L'historique de session est le signal le plus fort**, surtout pour les commandes : `history_only` obtient 0,5522 contre 0,4556 pour `final`. Presque toutes les commandes concernent des articles déjà vus ou mis au panier ; en mélangeant avec le graphe `buy` (poids 1,0 contre 0,5 pour l'historique), `final` fait passer des voisins devant des articles de l'historique.
4. **Les graphes seuls sont faibles** (0,17) : ils n'apportent de la valeur qu'en complément de l'historique, surtout pour les clics.

### 7.3 Couverture des candidats par source (version 0.4, `--train-every 4`)

La couverture est la part de la vérité terrain présente parmi les candidats : c'est une **borne supérieure** du Recall@20 pour tout classement appliqué à ces candidats.

| Sources | Clics | Paniers | Commandes | Candidats / session |
|---|---|---|---|---|
| base (historique + browse + cart + buy + populaires) | 0,5114 | 0,4153 | 0,6132 | 47,0 |
| + `browse_n` | 0,5263 | 0,4244 | 0,6176 | 56,7 |
| + `next` | 0,5265 | 0,4229 | 0,6174 | 52,2 |
| + `i2v` | 0,5294 | 0,4270 | 0,6187 | 59,5 |
| toutes les sources | 0,5504 | 0,4395 | 0,6256 | 72,9 |

**Interprétation.**

- Toutes sources confondues : +0,039 (clics), +0,024 (paniers), +0,012 (commandes) ; soit environ +0,019 sur la couverture pondérée (0,544 → 0,562), pour **+55 % de candidats**. Les gains individuels se recouvrent en partie (somme 0,022 ; ensemble 0,019).
- **`next` est la source la plus économique** : environ +5 candidats pour +0,015 de couverture des clics. `i2v` apporte le plus en valeur absolue (+0,018) mais coûte le plus (≈ +12 candidats).
- Les **commandes** (60 % du score) bougent à peine : leur cible est presque toujours déjà dans l'historique de session.

### 7.4 Ablation avec intervalles de confiance (version 0.4, `--train-every 4`)

| Variante | Pondéré | IC à 95 % | Écart apparié avec `final` |
|---|---|---|---|
| `history_only` | 0,4508 | [0,4439 ; 0,4586] | +0,0664 [+0,0602 ; +0,0717] |
| `single_graph` | 0,4059 | [0,3984 ; 0,4137] | +0,0215 [+0,0175 ; +0,0253] |
| `final` | 0,3844 | [0,3776 ; 0,3921] | — |
| `graphs_only` | 0,1504 | – | – |

Les écarts appariés (mêmes sessions rééchantillonnées) ne contiennent pas zéro : sur cet échantillon, `single_graph` et `history_only` sont **significativement** meilleurs que `final`.

### 7.5 Réglage des poids (`tune`)

Réglés sur 50 000 sessions, contrôlés sur 50 000 autres (disjointes), `--train-every 4`.

| Objectif | Poids par défaut (contrôle) | Poids réglés (contrôle) |
|---|---|---|
| Clics | 0,4838 | 0,4889 |
| Paniers | 0,3233 | 0,3860 |
| Commandes | 0,4051 | **0,5883** |
| **Écart pondéré** | | **+0,1295, IC à 95 % [+0,1230 ; +0,1357]** |

**Interprétation.**

1. **L'historique domine** : poids 1 contre 0,0625 pour les graphes, qui servent surtout à remplir les places restantes du top-20 après les articles déjà vus. Ce résultat est cohérent avec l'ablation.
2. **`buy`, `browse_n` et `i2v` reçoivent un poids nul** : dans ce mélange linéaire à grille grossière, leurs candidats supplémentaires n'améliorent pas le top-20. Le gain de couverture (§7.3) n'est donc pas exploité par ce classeur ; un modèle appris pourrait en tirer parti (non mesuré).
3. **Le classement est proche du plafond des candidats** : le rappel réglé atteint environ 89 % (clics), 88 % (paniers) et 94 % (commandes) de la couverture (comparaison approximative : couverture sur 100 000 sessions, rappel sur la moitié de contrôle). Le reste à gagner est surtout dans la **génération de candidats**.
4. L'évaluateur rapide de `tune` ignore la complétion par les populaires : les rappels sont très légèrement sous-estimés.

### 7.6 Classement Kaggle

- **0,46663 → 0,54718 (privé)** entre les versions 0.2 et 0.4.1 (+0,081). La validation locale prévoyait un gain plus fort (+0,13 sur le contrôle) mais de même sens.
- **La validation locale est pessimiste** d'environ 0,03 à 0,04 par rapport au classement dans les deux cas ; la cause n'est pas identifiée (pistes : loi de troncature des sessions différente, graphes construits sur quatre semaines en test contre trois en validation, échantillon de 100 000 sessions).
- Un **reranker LightGBM** essayé en exploration (hors dépôt) atteignait 0,542 en validation locale sur toutes les sessions, contre 0,426 pour le mélange aux poids par défaut ; il n'a pas été soumis : son gain n'est pas mesuré au classement.

---

## 8. Limites et améliorations

### 8.1 Limites

| # | Limite | Effet |
|---|---|---|
| 1 | Validation sur un échantillon de 100 000 sessions, une seule coupure aléatoire par session | les écarts de quelques millièmes sont à interpréter avec prudence |
| 2 | Poids réglés et contrôlés sur la même semaine de validation (sessions disjointes, pas la période) ; grille grossière | gain probablement légèrement optimiste |
| 3 | Version soumise construite avec 1 session de train sur 4 | l'effet de la part des données n'est pas mesuré |
| 4 | Gain du classement dû à plusieurs changements simultanés | non attribuable à un seul facteur |
| 5 | Pas de modèle appris dans le dépôt | marge de précision non exploitée (§7.6) |
| 6 | Poids de type (1/6/3), fenêtres et décroissance hérités de pratiques publiques | non optimisés |
| 7 | Écart non expliqué entre validation locale et classement | la validation locale sous-estime le score |
| 8 | Trois sources (`buy`, `browse_n`, `i2v`) de poids nul dans le mélange linéaire | coût de calcul sans bénéfice mesuré à ce niveau |

### 8.2 Pistes d'amélioration

| Piste | Motivation | Coût |
|---|---|---|
| **Reranker appris** (LightGBM, un modèle par objectif, sur les sept scores) | tester si les sources de poids nul servent à un classeur non linéaire ; gain local déjà observé | moyen |
| **Soumettre d'autres variantes** (`history_only`, `single_graph`, sources isolées) | vérifier au classement les conclusions de l'ablation, aujourd'hui locales | faible (avec cache) |
| **Exécution sur toutes les sessions** (`--train-every 1`) | mesurer l'effet de la part des données | moyen à élevé |
| **Poids d'historique par objectif** (valoriser les articles mis au panier pour les commandes) | les commandes portent presque toujours sur des articles du panier | faible |
| **Grille de poids plus fine**, régression logistique sur les scores | réduire l'optimisme et affiner le mélange | faible |
| **Plusieurs coupures par session** pour la validation | réduire la variance | faible |
| **Nouvelles sources** (autres fenêtres, graphes dirigés étendus, popularité conditionnelle) | la couverture reste le plafond (0,55 / 0,44 / 0,63) | moyen |
| **Modèle de séquence** (GRU4Rec, transformer) | capter l'ordre des événements | élevé |
| **Performance** : cuDF/Polars, parallélisation par blocs | réduire les durées de calcul | moyen |
| **Comprendre l'écart local / classement** | calibrer la validation | moyen |

---

## 9. Conformité au règlement

Lecture du règlement officiel de la compétition (sections citées entre parenthèses). Le projet est une **soumission tardive** : non éligible aux prix.

| Règle | Exigence | Situation du projet |
|---|---|---|
| Un compte par participant (B.6.A) | une seule identité Kaggle | soumissions faites depuis un seul compte Kaggle |
| Pas de partage privé de code pendant la compétition (B.8.A) | interdit hors équipe | participation **individuelle** ; la compétition étant terminée, le code est partagé après la clôture |
| Limite de soumissions | 5 par jour | respectée (voir l'historique de soumissions Kaggle) |
| Sélection de 2 soumissions finales | pour le jugement | sans objet (soumission tardive) |
| Données externes (B.7.C) | publiques et accessibles à tous | **aucune donnée externe** : seules les données fournies sont utilisées |
| Accès et usage des données (B.7.A) | licence CC-BY 4.0, conformément aux règles | usage pour la compétition et à des fins d'enseignement |
| Sécurité des données, pas de redistribution (B.7.B) | ne pas transmettre ni publier les données | **données non incluses** dans le dépôt ; `data/`, parquets, JSONL et CSV sont exclus par `.gitignore` ; les parquets dérivés sont conservés dans un dataset Kaggle **privé** ; les tests utilisent des données synthétiques |
| Pas d'étiquetage manuel du test (B.5) | interdit | aucun étiquetage ni prédiction humaine des données de test |
| Code open source (B.8.C) | dépendances sous licence approuvée par l'OSI | numpy, pandas (BSD), pyarrow (Apache-2.0), gensim (LGPL-2.1), pytest (MIT), à notre connaissance |
| Partage public du code (B.8.B) | autorisé s'il ne viole aucun droit de tiers ; pendant la période de compétition, il devait se faire sur Kaggle | la compétition est close ; le dépôt est publié hors de ce cadre (une copie sous forme de notebook Kaggle reste possible) |
| Originalité du travail (B.17) | travail propre, sans violation de droits | réécriture indépendante de techniques publiques (co-visitation, item2vec) ; aucune copie de code de tiers |
| Outils AutoML (A.2) | autorisés sous conditions de licence | aucun outil AutoML utilisé |
| Obligations des gagnants, licence ouverte (A.1, B.11) | MIT pour les gagnants | sans objet (non éligible aux prix) ; le dépôt est sous licence MIT |
| Éligibilité (B.2) | majeure, hors pays ou entités exclus | participation individuelle, non concernée par les exclusions listées |

> **Assistance par IA.** Le règlement ne traite pas de l'assistance par IA. Par transparence, le développement du code a été assisté par Claude (Anthropic) ; les exécutions et les résultats proviennent de runs réalisés par l'auteure sur Kaggle.

---

## 10. Guide de réutilisation du dépôt

### 10.1 Installation

```bash
git clone <url-du-dépôt> && cd otto-recsys
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
```

Python ≥ 3.10. `gensim` est requis pour la source `i2v` ; sans lui, utiliser `--extra-sources next,browse_n` (l'absence de `gensim` est aussi détectée : la source est ignorée avec un avertissement). Versions utilisées sur Kaggle : pandas 2.3.3, numpy 2.1.3, pyarrow 23.0.1, gensim 4.4.0.

### 10.2 Vérifier l'installation sans les vraies données

```bash
python scripts/make_synthetic.py --out data/raw_synth
python -m otto.cli prepare  --raw-dir data/raw_synth --parquet-dir data/pq_synth
python -m otto.cli validate --parquet-dir data/pq_synth --val-sessions 4000 --cache-dir data/cache
python -m otto.cli tune     --cache-dir data/cache --out data/cache/weights.json
python -m otto.cli predict  --parquet-dir data/pq_synth --cache-dir data/cache --weights data/cache/weights.json --out data/sub.csv
pytest -q                   # 20 tests
```

### 10.3 Reproduire les résultats

Suivre le workflow du §4 avec `--train-every 4` (résultats de la version soumise) ou `--train-every 1` (toutes les sessions). Dans un notebook Kaggle, ajouter la compétition et un dataset contenant ce dépôt, puis exécuter `notebooks/run_on_kaggle.ipynb`.

### 10.4 Adapter le code à un autre jeu de sessions

Format attendu après `prepare` : un DataFrame d'événements trié par session puis par temps, colonnes `session` (int32), `aid` (int32), `ts` (secondes, int32), `type` (int8, 0/1/2). Pour d'autres types d'événements, adapter `TYPES`, `TYPE2ID` et `METRIC_WEIGHTS` dans `config.py`, ainsi que les poids par type (`TYPE_WEIGHT_Y`, `HIST_TYPE_W`).

### 10.5 Ajouter une source de candidats

1. Écrire une fonction qui retourne un graphe `DataFrame(aid_x, aid_y, wgt, rank)` (voisins de chaque article).
2. L'enregistrer dans `EXTRA_GRAPHS` et dans `build_context` (`candidates.py`) avec son empreinte de cache (`_graph_meta`).
3. Elle devient automatiquement une colonne de score ; `validate` affiche sa couverture et `tune` lui attribue un poids.

### 10.6 Modifier ou charger des poids, ajouter une variante d'ablation

- Poids par défaut : `WEIGHTS` dans `scoring.py`. Poids réglés : `--weights reports/weights.json` (clé `weights` ; les poids nuls sont ignorés).
- Nouvelle variante d'ablation : ajouter une entrée à `VARIANTS` (`scoring.py`) ; elle sera évaluée, avec intervalle de confiance, par `validate`.

### 10.7 Dépannage

| Symptôme | Cause probable | Solution |
|---|---|---|
| `gensim` introuvable | bibliothèque absente (Internet désactivé sur Kaggle) | l'activer et `pip install gensim`, ou `--extra-sources next,browse_n` |
| mémoire saturée | graphes volumineux | `--train-every 4`, ou `--covis-max-rows 80000000` |
| le cache est ignoré | l'empreinte ne correspond plus (paramètres, `--train-every`) | normal : les graphes sont reconstruits |
| anciens résultats après mise à jour | le notebook copie le premier `src/otto` trouvé dans `/kaggle/input` | mettre à jour le dataset de code ; la cellule 1 affiche toutes les copies trouvées |
| `/kaggle/working` vide à la reprise | les fichiers sont effacés à la fin de la session | sauvegarder une version du notebook ou télécharger les sorties |

---

## 11. Données, licence et crédits

- **Données** : © OTTO, licence CC-BY 4.0, soumises au règlement de la compétition ; elles ne sont **pas** redistribuées dans ce dépôt. Présentation du jeu de données : [otto-de/recsys-dataset](https://github.com/otto-de/recsys-dataset).
- **Code** : licence MIT (voir `LICENSE`).
- **Références** : co-visitation (technique publique, largement documentée par les participants de la compétition) ; item2vec : Barkan & Koenigstein, *Item2Vec: Neural Item Embedding for Collaborative Filtering*, 2016 ; Word2Vec entraîné par la bibliothèque `gensim`.
- **Transparence** : développement assisté par Claude (Anthropic) ; résultats issus des exécutions de l'auteure sur Kaggle.
