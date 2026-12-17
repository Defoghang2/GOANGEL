# GOANGEL — correctifs v4

Remplacer : goangel_core.py, main.py, predict.py, api.py, features.py, config.py (tests/ et stubs/ sont optionnels).
Puis relancer `prepare` (ou `refresh`) et TOUS les stages train_* / finalize_* : le schéma passe à `goangel-core-v4`, les anciens modèles sont détectés périmés.

## Causes réelles trouvées dans le code
1. predict.py : le 1X2 final = 50 % ensemble validé + 50 % matrice Poisson/ELO heuristique jamais calibrée -> biais favoris/outsiders, LogLoss réel pire que celui mesuré à l'entraînement. Supprimé ; les λ sont maintenant ajustés pour reproduire le 1X2 de l'ensemble (fit_lambdas_to_hda).
2. Calibration : le garde-fou testait un gain de 5e-4 sur ~900 points (erreur-type ≈ 0.015) -> décision quasi aléatoire, « identity » presque toujours. Remplacé par validation forward-chaining + test apparié (gain ≥ 5e-4 ET t ≥ 1). Test synthétique : détecte la sur-confiance (-0.13 LogLoss) et rejette un modèle déjà calibré.
3. Sélection de features : n'existait pas dans le code fourni (le « n_blocks_ok: 0 » vient d'un autre fichier). Ajout FeatureSelector : train seul, permutation sur split chronologique interne + information mutuelle, filtre couverture, dé-duplication (différentielles préférées), jamais de bruit ajouté pour « faire le quota », max 100. Persistée dans cache/stages/feature_selection.json (même colonnes pour tous les stages et l'inférence).
4. predict.py passait 251 colonnes brutes aux arbres : corrigé (transform_raw avec sélection).
5. Early stopping à 50 tours avec lr=0.01 : arrêt sur le bruit du LogLoss VAL -> 200.
6. Dates PB : liste complète passée à des modèles entraînés sur le train (longueurs incohérentes, pondération temporelle jamais appliquée). DixonColesDynamic : `.dt` sur un DatetimeIndex (AttributeError). ADVI : indexation d'un InferenceData. Corrigés.
7. Mode interactif : l'état ELO/forme était reconstruit sur tout l'historique pour CHAQUE match. Construit une seule fois ; filtre TOP_60_LEAGUES à la source (api.py) ; messages de progression.
8. Décision : proba modèle fusionnée avec le marché (sans marge), abstention si écart modèle/marché > 15 pts, proba minimale par type (1X2 40 %, DC 62 %, buts/BTTS 52 %), EV dans [4 %, 30 %], pas de conseil sans cote, Over/Under 3.5 et BTTS ajoutés, DC valorisée au bon prix. Scores exacts et ordre d'affichage inchangés.

## Problèmes du rapport
- Corrigés + testés (synthétique) : 01, 02, 03, 05, 06, 07, 08, 09, 10, 11, 13, 15, 24, 25, 27.
- Corrigés, non testables ici (modules absents) : 14 (partiel : early stopping), 26.
- Non corrigés : 04 (l'API ne fournit pas de cotes mi-temps : affichés, jamais conseillés), 12 (la clé « draw_no_bet » contient en réalité les cotes 1X/X2 de l'API : le calcul était cohérent, simple nom trompeur), 16 (pas de recherche d'hyperparamètres), 17 (cotes historiques : ~23 000 appels API, à décider), 18, 19, 20-23 (mémoire longue/ELO de saison/EWMA), 28-32 (infrastructure/GitHub Actions).

## Limites
- Testé uniquement sur données synthétiques (RF + HistGB). xgboost, lightgbm, catboost, penaltyblog, pymc non installés ici : jamais exécutés. Le correctif ADVI n'est pas testé.
- Aucun LogLoss réel n'est prédit. Sans cotes en entrée, ~0.99-1.00 est réaliste ; 0.94-0.96 est le niveau du marché.
- Lancer : python3 tests/run.py tests.test_core ; tests.test_decision ; python3 tests/e2e.py

## Correctif « 0 ML + 0 PB » (prédictions toutes en mode dégradé)
Cause reproduite : un préprocesseur (scaler.pkl) créé AVANT l'ajout de la sélection de features n'a pas l'attribut `selected_idx` ; `transform()` levait AttributeError, l'erreur n'allait que dans le fichier de log et chaque match retombait sur le mode dégradé.
- goangel_core.py : accès tolérant (getattr) -> un ancien cache cohérent refonctionne (testé).
- predict.py : la cause exacte est affichée sur chaque match (« cause : … ») et un diagnostic des modèles s'affiche avant les prédictions.
- Cache MÉLANGÉ (nouveaux modèles + ancien scaler, typique d'une restauration Drive avec --ignore-existing) : impossible à réparer à la volée ; le diagnostic le signale -> relancer finalize_agg (ou tous les stages) pour régénérer scaler.pkl.
- Test : python3 tests/full_chain.py (historique synthétique -> features -> entraînement -> cache -> prédiction, cas neuf / ancien cohérent / mélangé).

## V5 — LogLoss : nouvelles features de force + faille temporelle corrigée
Constat sur tes vrais logs : XGB/LGBM/CatBoost VAL ≈ 1.021, TEST ≈ 1.026 (constant 1.077), calibration « sans gain » car déjà bien calibrés (ECE ≈ 0.018) -> le plafond vient du signal des features, pas de la calibration.
- FAILLE TEMPORELLE (features.py) : les valeurs par défaut des équipes sans historique (`*_gf_medium`, `*_ga_*`, `points_rate`…) étaient calculées sur les 65 % premiers matchs, donc sur des matchs FUTURS pour les lignes précoces. Remplacées par une moyenne courante (cumul des matchs déjà joués). Test : changer le résultat du match i ne modifie plus aucune feature des matchs ≤ i.
- 18 nouvelles features (190 de base, 275 avec différentielles, ajoutées EN FIN : les 172 premières colonnes sont inchangées) : ratings Poisson attaque/défense en ligne + probabilités 1X2 Poisson, ELO global par équipe avec régression de saison (ELO_SEASON_REGRESSION n'était jamais utilisé), formes à décroissance exponentielle (points / buts pour / buts contre). Les différentielles diff_* correspondantes sont générées automatiquement.
- Mesure (monde synthétique, 9 000 matchs) : LogLoss TEST 0.9430 -> 0.9358 (constant 1.066). Gain modeste ; sur données réelles il peut être plus faible ou plus fort : seul le prochain run le dira.
- Schéma des artefacts -> v5 ; marqueurs .done d'un ancien jeu de features invalidés automatiquement (run_stage.sh appelle `main.py --purge-stale`). `prepare` n'est pas refait ; `refresh` régénère features + sélection.
- Observations sur ton run (non modifiées) : « Token ignoré (trop long 847 > 512) » = des jetons collés sans séparateur dans le secret BZZOIRO_TOKENS ; « Tentative 1/15 » (bash) puis « attempt 2/15 » (python) : chaque stage consomme 2 tentatives.

## V6 — Un conseil sur CHAQUE match (fin de l'abstention)
Constat (tes logs du 27-30/10) : les cotes étaient bien récupérées, mais aucun marché n'atteignait EV ≥ 4 % après fusion avec le marché -> « Aucun marché valide » sur presque tous les matchs.
Nouvelle sélection en 3 niveaux, toujours étiquetée :
1. [valeur] : EV dans [4 %, 30 %], proba minimale par marché, écart modèle/marché ≤ 15 pts (comme avant).
2. [sûr] : sinon, parmi les marchés cotés avec proba ≥ 50 %, la meilleure espérance (proba × cote). Les petites cotes sont acceptées. L'EV réelle est affichée, même négative, avec « pas d'avantage statistique » et mise Kelly 0 %.
3. [sans cote] : si aucune cote exploitable, le marché dont la proba dépasse le plus son niveau habituel (≥ 50 %, hors 1ère MT).
Les anciens refus (modèles insuffisants, mode dégradé, calibration non validée, désaccord entre modèles) deviennent des avertissements ⚠️ affichés sous le conseil.
Attention : les niveaux [sûr] et [sans cote] ne garantissent aucun avantage statistique ; seul [valeur] correspond à une EV positive mesurée.

## V7 — EV et mise Kelly désactivées
- Plus aucune ligne EV / MISE KELLY à l'affichage, et elles ne servent plus à choisir le pari.
- Choix 100 % statistique (predict.py, `_select_best_bet_statistical`) : parmi les marchés du match, probabilité modèle ≥ 50 %, puis le plus fort écart de probabilité par rapport au niveau habituel du marché. Un conseil sur chaque match, avec l'indicateur de fiabilité existant.
- La cote reste affichée à titre d'information (« indisponible » si l'API n'en fournit pas pour ce marché) ; elle ne modifie pas le choix (testé).
- Les anomalies (modèles insuffisants, mode dégradé, calibration, désaccord) restent des avertissements ⚠️.

## V6 — cotes, prédiction systématique, 141 features, 30 ligues, 30 modèles, code nettoyé
- Cotes : `odds.py` extrait toutes les cotes trouvées (champs plats, blocs imbriqués, listes de sélections, dictionnaires par bookmaker ; meilleure cote retenue), quelle que soit leur valeur : 1X2, double chance, DNB, Over/Under 0.5 à 4.5, BTTS, mi-temps. L'ancien code abandonnait tout si une des trois cotes 1X2 manquait. Sources essayées dans l'ordre : champs de l'événement, `/odds/`, `/odds/comparison/`. Récupération en parallèle ; résumé affiché ; si aucune cote n'est reconnue, les champs numériques vus sont affichés.
- Décision : `betting.py`. Un pari concret est TOUJOURS proposé, avec son niveau : VALUE (EV 4 à 30 %, proba et accord modèle/marché OK, mise Kelly), PROBABLE (cote disponible, même petite, EV affichée même négative), STATISTIQUE (sans cote : marché le plus au-dessus de sa fréquence habituelle), ISSUE LA PLUS PROBABLE. Jusqu'à 2 alternatives d'autres familles de marchés. Les avertissements (modèles insuffisants, calibration, désaccord) s'affichent sans bloquer.
- Features : liste figée de 141 (108 + 33) dans `config.FEATURES_SELECTED`, plus aucun tri automatique. `diff_h2h_win_rate` n'existait pas : ajoutée. Les 18 features de force de la V5 sont toujours calculées mais NON utilisées (conformément à la consigne) ; pour les tester, ajouter leurs noms à `FEATURES_SELECTED`.
- Ligues : `TOP_30_LEAGUES` partout (collecte, historique, mode interactif). Six ligues sont nouvelles (7, 32, 33, 94, 96, 100) : relancer `prepare`. Marqueurs de stages invalidés automatiquement (signature des ligues, des features, de la sélection).
- Modèles : `registry.py` = MODELS_30, source unique pour main.py, checkpoints et train.yml (régénéré par `.github/scripts/gen_train_yml.py`, 64 stages). Nouveaux : EloRatingModel, OrdinalRegressionModel, NegativeBinomialRegression, BayesianDynamicStrengthModel (`stat_models.py`, testés). Retirés : ExcelFormer, HMM, HierarchicalADVI, DL (remplacé par MLP_PyTorch).
- Bug corrigé : un bloc d'import de main.py échouait en silence (`_make_limix_factory` inexistant) et faisait SAUTER TabM, RealMLP, NGBoost et Skellam sans erreur.
- Mode interactif : plus d'entraînement en ligne si le cache est invalide (il utilisait l'ancien code à 172 features) ; message clair à la place.
- Code : tous commentaires et docstrings supprimés (py, sh, yml), 150+ fonctions/constantes mortes, 200+ imports inutiles, doublons de config, fichiers inutilisés (training_runner.py, checkpoint.py, confg_loader.py, config_loader.py, pb_retry_check.sh, restore-cache.yml qui appelait un script inexistant).

## Non fait / à vérifier
- Absences et blessures : non disponibles dans l'historique ; non implémentées. Handicaps : non implémentés (format de cotes inconnu).
- BayesianGoalModel / BayesianHierarchicalModel (MCMC penaltyblog) : branchés, non testables ici ; après 3 tentatives incomplètes ils sont ignorés au lieu de bloquer la chaîne.
- Structure des cotes de l'API Bzzoiro non vérifiée : lancer `python3 test_bzzoiro_features.py` et, si « Cotes récupérées » reste faible, envoyer les champs affichés.
- Tests : tests/run.py tests.test_odds | test_betting | test_printer | test_stat_models | test_core | test_ratings ; tests/e2e.py ; tests/full_chain.py.

## V7 — suppression de 2 modèles, 44 features ajoutées, cotes historiques
Instruction 1 : BayesianGoalModel et BayesianHierarchicalModel supprimés, et seulement eux (28 modèles, `registry.MODELS_28` ; 60 stages dans train.yml). Aucune autre entrée n'a été modifiée ; le code propre à ces deux modèles (branche MCMC, patches, stages) est retiré.

Instruction 2 : ajouts, rien n'est supprimé.
- 18 features de force d'équipe (déjà calculées, désormais utilisées) + leurs 6 différentielles : ratings Poisson attaque/défense, probabilités 1X2 Poisson, ELO global avec régression de saison, formes à décroissance exponentielle.
- 18 autres features puissantes + 7 différentielles : écart de buts et total attendus, congestion (matchs sur 14 jours), xG pour/contre décroissants, sur/sous-performance xG, séries d'invincibilité et sans victoire, points par match de la saison, buts moyens et avantage du domicile de la compétition.
- 8 features de marché issues des cotes historiques : probabilités 1X2 sans marge, marge du bookmaker, log(domicile/extérieur), Over 1.5, Over 2.5, BTTS.
- Total : 198 features utilisées (141 + 24 + 25 + 8) sur 309 colonnes. Les 141 d'origine sont intactes.

Cotes historiques :
- Récupérées pendant l'enrichissement (une requête `/odds/` de plus par match si les cotes ne sont pas déjà dans l'événement) et stockées par match (`odds_markets`). Désactivable : BZZOIRO_ENRICH_ODDS=false.
- Au moment de la prédiction, les cotes du match alimentent les mêmes features.
- `prepare` est invalidé (nouvelle signature) : il faut le relancer. Compter environ le double d'appels API par rapport à l'enrichissement xG seul.
- Le stage prepare affiche « Cotes historiques disponibles : X % des matchs ». Si X est faible, l'API ne fournit pas de cotes pour les matchs terminés : les 8 features resteront vides et sans effet.

À savoir :
- Avec des cotes en entrée, le modèle se rapproche du marché : l'écart modèle/marché, donc les paris VALUE, deviendront plus rares. C'est la conséquence normale de l'ajout.
- Cotes d'entraînement = cotes de clôture ; cotes de prédiction = cotes disponibles quelques heures avant le match. Léger décalage possible.
- Mesure synthétique (cotes simulées à partir des vraies probabilités, donc cas favorable) : LogLoss TEST 0.9036 (base) -> 0.9017 (+force/autres) -> 0.8666 (+cotes) ; oracle 0.8513. Gain réel à confirmer sur tes données.
- Tests : tests.test_new_features, tests.test_odds_pipeline, tests.test_ratings (absence de fuite avec toutes les nouvelles features).

## V8 — source des cotes historiques : football-data.co.uk (remplace Bzzoiro)
Fichier : `footballdata.py`. Seul changement : la source des cotes et leur rapprochement avec l'historique. Hyperparamètres, calibration, ratios, choix des features, modèles : inchangés.
- Sources : `mmz4281/{saison}/{code}.csv` (15 ligues) et `new/{code}.csv` (10 compétitions, BRA filtrée Serie A / Serie B, MEX partagé entre 19 et 20 et dédupliqué). Les 5 compétitions indisponibles (7, 8, 17, 32, 33) sont ignorées et comptées dans le rapport.
- Priorité des cotes, ligne par ligne : mmz = PSH/PSD/PSA puis B365H/D/A ; new = PSC puis PS puis B365C puis B365. Un repli est fait par ligne si un triplet est incomplet ou ≤ 1.
- Pièges gérés (testés) : BOM UTF-8 sur new/ (`utf-8-sig`), latin-1 sur mmz/, colonnes `Unnamed` supprimées, espaces dans `League`, dates dd/mm/yyyy et dd/mm/yy, décalage UTC/local (tolérance ±1 jour), doublons, 404 mémorisés.
- Saisons : de la saison du plus ancien match de l'historique (plancher 2018) jusqu'à la saison en cours, calculées automatiquement (ta plage 1819-2425 s'arrêtait avant 2025-26).
- Rapprochement des équipes : alias connus, préfixes de mots (« Man United » ↔ « Manchester United »), fuzzy difflib à 0.85, puis apprentissage par les SCORES : un match introuvable par les noms mais unique à ±1 jour avec le même score apprend le mapping. Les équipes non rapprochées sont écrites dans `cache/footballdata/unmatched_teams.txt` avec leurs 3 meilleures suggestions ; compléter `TEAM_ALIASES` dans `footballdata.py` puis relancer `refresh`.
- Garde-fous (le stage échoue au lieu de continuer) : overround moyen hors de [1.02 ; 1.15], cotes incohérentes avec les résultats (inversion domicile/extérieur détectée par la probabilité domicile moyenne sur victoires domicile vs extérieur), aucun fichier disponible (ni réseau ni cache), aucune cote rapprochée.
- `mkt_overround` = somme des probabilités implicites (≈ 1.05), comme dans ta spécification (avant : somme − 1).
- Branchement : dans `prepare` et `refresh`, juste après le filtre des ligues ; la colonne `odds_markets` de l'historique est entièrement remplacée (les cotes Bzzoiro historiques ne sont plus utilisées). Les appels `/odds/` par match pendant l'enrichissement sont supprimés. Cache des CSV dans `cache/footballdata/` (saisons passées conservées, saison en cours rafraîchie après 20 h). Seul `refresh` doit être relancé (marqueur `odds_source`), pas `prepare`.
- Diagnostics : `python3 main.py --check-odds` affiche les critères 1 à 3 (couverture, overround moyen, nombre de features, couverture mkt_*). Le log de chaque modèle à arbres affiche « top 5 importances » (critère 5), et LogLoss/accuracy TEST (critère 4) sont déjà dans le log de train_xgb.

## Ce qui n'a PAS pu être vérifié ici
- Pas d'accès réseau dans mon environnement : aucun CSV réel téléchargé, donc critères 1 à 5 non mesurés sur tes données. Ils sont testés sur des CSV synthétiques reproduisant les formats (10 tests + 3 d'intégration).
- Les noms d'équipes réels de Bzzoiro ne me sont pas connus : le taux de rapprochement réel dépend d'eux. Si la couverture est < 60 %, le stage l'indique ; compléter les alias listés.
- Critère 3 : mon code n'a pas de filtre FEATURE_MIN_COVERAGE (c'est une constante validée, jamais appliquée) ; les features utilisées sont la liste fixe (198). Je n'y ai pas touché.
- À l'inférence les cotes viennent toujours de Bzzoiro (football-data ne publie pas de cotes avant match dans ce flux) : écart possible avec les cotes Pinnacle de clôture de l'entraînement.

## V9 — cotes de tous les marchés, corners, statut du pari, affichage uniforme
Cotes (avant toute analyse) :
- `odds.py` extrait désormais aussi les scores exacts (`cs_h_a`, h et a de 0 à 5) et les corners (`corners_over_X_Y` / `corners_under_X_Y`, lignes 7.5 à 12.5), sous toutes les formes (champs plats, blocs imbriqués, listes de sélections, dictionnaires par bookmaker). Corners et buts ne se mélangent jamais ; la mi-temps non plus.
- Elles sont récupérées pour tous les matchs avant le calcul des features et des probabilités, et alimentent : les features de marché, le mélange modèle/marché (probabilité ajustée, EV, Kelly), le classement des marchés et le statut du pari.

Marchés :
- +3.5 / -3.5 buts supprimés (candidats, affichage, calcul).
- Corners : `corners.py`, modèle propre et sans fuite. Mis à jour match après match depuis les corners de l'historique : corners pour et contre par équipe (deux estimateurs, récent et long), niveau de la compétition, loi binomiale négative (sur-dispersion estimée sur la compétition). Probabilité de + / - pour les lignes 7.5 à 12.5. Mesure synthétique : LogLoss 0.661 contre 0.691 pour le prédicteur constant. Non disponible tant qu'une équipe a moins de 5 matchs avec corners.
- Scores exacts : les 5 plus probables sont des candidats pariables quand leur cote existe ; ils ne peuvent jamais obtenir « ✅ Pari fiable ».
- Pronostics alternatifs : supprimés.

Statut du pari (`betting.assess`) : un seul des trois statuts, avec une justification qui n'est utilisée que si la donnée la confirme.
- ⛔ si : modèles actifs < 3 ou mode dégradé ; cote absente ; conflit entre modèles sur le match (≥ 40 % des modèles, minimum 2, ne prédisent pas la même issue ; le nombre est indiqué) ; EV < -6 % ; EV négatif avec marge bookmaker ≥ 8 % ; EV positif mais avantage insuffisant.
- ⚠️ si : « Probable » (EV entre -6 % et 0, probabilité élevée, modèles d'accord) ; « Statistiquement favorable » (EV entre 0 et 4 %) ; « La marge des bookmakers réduit fortement les gains » (marge ≥ 8 %) ; « EV très intéressant mais risqué » (EV > 30 %, ou ≥ 15 % avec écart modèle/marché > 15 pts) ; « Les modèles ne sont pas d'accord pour ce type de pari » (≥ 34 % des modèles à plus de 12 pts de l'ensemble, ou dispersion > 12 pts, mesurés marché par marché) ; value bet non assez documenté pour être fiable.
- ✅ seulement si value bet (EV 4 à 30 %, « Value Bet à faible gain » < 10 % ≤ « Value Bet à haut gain ») ET au moins 4 modèles actifs, au moins 3 modèles mesurables sur ce marché et d'accord, calibration validée, écart modèle/marché ≤ 15 pts, marge bookmaker < 8 %, et marché ni score exact ni corners (2 estimateurs seulement).
- Deux justifications de ta liste ne sont JAMAIS produites car aucune donnée ne peut les confirmer aujourd'hui : « Type de pari rentable, mais match piège » (il faudrait un backtest par type de pari et un indicateur de match piège) et « Les bookmakers ont baissé la cote parce que les mises dépassent leur limite » (il faudrait l'historique de mouvement des cotes).
- Pour les cas de données insuffisantes, la raison est écrite en clair (hors liste), comme demandé.

Affichage : structure fixe et identique pour chaque match, y compris quand les données manquent (valeurs « — » et statut ⛔). La ligne CORNERS montre l'attendu, les probabilités et, si elles existent, les cotes de la ligne cotée la plus proche.

Tests ajoutés : tests.test_corners, test_corner_tracking, test_status (15 règles), test_printer (structure exacte), test_predict_corners ; test_betting et test_odds étendus.

## V10 — modèles rejetés, TabM retiré, 6 compétitions retirées, PB sans limite, tentatives protégées
Cause « 8 ML + 1 PB » (le diagnostic de `finalize_agg` liste désormais chaque modèle absent avec sa raison) :
- `finalize_pb` excluait un modèle PB si moins de 80 % des matchs VAL/TEST étaient prédits, équipes jamais vues à l'entraînement comprises. Couverture mesurée maintenant sur les équipes connues du train ; la raison chiffrée est écrite dans le partial.
- `skill_gate` : écart maximal au meilleur 0.04 -> 0.10 et gain minimal 0.005 -> 0.0 (config : `ENSEMBLE_MAX_GAP_TO_BEST`, `ENSEMBLE_MIN_SKILL`, ou variables `GOANGEL_ENSEMBLE_*`). Chaque modèle exclu affiche la raison. `BLEND_VERSION` -> v2 : `finalize_agg` est refait.
- Entraînement PB limité aux équipes des compétitions « core » : supprimé (`GOANGEL_PB_CORE_ONLY=1` pour retrouver l'ancien comportement).
- Plafond de 900 équipes : supprimé par défaut (`GOANGEL_PB_MAX_TEAMS`). Essai 1 = aucune exclusion de match ; les filtres des essais suivants n'agissent qu'après un échec réel et le nombre de matchs écartés est affiché.
- Délais PB (budget d'ajustement et délai dur) proportionnels au nombre de matchs (`GOANGEL_PB_TIME_REF_ROWS`, `GOANGEL_PB_TIME_CAP_S`). Poids temporels vectorisés (même résultat, 200 fois plus rapide). Prédictions PB mises en cache par paire d'équipes.
Modifications demandées :
- Compétitions retirées : 30, 42, 43, 104, 115, 120 (39 ligues restantes, groupe WOMEN supprimé).
- TabM retiré partout (registry = MODELS_27, main, features, config, requirements, run_stage.sh, train.yml régénéré par gen_train_yml.py : 58 stages).
- Workers / rate limit : api.py et update_historical.py lisent `BZZOIRO_WORKERS_PER_KEY`, `BZZOIRO_MAX_WORKERS`, `BZZOIRO_RATE_LIMIT_PER_MINUTE` (valeurs en dur 8 et 10 supprimées ; bornes 2000 / 10000 / 999999).
- Garde-fou d'environnement : ignoré pour prepare et refresh ; détection des pointeurs LFS réparée (lisait 6 octets pour comparer à 23).
- run_stage.sh : installation sans cache pip, purge du runner, vérification de toutes les bibliothèques avant la moindre tentative, scikit-learn 1.10.0 conservé.
Tentatives : une seule par stage (le script bash n'écrit plus le compteur) ; non consommée si l'environnement est invalide, si une dépendance manque, si le runner est arrêté (SIGTERM) ou si un ajustement PB est interrompu par la mémoire/le temps (3 restitutions maximum par modèle) ; compteur épuisé = arrêt sans incrément.
Ajouts : `android_storage.py` (dossier /storage/emulated/0/IA-GOANGEL créé une fois, arborescence demandée, prédictions horodatées sans écrasement, rapports, historique, journal, état des modèles, écriture atomique, repli en attente si le stockage est indisponible, jamais bloquant) ; commandes interactives `add-league` et `dell-league` (`league_admin.py`).
Commandes du dossier (`goangel_cmds.sh`, installées une fois par `bash install_commands.sh`, ou lancées directement : `bash goangel_cmds.sh SDA`) : `BASE`, `NSR`, `NSD`, `SDA`, `SRA`, `HS`, noms longs (`NO SAVED RUNNER`, `NO SAVED DRIVE`, `SAVED DRIVE ALLS`, `SAVED RUNNER ALLS`, `HYBRIDE SAVED`) et `help` du dossier. `help` sans argument dans le dossier = aide des commandes du dossier ; `help <cmd>` reste l'aide du shell ; le `help` du logiciel est inchangé.
- Mode actif écrit dans `storage_mode.json` (défaut SDA sans fichier), poussé sur GitHub à chaque changement pour que le runner le lise ; `run_stage.sh` l'applique via `storage_mode.py shell`.
- SDA : Drive lit et écrit, rien sur le runner GitHub (`GOANGEL_GITHUB_PUSH=false`, pas de cache-auto). NSR : comme SDA, arrêt net (code 5, aucune tentative consommée) si Drive est absent ou incomplet. SRA : runner (cache-auto, cache complet via LFS) lit et écrit, rien sur Drive. NSD : comme SRA avec arrêt net si le runner est absent ou incomplet. HS : les deux ; arrêt net si marqueurs/fichiers absents de Drive.
- Contrôle strict : historical.pkl valide (pas un pointeur LFS) + prepare.done ; finalize_<m> exige train_<m>.done ; finalize_agg exige finalize_prep.done. prepare/refresh ne sont jamais bloqués par un cache vide.
- `BASE` : confirmation (`--yes` pour l'ignorer), purge locale (cache, checkpoints, logs, pkl, __pycache__, storage_mode.json ; `.env`, `.github` et secrets GitHub intacts), test de connexion (« 😪 Désolé votre connexion est instable 🔎 » ou « ⚡ Wahou extrêmement rapide ⚡ connexion stable ⚡ »), désactivation sync-drive, suppression cache-auto, runs, caches Actions et artéfacts, message « 🎉 FÉLICITATIONS BASE PROPRE ET DÉPÔT GITHUB VIDÉ LE CODE ACTUEL DOIT ÊTRE POUSSÉ SUR GITHUB 🎉 », puis `git push -f origin main`. Dépôt = `--repo`, sinon `GOANGEL_REPO`, sinon remote origin, sinon Defoghang2/GOANGEL. Drive purgé seulement avec `--drive`. Le dossier Android IA-GOANGEL n'est jamais touché. Hors ligne : le local est nettoyé, GitHub est laissé tel quel.
Tests : tests.test_pb_timeout, test_stage_recovery, test_finalize_pb, test_android_storage, test_league_admin ajoutés/mis à jour. test_feature_layout échouait déjà avant cette version (attendait 111 features).
