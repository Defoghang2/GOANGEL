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

## V10 — « 23 modèles retenus mais 7 ML + 1 PB dans le mélange »
Lecture du log finalize_agg : 23 modèles passent le filtre de compétence (13 ML + 10 statistiques), mais seuls 8 reçoivent un poids non nul. Deux causes distinctes.

1. Pondération (cause du 7 ML + 1 PB) : l'optimiseur convexe concentre le poids sur quelques modèles très corrélés (tous autour de 1.00) et force à 0 tout poids < 1e-4 ; `models.pkl` ne charge que les modèles à poids > 0. Correctif : plancher de poids `ENSEMBLE_MIN_SHARE = 0.5` (config) : la moitié du mélange est répartie à parts égales entre TOUS les modèles retenus (plancher = 0,5/N chacun), l'autre moitié est optimisée. Tous les modèles retenus sont donc pondérés et chargés. Test synthétique (23 modèles corrélés) : sans plancher 9 modèles sur 23 à poids nul ; avec plancher LogLoss identique à l'optimum pur (0.9579), meilleur que la moyenne uniforme (0.9582). Sur tes données le coût peut être de l'ordre de 0.001 ; pour revenir à l'ancien comportement : ENSEMBLE_MIN_SHARE = 0.
2. Trois modèles exclus et un absent (défauts réels du code) :
   - SkellamModel, MonteCarloSimulator : ajustaient UN seul couple de buts moyens global et ignoraient les équipes à la prédiction → même sortie pour tous les matchs (LL 1.0689 ≈ constant 1.0701), exclus à juste titre par le filtre « zéro compétence ».
   - CopulaModel : mêmes moyennes globales, calcul de copule jamais utilisé, dépendance à la bibliothèque `copulas` → absent du tableau.
   - Les trois sont réécrits (`stat_models.py`) : forces d'équipes dynamiques (attaque/défense, avec incertitude) puis loi propre à chacun : Skellam analytique avec inflation de nuls ajustée, copule de Clayton (θ ajusté, sans dépendance externe), simulation Monte-Carlo de 20 000 tirages. Tests : battent le prédicteur constant, dépendent des équipes, Monte-Carlo converge vers le résultat analytique (< 0.012), probabilités valides pour tout θ.
   - TabM (VAL 1.0604) : 30 époques sans validation → surapprentissage. Arrêt précoce sur le jeu de validation (patience 5, 40 époques max, meilleure époque restaurée, graine fixée). NON EXÉCUTÉ ici (pas de torch ni de tabm dans mon environnement) : à vérifier dans le log de train_tabm.

Chaîne complète synthétique : Skellam, Copula et MonteCarlo sont retenus (VAL ≈ 0.99), 8 modèles retenus = 8 pondérés (minimum 0.0625 = 0,5/8) = 8 chargés dans le cache.

Sur le « 11 ML / 11 PB » : le nombre de modèles dans le mélange est celui des modèles qui passent le filtre de compétence, pas un quota. Avec ces correctifs jusqu'à 14 ML et 13 statistiques peuvent y entrer (ceux qui n'apportent aucune information restent exclus par construction).
Constat à garder en tête : ensemble TEST 1.0013 contre meilleur modèle seul 1.0014 : les modèles sont très corrélés, la diversité ne gagne presque rien ; l'amélioration passera par les données (cotes, corners, features), pas par le nombre de modèles.

## V11 — affichage multicolore, corners jamais conseil principal
- Affichage multicolore rétabli (palette de la capture) sur la structure de texte inchangée : en-tête or, libellés blancs, XG en cyan, scores probables en lime, 1X2 domicile lime / nul jaune / extérieur bleu ciel, « + » en lime et « - » en rose, BTTS Oui lime / Non rose, « MARCHÉS 1ÈRE MI-TEMPS » en violet avec équipes en orange, « +1.5 » rose / « -1.5 » turquoise et magenta, COTE blanche, EV verte / jaune / rouge selon son signe, MISE KELLY cyan, CONSEILLER or et vert, STATUT coloré par catégorie (✅ vert, ⚠️ jaune, ⛔ rouge), valeurs manquantes en gris. Le texte sans couleurs est identique ligne à ligne ; `NO_COLOR=1` désactive les couleurs.
- Les corners ne sont plus jamais un pari : ils ont été retirés des candidats du conseil principal (et du calcul du statut). La ligne CORNERS affiche uniquement l'attendu : `🔔 CORNERS : 8.5 attendues` (ou `indisponible`).
- Test : un conseil ne contient jamais « corner », même avec des cotes de corners très favorables.

## V11 — affichage multicolore, corners jamais conseillés
- Affichage : retour du multicolore de la capture, texte et structure inchangés (le texte sans couleurs est identique ligne à ligne à la structure demandée). Couleurs : en-tête or ; libellés blancs ; XG en cyan ; scores en lime ; victoire domicile lime, NUL jaune, extérieur bleu ciel ; « + » lime et « - » rose ; BTTS Oui lime / Non rose ; en-tête mi-temps violet, équipes de mi-temps orange, « +1.5 » rose / « -1.5 » turquoise avec valeur magenta ; COTE/EV/KELLY/CONSEILLER/STATUT en or ; EV vert (> 5 %), jaune (> 0), rouge (≤ 0) ; statut vert (✅), jaune (⚠️), rouge (⛔) ; valeurs manquantes en gris. Variable d'environnement NO_COLOR=1 : désactive toutes les couleurs.
- Corners : ne sont plus jamais un pari candidat, donc jamais le conseil principal ni une alternative. Ils restent calculés et affichés sur la ligne `🔔 CORNERS : 8.5 attendues` (ou `indisponible` si une équipe a moins de 5 matchs avec corners).
- Tests : tests.test_printer (couleurs élément par élément, NO_COLOR, structure), « les corners ne sont jamais le conseil principal » (cotes de corners très avantageuses, 3 niveaux d'attendu).

## V12 — Retrait DNB / mi-temps, compositions et indisponibilités

- Marché Draw No Bet supprimé (candidats, probabilités, cotes). Les cotes dont le chemin contient `draw_no_bet`/`dnb` sont désormais ignorées (elles ne peuvent plus polluer 1/2).
- Bloc « MARCHÉS 1ÈRE MI-TEMPS » supprimé de l'affichage, du calcul (`predict.py`), des candidats et de l'extraction des cotes (les cotes mi-temps sont ignorées, jamais confondues avec le temps réglementaire).
- Nouveau `lineups.py` : lecture tolérante de `GET /events/{id}/lineups/` via le client existant (jeton lu dans `BZZOIRO_TOKENS`, jamais en dur). Statuts suspended / injured / absent / doubtful (probabilité de jouer 50 %), pondération par rôle (G/D/M/F) et importance (`ai_score`, sinon `apps_365d`), plafonds : -20 % d'attaque, +18 % de buts encaissés.
- `predict_match(..., lineup_info=)` : les xG sont ajustés, les probabilités 1N2 sont mises à l'échelle du rapport matrice avant/après puis renormalisées.
- Affichage : 🚫 SUSPENDU, 🤕 BLESSÉS, 😭 ABSENT, 🏟️ COMPOSITION juste avant 💰 COTE ; « — » quand l'information n'existe pas.
- Limites : format réel de la réponse /lineups/ non vérifié (pas de réseau) ; coefficients non calibrés sur des résultats réels ; effet non validable en historique (aucune composition passée en base).
