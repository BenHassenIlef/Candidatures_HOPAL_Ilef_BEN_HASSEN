# Stage HOPAL — Test technique

Construction de modèles de processus d'un service d'urgences (données synthétiques) :
nettoyage du journal (tâche 1), modèle de référence par Inductive Miner (tâche 2),
comparaison de LLM à l'aide d'une interface (tâche 3).

## Éléments à rendre

| Demandé dans l'énoncé | Où le trouver |
|---|---|
| Code de la tâche 1 : nettoyage, anomalies (lignes, traitement, raison), statistiques descriptives | [`notebook/tache1_nettoyage.ipynb`](notebook/tache1_nettoyage.ipynb) · tableau des anomalies : [`data/anomalies.csv`](data/anomalies.csv) · résumé : [Tâche 1](#tâche-1--nettoyage-du-journal) |
| Journal exploitable par pm4py (cas, activité, horodatage, ressource) | [`data/urgences_journal_propre.xes`](data/urgences_journal_propre.xes) et `.csv` |
| Code de la tâche 2 : modèle découvert (Inductive Miner), affiché, fitness et précision | [`notebook/tache2_modele_reference.ipynb`](notebook/tache2_modele_reference.ipynb) · modèle et mesures : [`resultats/`](resultats/) · résumé : [Tâche 2](#tâche-2--modèle-de-référence) |
| Choix d'au moins deux LLM de familles ou de tailles différentes, justifié | [Choix des LLM](#choix-des-llm) |
| Interface : (1) journal et modèle de référence avec fitness et précision, (2) interrogation d'un LLM en direct, (3) tableau d'indicateurs comparé à la référence | [`app/app.py`](app/app.py) (onglets 1, 2 et 3) · logique : [`app/hopal_llm.py`](app/hopal_llm.py) |
| `requirements.txt` | [`requirements.txt`](requirements.txt) |
| Commande pour lancer l'application | `streamlit run app/app.py` (voir [Exécution](#exécution-depuis-la-racine-du-dépôt)) |
| Réponses obtenues pour chaque LLM | [`resultats/llm/runs/`](resultats/llm/runs/) : un fichier JSON par interrogation (prompt, réponses brutes, erreurs, arbre retenu, mesures) |
| Tableau comparatif chiffré (fitness, précision, nombre d'erreurs…) | [`resultats/llm/comparaison_llm.csv`](resultats/llm/comparaison_llm.csv) et [Résultats et synthèse](#résultats-et-synthèse) |
| Synthèse : quel LLM construit le modèle le plus fidèle au journal ? | [Résultats et synthèse](#résultats-et-synthèse) |
| Exécution du début à la fin sans modification | [Installation](#installation) puis [Exécution](#exécution-depuis-la-racine-du-dépôt) |
| Rapport complet du projet (démarche, résultats, synthèse) | [`rapport_projet_HOPAL.pdf`](rapport_projet_HOPAL.pdf) |
| Présentation de l'article (Kourani et al., 2024) | présentée lors de l'entretien |

### Commandes d'exécution (du début à la fin)

Depuis la racine du dépôt, avec Python 3.12+ et Graphviz installés (détails dans [Installation](#installation)) :

```bash
# 1. Environnement
python -m venv .venv
.venv\Scripts\activate                  # Windows   (macOS / Linux : source .venv/bin/activate)
pip install -r requirements.txt
pip uninstall -y cvxopt                 # Windows seulement, si « DLL load failed » à l'import de pm4py

# 2. Tâche 1 : nettoyage du journal
jupyter nbconvert --to notebook --execute --inplace notebook/tache1_nettoyage.ipynb

# 3. Tâche 2 : modèle de référence
jupyter nbconvert --to notebook --execute --inplace notebook/tache2_modele_reference.ipynb

# 4. Tâche 3 : clé d'API Google AI Studio (gratuite)
$env:GEMINI_API_KEY = "votre_cle"       # Windows PowerShell   (macOS / Linux : export GEMINI_API_KEY="votre_cle")

# 5. Tâche 3 : l'interface
streamlit run app/app.py

# 6. Tâche 3 : la campagne complète en ligne de commande (3 LLM × 3 répétitions)
python scripts/campagne_llm.py
```

Les étapes s'exécutent dans cet ordre : la tâche 2 lit le journal produit par la tâche 1, et la tâche 3 lit le modèle
produit par la tâche 2.

## Structure du dépôt

```
data/
  urgences_journal.csv            journal brut fourni (jamais modifié)
  urgences_journal_propre.csv/.xes   journal nettoyé (produit par la tâche 1)
  anomalies.csv                   tableau des anomalies et traitements (tâche 1)
notebook/
  tache1_nettoyage.ipynb          tâche 1 : nettoyage et statistiques descriptives
  tache2_modele_reference.ipynb   tâche 2 : Inductive Miner, fitness et précision
app/
  hopal_llm.py                    cœur de la tâche 3 : prompt, appel des LLM, validation, évaluation
  app.py                          interface Streamlit
scripts/
  campagne_llm.py                 campagne reproductible (chaque LLM interrogé 3 fois)
resultats/
  modele_reference.*              modèle de référence (PNML, BPMN, images, arbre)
  metriques_reference.*           ses métriques ; comparaison_seuils.csv
  llm/runs/*.json                 réponses de chaque LLM (prompt, réponses brutes, erreurs, arbre, mesures)
  llm/comparaison_llm.csv         tableau comparatif des LLM ; llm/detail_llm.csv : une ligne par interrogation
rapport_projet_HOPAL.pdf          rapport complet du projet (tâches 1 à 3, synthèse)
rapport_tache2_modele_reference.pdf   rapport détaillé de la tâche 2
requirements.txt
```

## Installation

Prérequis : **Python 3.12 ou plus récent** (testé avec Python 3.14) et **Graphviz** (affichage des modèles,
non installable par pip).

```bash
# Graphviz
#   Windows : winget install graphviz      (puis rouvrir le terminal)
#   macOS   : brew install graphviz
#   Linux   : sudo apt install graphviz

python -m venv .venv
# Windows : .venv\Scripts\activate        macOS / Linux : source .venv/bin/activate
pip install -r requirements.txt
```

> **Windows avec Smart App Control** : si `import pm4py` échoue avec « DLL load failed while importing blas »
> ou une erreur liée à `cvxopt`, désinstaller cette dépendance optionnelle de pm4py (`pip uninstall -y cvxopt`) :
> pm4py fonctionne sans elle.

Pour la tâche 3, une clé d'API **Google AI Studio** (gratuite : https://aistudio.google.com) :

```bash
# Windows (PowerShell) :  $env:GEMINI_API_KEY = "votre_cle"
# macOS / Linux        :  export GEMINI_API_KEY="votre_cle"
```

La clé peut aussi être saisie directement dans la barre latérale de l'application.

## Exécution (depuis la racine du dépôt)

```bash
# Tâche 1 puis tâche 2 (la tâche 2 lit le journal produit par la tâche 1)
jupyter nbconvert --to notebook --execute --inplace notebook/tache1_nettoyage.ipynb
jupyter nbconvert --to notebook --execute --inplace notebook/tache2_modele_reference.ipynb

# Tâche 3 : l'interface
streamlit run app/app.py

# Tâche 3 : la campagne complète en ligne de commande (3 LLM × 3 répétitions)
python scripts/campagne_llm.py
python scripts/campagne_llm.py --lister      # modèles disponibles sur la clé
```

Les notebooks peuvent aussi être ouverts dans Jupyter ou VS Code et exécutés avec *Run All*.
L'application fonctionne sans clé pour consulter la référence et les réponses déjà enregistrées.

---

## Tâche 1 — Nettoyage du journal

Principe : **corriger** ce qui est mal écrit, **imputer** ce qui se déduit avec certitude, **supprimer** ce qui ne peut
pas être retrouvé sans inventer, **conserver** ce qui n'affecte pas la découverte du processus.

| Anomalie | Lignes | Traitement | Raison |
|---|---:|---|---|
| Doublons exacts | 263 | suppression | artefact d'extraction : fausses boucles, fréquences gonflées |
| Espaces en fin de `sejour_id` | 40 | correction | un même séjour serait compté deux fois |
| Espaces en fin de libellé d'activité | 39 | correction | une même activité serait comptée deux fois |
| Libellés d'activité non harmonisés | 420 | correction | synonymes, casse, abréviations : fausses activités |
| Événements `TEST_SYSTEME` | 12 | suppression | tests du système d'information, pas des soins |
| Dates au format `JJ/MM/AAAA hh:mm` | 407 | correction | même information, autre format |
| Horodatage vide — enregistrement accueil | 28 | imputation | toujours 1re activité : position connue |
| Horodatage vide — activité de fin | 29 | imputation | toujours dernière activité : position connue |
| Horodatage vide — autres activités | 146 | suppression | position dans la trace non déductible |
| Imagerie horodatée après la sortie | 16 | suppression | cliniquement impossible (saisie tardive) |
| Ressource vide | 269 | conservation (`INCONNU`) | sans effet sur la découverte du processus |
| CCMU vide | 134 | correction | attribut du séjour, recopié sans conflit |
| Doublons cachés (après normalisation) | 8 | suppression | même événement saisi deux fois |

| | Avant | Après |
|---|---:|---:|
| Événements | 13 845 | 13 400 |
| Séjours | 2 039 | 2 000 |
| Activités | 24 | 12 |
| Variantes | 490 | 90 |

Durée de séjour : médiane 3,3 h, moyenne 3,6 h (0,3 h à 16,1 h). Sept contrôles automatiques (`assert`) vérifient le
journal nettoyé (aucun doublon ni date vide, 2 000 séjours, chaque trace commence par l'enregistrement et finit par une
seule activité de fin).

## Tâche 2 — Modèle de référence

Inductive Miner *infrequent* (pm4py), mesures par **alignements**.

| | Seuil de bruit 0 | **Référence : seuil 0,2** |
|---|---:|---:|
| Fitness | 1,000 | **0,994** |
| Traces conformes | 100 % | **94 %** |
| Précision | 0,53 | **1,00** |
| F-mesure | 0,69 | **0,997** |
| Transitions (invisibles) | 26 (14) | **18 (6)** |

- Le seuil 0 rend le tri, l'attente et la consultation optionnels : le modèle sur-généralise (précision 0,53).
- Les résultats sont identiques de 0,05 à 0,2 (choix robuste) ; à partir de 0,3, seules 57 % des traces restent conformes.
- Les 120 traces non conformes s'expliquent : 104 ont perdu une activité lors du nettoyage (événements sans horodatage
  supprimés en tâche 1), 16 sont des parcours rares écartés par le seuil de bruit.

## Tâche 3 — Comparaison de LLM

**Question : quel LLM construit le modèle de processus le plus fidèle au journal ?**

### Choix des LLM

| Modèle | Famille | Pourquoi |
|---|---|---|
| Gemini Flash | propriétaire, modèle récent (Google) | modèle de pointe accessible gratuitement, dans l'esprit de l'article de Kourani et al. |
| Gemini Flash-Lite | propriétaire, version allégée (Google) | effet de la taille dans une même famille |
| Gemma (plus grande taille) | poids ouverts (Google) | famille différente ; installable localement, pertinent pour des données de santé |

Les trois sont accessibles avec une seule clé gratuite. Un modèle Pro était prévu, mais l'API l'a refusé avec la clé
gratuite utilisée (erreur 429 `RESOURCE_EXHAUSTED`) ; il a été remplacé par Flash-Lite. L'application sélectionne
automatiquement la version la plus récente de chaque modèle disponible sur la clé ; tout autre modèle peut être choisi
dans l'interface ou avec `--modeles`.

### Protocole

- **Entrée du LLM** : les 90 variantes du journal nettoyé avec leur nombre de séjours (aucune donnée individuelle).
- **Sortie demandée** : un **arbre de processus** (notation pm4py), comme le modèle de référence : comparaison directe,
  soundness garantie, aucun code généré à exécuter.
- **Prompt** (stratégies de l'article) : rôle d'expert, explication de la notation, règles (les 12 activités exactement,
  une fois chacune), un exemple d'un autre domaine, puis les variantes.
- **Gestion des erreurs** : un analyseur strict (celui de pm4py complète silencieusement les arbres incomplets) classe les
  erreurs (syntaxe, structure, activité inconnue, manquante ou dupliquée) ; le message est renvoyé au LLM avec
  l'historique, **3 essais au maximum**.
- **Évaluation** : la même fonction que pour la référence (fitness et précision par alignements, F-mesure,
  généralisation, simplicité, taille) ; vérifié en passant l'arbre de référence dans le pipeline (mesures identiques).
- **Équité** : même prompt, température 0,5 et nombre d'essais pour tous ; **3 répétitions** par LLM (non-déterminisme),
  résultats en moyenne ± écart-type.

### Résultats et synthèse

<!-- RESULTATS_LLM -->
Campagne du 29/11/2026 : 3 LLM × 3 répétitions, température 0,5, 3 essais au maximum
(`python scripts/campagne_llm.py`). Moyenne ± écart-type sur les modèles valides.

| Modèle | Valides | Pannes API | Erreurs | Essais moy. | Fitness | Précision | **F-mesure** | Transitions |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| *Référence (Inductive Miner 0,2)* | — | — | — | — | 0,994 | 1,000 | *0,997* | 18 |
| **gemini-3.8-flash** | 3/3 | 0 | 0 | 1,0 | 0,995 ± 0,000 | 0,939 ± 0,053 | **0,966 ± 0,027** | 17 ± 1 |
| gemma-4-31b-it | 2/2 | 1 | 0 | 1,0 | 1,000 ± 0,000 | 0,538 ± 0,000 | 0,699 ± 0,000 | 21 |
| gemini-3.5-flash-lite | 3/3 | 0 | 0 | 1,0 | 0,991 ± 0,000 | 0,515 ± 0,000 | 0,678 ± 0,000 | 23 |

Fichiers : [`resultats/llm/comparaison_llm.csv`](resultats/llm/comparaison_llm.csv),
[`resultats/llm/detail_llm.csv`](resultats/llm/detail_llm.csv) (une ligne par interrogation) et
[`resultats/llm/runs/`](resultats/llm/runs/) (prompt, réponses brutes, erreurs, arbre et mesures de chaque interrogation).
Une « panne API » est un refus du serveur (ici une erreur 503, serveur surchargé), pas une erreur du modèle : elle est
comptée à part.

**Synthèse — gemini-3.8-flash construit le modèle le plus fidèle au journal.**

- **La précision fait la différence.** Les trois LLM ont une fitness quasi parfaite (0,991 à 1,000). Gemma et
  Flash-Lite y parviennent en rendant optionnelles des étapes quasi systématiques (tri et attente : 98,4 % des séjours ;
  consultation : 98,4 % des séjours hors départ sans avis) : leurs modèles acceptent des parcours jamais observés (précision 0,52 à 0,54, comme l'Inductive Miner
  sans seuil de bruit à la tâche 2). Flash garde ces étapes obligatoires : précision 0,939.
- **Flash retrouve une fois le modèle de référence.** À la 3e répétition, son arbre est identique à celui de l'Inductive
  Miner (à l'ordre près des branches d'un choix) : fitness 0,994, précision 1,000. Aux deux autres, la réévaluation
  devient optionnelle indépendamment des examens (précision 0,908). Le résultat varie d'une répétition à l'autre.
- **Aucune erreur de format.** Toutes les réponses étaient valides dès le premier essai : le prompt (notation, règles,
  exemple) a suffi, et la boucle de correction n'a pas eu à intervenir. Les LLM se distinguent par la qualité du modèle,
  pas par le respect du format.
- **Coût.** Flash : environ 150 s et 8 000 jetons par réponse ; Flash-Lite : 1 s et 3 300 jetons ; Gemma : environ
  200 s, mais c'est le seul modèle installable localement, un critère important pour des données de santé réelles.
- **Conclusion.** Aucun LLM ne fait mieux que l'Inductive Miner, plus fidèle, déterministe et instantané. Avec les seules
  variantes du journal, un LLM récent peut retrouver le bon modèle, mais pas systématiquement ; son intérêt pour HOPAL
  est plutôt de compléter l'algorithme (expliquer le modèle, intégrer des connaissances médicales) que de le remplacer.
- **Limites.** Un seul journal synthétique ; 3 répétitions ; trois modèles d'un même fournisseur (Pro inaccessible
  avec une clé gratuite) ; les versions de modèles évoluent (les réponses brutes sont conservées) ; le LLM reçoit la même
  information que l'algorithme, sans description en langage naturel.

Analyse détaillée : [`rapport_projet_HOPAL.pdf`](rapport_projet_HOPAL.pdf).
<!-- /RESULTATS_LLM -->
