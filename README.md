# 🎬 Analyse de critiques de films par aspect

**Extraction d'aspects et de sentiments avec un LLM local (Qwen2.5 1.5B via Ollama), comparée à une méthode par mots-clés et à des classifieurs entraînés (TF-IDF et réseau de neurones TextCNN).**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Ollama](https://img.shields.io/badge/LLM-Qwen2.5%201.5B-000000)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Pydantic](https://img.shields.io/badge/Validation-Pydantic-E92063)
![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![PyTorch](https://img.shields.io/badge/DeepLearning-PyTorch-EE4C2C?logo=pytorch&logoColor=white)

Mini-projet n°6 — IA — Licence 3 Mathématiques et Informatique — 2026-2027
**Auteures :** Rima Ben Arfi, Tasnim Ben Romdhane · **Établissement :** Faculté des Sciences Tunis
**Encadrante :** Mme Imen El Ghrissi

---

## 📑 Sommaire

1. [Objectif et problématique](#-objectif-et-problématique)
2. [Pipeline](#-pipeline)
3. [Dataset, taille et répartition des données](#-dataset-taille-et-répartition-des-données)
4. [Algorithmes et modèles utilisés](#-algorithmes-et-modèles-utilisés)
5. [Bibliothèques](#-bibliothèques)
6. [Prétraitement, méthode d'entraînement et protocole de test](#-prétraitement-méthode-dentraînement-et-protocole-de-test)
7. [Métriques d'évaluation](#-métriques-dévaluation)
8. [Installation et utilisation](#-installation-et-utilisation)
9. [Résultats obtenus](#-résultats-obtenus)
10. [Passage à l'échelle (300 critiques)](#-passage-à-léchelle-300-critiques)
11. [Analyse des erreurs](#-analyse-des-erreurs)
12. [Tableau de bord](#-tableau-de-bord)
13. [Difficultés et solutions](#-difficultés-et-solutions)
14. [Limites et perspectives](#-limites-et-perspectives)
15. [Répartition du travail](#-répartition-du-travail)
16. [Structure du dépôt](#-structure-du-dépôt)
17. [Annexe : prompt](#-annexe--prompt)
18. [Références](#-références)

---

## 🎯 Objectif et problématique

Une critique de film mélange souvent plusieurs opinions (« scénario original, mais mise en scène molle »). Une note globale ou un simple positif/négatif perd cette nuance.

Le projet repère, pour chaque critique, **les aspects abordés** et **le sentiment associé** :

| Aspect | Ce qu'il couvre |
|---|---|
| `scenario` | histoire, intrigue, dialogues |
| `acteurs` | jeu, casting, interprétation |
| `realisation` | mise en scène, images, effets spéciaux |
| `musique` | bande originale, ambiance sonore |
| `duree` | longueur, rythme |

Sentiments : `positif`, `negatif`, `neutre`.

**Problématique :** un petit LLM local (1,5 milliard de paramètres, sans carte graphique) fait-il mieux qu'une méthode simple par mots-clés, et sur quels aspects ?

**Réponse courte :**

- Le LLM est nettement meilleur sur le **sentiment** et le **rappel**, mais il **invente des aspects** absents (précision faible sur `musique` et `duree`).
- Les mots-clés sont très précis mais ratent la majorité des aspects, et leur jugement de sentiment (comptage de mots) est faible : 37 % de sentiments corrects.
- Un classifieur de sentiment **appris sur Allociné** (16 000 critiques) appliqué aux phrases trouvées par les mots-clés fait passer ce score à **63-82 %** selon les seuils.
- Un classifieur de détection entraîné sur nos seules 50 annotations n'apprend presque rien : l'échantillon est trop petit.
- Un réseau de neurones **TextCNN**, entraîné sur les mêmes 16 000 critiques, fait moins bien que TF-IDF sur les critiques entières (0,888 contre 0,922) et **à égalité** sur le sentiment des phrases d'aspect (42/51 chacun, sans zone neutre).
---

## 🧭 Pipeline

```mermaid
flowchart LR
    A[("Allociné<br/>test : 20 000 critiques")] --> B["preparer.py<br/>50 critiques"]
    B --> C["annotation.xlsx<br/>annotation manuelle"]
    B --> D["predire.py<br/>Qwen2.5 1.5B"]
    D --> E["predictions.json"]
    C --> F["evaluer.py / mots-cles.py"]
    E --> F
    F --> G["resultats.csv<br/>resultats_mots_cles.csv"]
    F --> H["erreurs.py → erreurs.csv"]
    H --> J["preparer-analyse.py<br/>analyse_erreurs.xlsx"]
    C --> N["entrainement.py<br/>détection (50 critiques)"]
    V[("Allociné<br/>validation : 20 000 critiques")] --> S["sentiment_allocine.py<br/>modele_sentiment.joblib"]
    S --> U["sentiment_aspects.py<br/>mots-clés + sentiment appris"]
    C --> U
    A --> K["preparer-300.py"]
    K --> L["predire-300.py<br/>predictions_300.json"]
    L --> M["verifier-300.py"]
    G --> I["dashboard.py<br/>Streamlit"]
    E --> I
    C --> I
    L --> I
        V --> W["cnn-etape5.py<br/>modele_cnn.pt (TextCNN)"]
    W --> X["sentiment-aspects-cnn.py<br/>resultats_sentiment_cnn.csv"]
    C --> X
```

---

## 📚 Dataset, taille et répartition des données

**Source :** jeu **Allociné** (`tblard/allocine`, [Hugging Face](https://huggingface.co/datasets/tblard/allocine)), critiques de films en français.

| Ensemble | Taille | Rôle |
|---|:---:|---|
| Allociné, partition `test` | 20 000 critiques | réservoir dans lequel on tire les échantillons à annoter et à analyser |
| Échantillon annoté | **50 critiques** | **jeu de test** : vérité terrain de toutes les métriques (`seed = 42`, 150 à 500 caractères) |
| Échantillon non annoté | 250 critiques | passage à l'échelle : distributions uniquement |
| Total analysé par le LLM | **300 critiques** | les 50 annotées + les 250 autres (`critiques_300.xlsx`) |
| Allociné, partition `validation` | 20 000 critiques | **entraînement du classifieur de sentiment** : 16 000 pour l'entraînement, 4 000 pour le test interne |
| Allociné, partition `train` | — | non utilisée |

**Annotation :** manuelle dans `annotation.xlsx`, 25 critiques par annotatrice.

**Règles d'annotation**

- Cellule **remplie** uniquement si la critique mentionne l'aspect.
- Cellule **vide** si l'aspect n'est pas mentionné.
- `neutre` = aspect mentionné avec un avis mitigé ou sans jugement clair. Ce n'est **pas** « non mentionné ».

**Fréquence des aspects (annotation, 50 critiques)**

| Aspect | Mentions | Part |
|---|:---:|:---:|
| scenario | 50 / 50 | 100 % |
| realisation | 38 / 50 | 76 % |
| acteurs | 30 / 50 | 60 % |
| duree | 7 / 50 | 14 % |
| musique | 6 / 50 | 12 % |

> Le jeu Allociné n'a pas de titre de film : l'analyse est faite **par aspect**, pas par film.

---

## 🧠 Algorithmes et modèles utilisés

six méthodes sont comparées :

| # | Méthode | Relève de l'IA ? | Principe |
|---|---|:---:|---|
| 1 | **LLM** `qwen2.5:1.5b` via Ollama | oui | grand modèle de langage (Transformer) **pré-entraîné**, utilisé en *zero-shot* (une consigne, aucun exemple, aucun ré-entraînement) ; sortie **contrainte par un schéma JSON** |
| 2 | **Mots-clés** (référence) | non | règles écrites à la main : listes de mots par aspect, découpage en phrases, comptage de mots positifs et négatifs |
| 3 | **Classifieur de détection** (`entrainement.py`) | oui | TF-IDF + régression logistique, supervisé sur nos 50 annotations : « l'aspect est-il mentionné ? » |
| 4 | **Classifieur de sentiment** (`sentiment_allocine.py`) | oui | TF-IDF (mots et paires de mots) + régression logistique, supervisé sur 16 000 critiques d'Allociné : sentiment global positif / négatif |
| 5 | **Mots-clés + classifieur de sentiment** (`sentiment_aspects.py`) | oui (en partie) | détection par mots-clés, sentiment des phrases retenues donné par le classifieur n°4 |
| 6 | **TextCNN** (`cnn-etape5.py`) | oui | réseau de neurones convolutif sur le texte : embeddings (100 dimensions) + convolutions 1D (filtres de 2, 3 et 4 mots, 64 chacun) + max-pooling + dropout 0,5 ; 2 287 778 paramètres ; supervisé sur 16 000 critiques Allociné, sentiment global positif / négatif |

**Tâche :** analyse de sentiment par aspect (*aspect-based sentiment analysis*), un problème de traitement automatique de la langue (NLP).

**Ce que nous n'avons pas fait :** nous n'avons **pas entraîné ni affiné le LLM**. Notre travail porte sur le prompt et le schéma de sortie, la construction d'une vérité terrain, la comparaison de méthodes, l'entraînement de petits classifieurs et l'analyse des erreurs.

**Où trouver chaque élément demandé**

| Élément | Section |
|---|---|
| Algorithme / modèle utilisé | [Algorithmes et modèles utilisés](#-algorithmes-et-modèles-utilisés) |
| Bibliothèques | [Bibliothèques](#-bibliothèques) |
| Dataset et sa source | [Dataset, taille et répartition](#-dataset-taille-et-répartition-des-données) |
| Taille et répartition des données | [Dataset, taille et répartition](#-dataset-taille-et-répartition-des-données) |
| Prétraitement | [Prétraitement, entraînement, protocole](#-prétraitement-méthode-dentraînement-et-protocole-de-test) |
| Méthode d'entraînement | [Prétraitement, entraînement, protocole](#-prétraitement-méthode-dentraînement-et-protocole-de-test) |
| Protocole de test | [Prétraitement, entraînement, protocole](#-prétraitement-méthode-dentraînement-et-protocole-de-test) |
| Métriques d'évaluation | [Métriques d'évaluation](#-métriques-dévaluation) |
| Résultats obtenus | [Résultats](#-résultats-obtenus) et [300 critiques](#-passage-à-léchelle-300-critiques) |
| Limites | [Limites et perspectives](#-limites-et-perspectives) |

---

## 📦 Bibliothèques

| Bibliothèque | Rôle |
|---|---|
| `datasets` (Hugging Face) | chargement du jeu Allociné (fichiers parquet) |
| `ollama` | exécution locale de `qwen2.5:1.5b` et appel depuis Python |
| `pydantic` | schéma des sorties (`Aspect`, `Resultat`), schéma JSON pour Ollama, validation des réponses |
| `pandas` | tableaux, lecture et écriture Excel/CSV, tableaux croisés |
| `openpyxl` | lecture et écriture des fichiers `.xlsx` |
| `scikit-learn` | TF-IDF, régression logistique, validation croisée, métriques |
| `joblib` | sauvegarde et rechargement du classifieur de sentiment (`modele_sentiment.joblib`) |
| `matplotlib` | graphiques |
| `streamlit` | tableau de bord interactif |
| `torch` (PyTorch) | construction et entraînement du TextCNN (embeddings, convolutions 1D) |

Environnement : Python 3.14, Windows 10, 8 Go de RAM, **sans GPU**.

---

## 🧪 Prétraitement, méthode d'entraînement et protocole de test

### Prétraitement

1. **Chargement** des partitions Allociné depuis les fichiers parquet.
2. **Filtrage par longueur** : critiques de **150 à 500 caractères** (assez longues pour mentionner plusieurs aspects, assez courtes pour être annotées à la main et traitées rapidement).
3. **Tirage aléatoire reproductible** (`seed = 42`) : 50 critiques à annoter, puis 250 autres pour les 300.
4. **Aucun nettoyage du texte** : la critique brute est envoyée au LLM. Les classifieurs utilisent TF-IDF, qui met le texte en minuscules.
5. **Annotation manuelle** : cellule vide = aspect non mentionné ; `positif`, `negatif` ou `neutre` sinon.
6. **Mots-clés** : découpage de la critique en phrases (`.`, `!`, `?`, `;`, saut de ligne), puis recherche des mots-clés de chaque aspect.
7. **TextCNN** : tokenisation en mots et ponctuation (`!`, `?`), **sans suppression des stop words** pour garder les négations (« pas », « ne ») ; vocabulaire de **22 296 mots** (mots vus au moins 3 fois), construit sur l'entraînement seul pour éviter la fuite de données ; critiques coupées ou complétées à **120 mots** (30 % dépassent cette longueur).

### Méthode d'entraînement

1. **LLM : aucun entraînement.** `qwen2.5:1.5b` est utilisé tel quel (*zero-shot*), sans *fine-tuning* ni exemples dans le prompt.
2. **Classifieur de détection** (`entrainement.py`) :
   - tâche : pour un aspect, prédire si la critique le **mentionne** (1) ou non (0) ; le sentiment n'est pas prédit ;
   - données : les 50 critiques annotées ; modèle : `TfidfVectorizer` + `LogisticRegression(class_weight="balanced")`, un modèle par aspect ;
   - `scenario` est exclu (50/50 mentionné : une seule classe) ;
   - évaluation par **validation croisée stratifiée à 5 plis** (`seed = 42`) : chaque critique est testée par un modèle qui ne l'a jamais vue.
3. **Classifieur de sentiment** (`sentiment_allocine.py`) :
   - données : partition `validation` d'Allociné (20 000 critiques : 10 204 négatives, 9 796 positives), étiquette **globale** positif / négatif ;
   - découpage stratifié 80 % / 20 % : **16 000** pour l'entraînement, **4 000** pour le test interne (`seed = 42`) ;
   - modèle : `TfidfVectorizer` (mots et paires de mots, `min_df = 3`, `sublinear_tf`) + `LogisticRegression` ;
   - résultat sur le test interne : **accuracy 0,922** (précision, rappel et F1 d'environ 0,92 pour chaque classe) ;
   - **pas de fuite de données** : les 50 critiques annotées viennent de la partition `test`, jamais vue à l'entraînement.
4. **TextCNN** (`cnn-etape5.py`) :
   - mêmes données et même découpage que le classifieur de sentiment : 16 000 critiques pour l'entraînement, 4 000 pour le test (`seed = 42`) ;
   - **6 époques**, lots de 64, optimiseur Adam (taux d'apprentissage 0,001), perte d'entropie croisée ;
   - résultat sur le test interne : **accuracy 0,888** (précision et rappel d'environ 0,89 pour chaque classe) ;
   - **surapprentissage modéré** : accuracy 0,965 sur l'entraînement contre 0,888 sur le test.

### Protocole de test

1. Même prompt, même modèle et mêmes paramètres Ollama (valeurs par défaut) pour toutes les critiques.
2. Chaque réponse du LLM est **validée** avec Pydantic (taux de JSON valides).
3. Pour chacun des 5 aspects, la sortie de chaque méthode est comparée à l'annotation manuelle **sur les 50 critiques** : détection (précision, rappel, F1) puis sentiment correct.
4. Toutes les méthodes sont évaluées **de la même façon sur les mêmes 50 critiques**. Le classifieur de détection est évalué par validation croisée.
5. La méthode « mots-clés + classifieur de sentiment » détecte les mêmes aspects que les mots-clés : le **dénominateur** du sentiment correct est donc identique, ce qui rend la comparaison équitable.
6. Une méthode triviale « **toujours oui** » (annoncer chaque aspect dans chaque critique) sert de plancher pour lire les F1.
7. Sur les 250 critiques non annotées, aucune précision ni aucun rappel n'est calculé : seulement des **distributions**.
8. Les erreurs sont classées automatiquement (`erreurs.py`), puis **10 sont relues à la main**.
9. **TextCNN contre TF-IDF** : mêmes phrases, mêmes 51 cas (aspects trouvés à la fois par l'annotation et par les mots-clés), mêmes seuils (0.5/0.5, 0.4/0.6, 0.3/0.7). Seul le jugement de sentiment change.
---

## 📏 Métriques d'évaluation

| Métrique | Signification |
|---|---|
| Précision | part des aspects annoncés qui sont réellement mentionnés |
| Rappel | part des aspects mentionnés qui sont retrouvés |
| F1 | moyenne harmonique précision / rappel |
| Sentiment correct | sentiments identiques parmi les aspects trouvés à la fois par l'annotation et par la méthode |
| JSON valides | part des sorties du LLM conformes au schéma Pydantic |
| Accuracy | part de bonnes prédictions du classifieur de sentiment sur le test interne |
| Validation croisée (5 plis) | moyenne sur 5 découpages entraînement/test, pour le classifieur de détection |

---

## ⚙️ Installation et utilisation

**Prérequis :** Python 3.10+ et [Ollama](https://ollama.com).

```bash
python -m venv venv
venv\Scripts\activate            # Windows  (Linux/macOS : source venv/bin/activate)
pip install datasets ollama pydantic scikit-learn joblib pandas matplotlib streamlit openpyxl torch
ollama pull qwen2.5:1.5b
```

Exécuter dans cet ordre :

```bash
python preparer.py             # 1. crée annotation.xlsx (annoter à la main ensuite)
python predire.py              # 2. LLM sur 50 critiques → predictions.json
python evaluer.py              # 3. métriques du LLM → resultats.csv
python mots-cles.py            # 4. métriques des mots-clés
python erreurs.py              # 5. erreurs classées → erreurs.csv
python preparer-analyse.py     # 6. 10 erreurs à commenter → analyse_erreurs.xlsx
python preparer-300.py         # 7. crée critiques_300.xlsx
python predire-300.py          # 8. LLM sur 300 critiques (relancer si arrêt)
python verifier-300.py         # 9. contrôle des 300 sorties
python entrainement.py         # 10. classifieur de détection → resultats_entrainement.csv
python sentiment_allocine.py   # 11. classifieur de sentiment sur Allociné → modele_sentiment.joblib
python sentiment_aspects.py    # 12. mots-clés + sentiment appris → resultats_sentiment_aspects.csv
python cnn-etape5.py             # 13. entraîne le TextCNN → modele_cnn.pt
python cnn-etape6.py             # 14. évalue le TextCNN contre TF-IDF (4 000 critiques)
python sentiment-aspects-cnn.py  # 15. mots-clés + TextCNN / TF-IDF → resultats_sentiment_cnn.csv
streamlit run dashboard.py     # 16. dashboard → http://localhost:8501
```

> Sur un PC de 8 Go de RAM sans GPU : 15 à 50 s par critique (environ 25 s en moyenne), soit environ 2 h pour 300 critiques. L'entraînement des classifieurs prend quelques secondes à une minute ; le téléchargement d'Allociné dépend de la connexion.

---

## 📊 Résultats obtenus

JSON valides du LLM : **50 / 50** (et **300 / 300** sur l'échantillon étendu).

### 1. LLM contre mots-clés (50 critiques annotées)

**F1 par aspect**

| Aspect | LLM | Mots-clés |
|---|:---:|:---:|
| scenario | 1.00 | 0.55 |
| acteurs | 0.73 | 0.73 |
| realisation | 0.81 | 0.48 |
| musique | 0.21 | 0.29 |
| duree | 0.10 | 0.25 |

**Précision / rappel**

| Aspect | LLM — Précision | LLM — Rappel | Mots-clés — Précision | Mots-clés — Rappel |
|---|:---:|:---:|:---:|:---:|
| scenario | 1.00 | 1.00 | 1.00 | 0.38 |
| acteurs | 0.60 | 0.93 | 0.95 | 0.60 |
| realisation | 0.74 | 0.89 | 1.00 | 0.32 |
| musique | 0.12 | 0.67 | 1.00 | 0.17 |
| duree | 0.06 | 0.29 | 1.00 | 0.14 |

**Sentiment correct**

| Aspect | LLM | Mots-clés (comptage) |
|---|:---:|:---:|
| scenario | 40 / 50 | 7 / 19 |
| acteurs | 21 / 28 | 7 / 18 |
| realisation | 18 / 34 | 4 / 12 |
| musique | 2 / 4 | 1 / 1 |
| duree | 2 / 2 | 0 / 1 |

**Lecture**

- Le **LLM** a un rappel élevé mais **ajoute des aspects absents** (précision faible sur `musique` et `duree`).
- Les **mots-clés** sont précis mais **ratent beaucoup d'aspects** (listes limitées, formulations indirectes non comprises).
- Sur le **sentiment**, le LLM est nettement meilleur que le comptage de mots (ex. 40/50 contre 7/19 sur `scenario`).
- Le F1 de 1,00 sur `scenario` est **trivial** (aspect présent dans 50/50 critiques) : la comparaison pertinente porte sur le sentiment.
- `musique` (6) et `duree` (7) ont **très peu d'exemples** : scores peu fiables.

### 2. Classifieur de détection entraîné sur les 50 annotations

Validation croisée à 5 plis, détection uniquement, comparée à la méthode triviale « toujours oui ».

| Aspect | Mentionné dans | « Toujours oui » (F1) | Classifieur (P / R / F1) | LLM (F1) | Mots-clés (F1) |
|---|:---:|:---:|:---:|:---:|:---:|
| scenario | 100 % | 1.00 | non entraînable (1 seule classe) | 1.00 | 0.55 |
| acteurs | 60 % | 0.75 | 0.56 / 0.73 / **0.64** | 0.73 | 0.73 |
| realisation | 76 % | 0.86 | 0.74 / 0.92 / **0.82** | 0.81 | 0.48 |
| musique | 12 % | 0.21 | 0.00 / 0.00 / **0.00** | 0.21 | 0.29 |
| duree | 14 % | 0.25 | 0.00 / 0.00 / **0.00** | 0.10 | 0.25 |

**Lecture**

- Le classifieur **n'apprend rien d'utile** pour `musique` et `duree` (6 et 7 exemples, environ un par pli).
- Sur `acteurs` et `realisation`, il **ne dépasse pas** « toujours oui » : 50 critiques ne suffisent pas pour apprendre mieux que la fréquence de l'aspect.
- Ce plancher montre aussi que les F1 se lisent avec la fréquence de l'aspect : sur `musique`, le LLM (0,21) ne fait pas mieux que « toujours oui » ; sur `duree`, il fait moins bien (0,10 contre 0,25), car il annonce des aspects absents.

### 3. Mots-clés + classifieur de sentiment appris sur Allociné

La détection reste celle des mots-clés ; le sentiment des phrases retenues est donné par le classifieur appris sur 16 000 critiques. La probabilité « positif » est moyennée sur les phrases, puis convertie selon deux seuils (entre les deux : `neutre`).

| Aspect | Mots-clés (comptage) | Seuils 0.5 / 0.5 (sans neutre) | **Seuils 0.4 / 0.6 (choix de départ)** | Seuils 0.3 / 0.7 | LLM (indicatif) |
|---|:---:|:---:|:---:|:---:|:---:|
| scenario | 7 / 19 | 17 / 19 | **14 / 19** | 12 / 19 | 40 / 50 |
| acteurs | 7 / 18 | 13 / 18 | **12 / 18** | 10 / 18 | 21 / 28 |
| realisation | 4 / 12 | 10 / 12 | **9 / 12** | 8 / 12 | 18 / 34 |
| musique | 1 / 1 | 1 / 1 | **1 / 1** | 1 / 1 | 2 / 4 |
| duree | 0 / 1 | 1 / 1 | **1 / 1** | 1 / 1 | 2 / 2 |
| **Total** | **19 / 51 (37 %)** | 42 / 51 (82 %) | **37 / 51 (73 %)** | 32 / 51 (63 %) | 83 / 118 (70 %) |

**Lecture**

- Quel que soit le seuil, le classifieur appris **dépasse nettement le comptage de mots** (63 à 82 % contre 37 %) : apprendre sur 16 000 critiques apporte un gain réel.
- La **détection** n'est pas modifiée : précision, rappel et F1 restent ceux des mots-clés.
- Le seuil `0.4 / 0.6` a été **fixé avant de regarder les résultats** ; les trois réglages sont donnés pour montrer la sensibilité, sans retenir le meilleur sur les 50 critiques (ce serait ajuster le réglage sur les données d'évaluation).
- Plus la zone `neutre` est large, plus le score baisse : le classifieur est binaire et ne reconnaît pas un vrai avis mitigé.
- La comparaison avec le LLM est **indicative** : les dénominateurs diffèrent.
- `musique` et `duree` n'ont qu'un exemple chacun : aucune conclusion à en tirer.
### 4. TextCNN (deep learning) contre TF-IDF

Réseau de neurones convolutif sur le texte, entraîné sur les mêmes 16 000 critiques Allociné
que le classifieur TF-IDF et testé sur les mêmes 4 000.

**Sentiment global (4 000 critiques de test)**

| Modèle | Type | Accuracy | Erreurs |
|---|---|:---:|:---:|
| TF-IDF + régression logistique | ML classique | **0,922** | 313 |
| TextCNN | deep learning | 0,888 | 447 |

**Sentiment correct sur les phrases d'aspect (51 cas)**

| Aspect | TF-IDF 0.5/0.5 | TextCNN 0.5/0.5 | TF-IDF 0.4/0.6 | TextCNN 0.4/0.6 | TF-IDF 0.3/0.7 | TextCNN 0.3/0.7 |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| scenario | 17 / 19 | 17 / 19 | 14 / 19 | 17 / 19 | 12 / 19 | 15 / 19 |
| acteurs | 13 / 18 | 13 / 18 | 12 / 18 | 13 / 18 | 10 / 18 | 11 / 18 |
| realisation | 10 / 12 | 10 / 12 | 9 / 12 | 10 / 12 | 8 / 12 | 10 / 12 |
| musique | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 |
| duree | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 |
| **Total** | **42 / 51 (82 %)** | **42 / 51 (82 %)** | 37 / 51 (73 %) | 42 / 51 (82 %) | 32 / 51 (63 %) | 38 / 51 (75 %) |

Référence : mots-clés avec comptage de mots = 19 / 51 (37 %).

**Lecture**

- Sur les critiques entières, TF-IDF est meilleur (0,922 contre 0,888). Le TextCNN surapprend
  (accuracy 0,965 sur l'entraînement, 0,888 sur le test).
- Sur les phrases d'aspect, les deux modèles sont **à égalité** sans zone neutre (42/51).
- L'avance du TextCNN aux seuils 0.4/0.6 et 0.3/0.7 vient de ses probabilités très tranchées :
  2 % des moyennes tombent entre 0,4 et 0,6, contre 17 % pour TF-IDF (sur 52 aspects trouvés
  par les mots-clés). Elle ne prouve pas qu'il juge mieux.
- Les deux modèles se trompent sur la litote « Ce n'est pas mal du tout » (probabilité positive
  de 0,04 pour le TextCNN et 0,07 pour TF-IDF).
- Avec 51 cas, les écarts ne sont pas significatifs.
---

## 📈 Passage à l'échelle (300 critiques)

Les 250 critiques supplémentaires **n'ont pas d'annotation** : on mesure seulement des distributions.

- JSON valides : **300 / 300**
- Aspects renvoyés par critique : **4,55** en moyenne (sur 5 possibles)

| Aspect | négatif | neutre | positif | Total | Part des 300 | Annotation (sur 50) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| scenario | 102 | 63 | 132 | 297 | 99 % | 100 % |
| realisation | 67 | 120 | 111 | 298 | 99 % | 76 % |
| acteurs | 57 | 115 | 104 | 276 | 92 % | 60 % |
| duree | 44 | 169 | 54 | 267 | 89 % | 14 % |
| musique | 41 | 153 | 32 | 226 | 75 % | 12 % |

**Interprétation :** le modèle renvoie presque tous les aspects pour presque toutes les critiques et utilise `neutre` comme valeur par défaut pour les aspects non mentionnés. La distribution est donc **gonflée** ; seules les 50 critiques annotées servent de référence pour les métriques.

---

## 🔍 Analyse des erreurs

`erreurs.py` classe chaque désaccord entre l'annotation et le LLM (50 critiques × 5 aspects) :

| Type | Définition | Nombre |
|---|---|:---:|
| Aspect inventé | le modèle annonce un aspect non mentionné | **93** |
| Mauvais sentiment | aspect trouvé avec un sentiment différent | 35 |
| Aspect raté | aspect mentionné mais non trouvé | 13 |
| **Total** | | **141** |

| Aspect | inventé | raté | mauvais sentiment |
|---|:---:|:---:|:---:|
| scenario | 0 | 0 | 10 |
| acteurs | 19 | 2 | 7 |
| realisation | 12 | 4 | 16 |
| musique | 29 | 2 | 2 |
| duree | 33 | 5 | 0 |

**Relecture manuelle de 10 erreurs** (4 inventés, 4 mauvais sentiments, 2 ratés, fichier `analyse_erreurs.xlsx`) :

| id | Aspect | Type | Annotation | Modèle | Le modèle a raison ? | Explication |
|---|---|---|:---:|:---:|:---:|---|
| 237 | musique | inventé | — | neutre | non | la critique parle de la photo, du rythme et de la fin |
| 3552 | musique | inventé | — | négatif | non | aucune allusion à la musique |
| 3895 | durée | inventé | — | neutre | non | la durée n'est jamais évoquée |
| 17860 | durée | inventé | — | neutre | non | seule la musique de Beethoven est citée |
| 3006 | réalisation | mauvais sentiment | neutre | négatif | **oui** | « scènes qui se ressemblent » est négatif |
| 1004 | réalisation | mauvais sentiment | négatif | neutre | **oui** | réalisation non citée : notre `négatif` extrapolait |
| 4784 | acteurs | mauvais sentiment | négatif | neutre | **oui** | aucun acteur cité (reproches au réalisateur) |
| 3895 | réalisation | mauvais sentiment | positif | neutre | **oui** | éloges sur le rôle d'Attal et l'histoire |
| 3035 | durée | raté | négatif | — | non | durée suggérée par « perdu 1h40 » |
| 11192 | musique | raté | négatif | — | non | musique citée dans une énumération moqueuse |

**Enseignements**

1. Le modèle **invente** `musique` et `duree`, souvent avec `neutre` (3 cas sur 4).
2. Les aspects **ratés** sont des mentions implicites que le petit modèle ne capte pas.
3. **4 erreurs sur 10 viennent de notre annotation** : nous avions généralisé un sentiment à un aspect non cité au lieu de laisser la cellule vide.

> L'annotation **n'a pas été corrigée** : les 35 erreurs de sentiment sont probablement un peu surestimées.

---

## 🖥️ Tableau de bord

`streamlit run dashboard.py` ouvre quatre onglets :

| Onglet | Contenu |
|---|---|
| Comparaison | métriques LLM et mots-clés, graphique des F1 |
| Critique par critique | texte, annotation et sortie du modèle côte à côte |
| Aspects du modèle | répartition des sentiments par aspect (50 critiques) |
| Vue 300 critiques | distributions sur 300 critiques, taux de mention modèle vs annotation |

![Dashboard — onglet Comparaison](docs/dashboard_comparaison.png) 
![Dashboard — onglet Cnn](docs/dashboard_cnn.png)

![Dashboard — onglet Vue 300 critiques](docs/dashboard_300.png)

> 📸 Ajouter les captures dans le dossier `docs/` avec ces noms de fichiers.

---

## 🛠️ Difficultés et solutions

| Difficulté | Solution |
|---|---|
| Sorties du LLM non structurées | JSON contraint (`format`) + validation Pydantic : 300/300 valides |
| Lenteur sans GPU (≈ 2 h pour 300 critiques) | Sauvegarde après chaque critique, reprise automatique, réutilisation des 50 résultats |
| Le modèle invente des aspects | Consigne explicite dans le prompt, analyse d'erreurs ; piste : few-shot |
| Ambiguïté de `neutre` | Règles d'annotation écrites |
| Défauts de notre annotation | Documentés dans l'analyse d'erreurs |
| Peu d'exemples `musique` / `duree` | Signalé comme limite |
| 50 annotations trop peu nombreuses pour entraîner un classifieur de détection | Résultat présenté honnêtement face à la méthode « toujours oui » |
| Sentiment des mots-clés très faible (37 %) | Classifieur de sentiment entraîné sur 16 000 critiques d'Allociné : 63 à 82 % |
| Choix des seuils du classifieur de sentiment | Seuil de départ fixé à l'avance, trois réglages rapportés |
| Pas de titre de film | Analyse par aspect |
| TextCNN moins bon que TF-IDF et début de surapprentissage (0,965 train / 0,888 test) | Résultat présenté tel quel ; piste : entraîner sur les 160 000 critiques de `train` |
| Probabilités du TextCNN très tranchées : zone neutre presque vide (2 %) | Comparaison mise en avant sans neutre (seuils 0.5/0.5) |
---

## ⚠️ Limites et perspectives

**Limites**

- Petit modèle : invente des aspects, comprend mal l'ironie et les formulations indirectes.
- 50 critiques annotées seulement ; `musique` (6) et `duree` (7) peu fiables.
- Annotation par deux personnes, **sans mesure d'accord**.
- Annotation imparfaite, revue d'erreurs partielle (10 cas, uniquement des désaccords).
- 250 critiques sans annotation : distributions gonflées.
- Classifieur de détection : 50 exemples ne suffisent pas ; aucun gain pour `musique` et `duree`, pas mieux que « toujours oui » sur `acteurs` et `realisation`.
- Classifieur de sentiment : appris sur des critiques **entières** avec une étiquette globale, puis appliqué à des **phrases courtes** ; il ne connaît pas `neutre` ; les résultats dépendent des seuils.
- Méthode par mots-clés volontairement simple.
- TextCNN : appris de zéro sur 16 000 critiques, il ne dépasse pas TF-IDF ; ses probabilités très tranchées le rendent peu adapté à la classe `neutre` ; les 160 000 critiques de la partition `train` n'ont pas été utilisées.

**Fait**

- [x] Sortie JSON contrainte et validée
- [x] Méthode par mots-clés
- [x] Précision, rappel, F1 par aspect
- [x] Analyse d'erreurs (141 classées, 10 relues)
- [x] Dashboard Streamlit (4 onglets)
- [x] Exécution sur 300 critiques avec reprise
- [x] Classifieur de détection entraîné (validation croisée)
- [x] Classifieur de sentiment entraîné sur Allociné (16 000 critiques)
- [x] TextCNN (deep learning) entraîné et comparé à TF-IDF

**À faire**

- [ ] Revoir les 35 désaccords de sentiment et corriger l'annotation
- [ ] Mesurer l'accord entre annotatrices (kappa de Cohen)
- [ ] Prompt few-shot interdisant d'inventer des aspects
- [ ] Tester un modèle plus grand (3B ou 7B)
- [ ] Annoter plus de critiques avec `musique` et `duree`
- [ ] Enrichir les listes de mots-clés
- [ ] Entraîner un modèle de sentiment avec une vraie classe `neutre`

---

## 👥 Répartition du travail

| Membre | Tâches |
|---|---|
| Rima Ben Arfi | Annotation de 25 critiques ; *[à compléter : scripts, rédaction…]* |
| Tasnim Ben Romdhane | Annotation de 25 critiques ; *[à compléter : scripts, rédaction…]* |
| Ensemble | *[à compléter : le reste du travail]* |

---

## 🗂️ Structure du dépôt

```
project 6 ia/
├── preparer.py                       # tire 50 critiques, crée annotation.xlsx
├── predire.py                        # LLM sur 50 critiques → predictions.json
├── evaluer.py                        # métriques du LLM → resultats.csv
├── mots-cles.py                      # méthode par mots-clés → resultats_mots_cles.csv
├── erreurs.py                        # erreurs classées → erreurs.csv
├── preparer-analyse.py               # 10 erreurs → analyse_erreurs.xlsx
├── preparer-300.py                   # 300 critiques → critiques_300.xlsx
├── predire-300.py                    # LLM sur 300 critiques (reprise auto)
├── verifier-300.py                   # contrôle des 300 sorties
├── entrainement.py                   # classifieur de détection → resultats_entrainement.csv
├── sentiment_allocine.py             # classifieur de sentiment → modele_sentiment.joblib
├── sentiment_aspects.py              # mots-clés + sentiment appris → resultats_sentiment_aspects.csv
├── dashboard.py                      # tableau de bord Streamlit
├── extraction.py                     # test d'extraction
├── test.py                           # test datasets + Ollama
├── annotation.xlsx                   # vérité terrain (50 critiques)
├── predictions.json                  # sorties du LLM (50)
├── predictions_300.json              # sorties du LLM (300)
├── critiques_300.xlsx                # les 300 critiques
├── resultats.csv                     # métriques du LLM
├── resultats_mots_cles.csv           # métriques des mots-clés
├── resultats_entrainement.csv        # métriques du classifieur de détection
├── resultats_sentiment_aspects.csv   # sentiment correct : mots-clés + sentiment appris
├── modele_sentiment.joblib           # classifieur de sentiment sauvegardé
├── erreurs.csv                       # erreurs classées
├── analyse_erreurs.xlsx              # analyse manuelle de 10 erreurs
├── docs/                             # captures d'écran
├── requirements.txt
└── README.md
├── cnn-etape5.py                     # entraîne le TextCNN → modele_cnn.pt
├── cnn-etape6.py                     # évalue le TextCNN contre TF-IDF
├── sentiment-aspects-cnn.py          # mots-clés + TextCNN / TF-IDF → resultats_sentiment_cnn.csv
├── modele_cnn.pt                     # TextCNN sauvegardé
├── resultats_sentiment_cnn.csv       # sentiment correct : TF-IDF et TextCNN
```

---

## 🧾 Annexe : prompt

```text
Analyse cette critique de film. Repère les aspects dont elle parle
parmi : scenario, acteurs, realisation, musique, duree.
Pour chaque aspect, donne le sentiment (positif, negatif ou neutre)
et l'extrait de la critique. Si un aspect n'est pas mentionné,
ne l'ajoute pas.

Critique : <texte de la critique>
```

---

## 📎 Références

- [`tblard/allocine`](https://huggingface.co/datasets/tblard/allocine) (Hugging Face)
- [Ollama](https://ollama.com) · [Qwen2.5](https://ollama.com/library/qwen2.5)
- [Pydantic](https://docs.pydantic.dev) · [scikit-learn](https://scikit-learn.org) · [Streamlit](https://streamlit.io)
