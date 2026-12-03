# 🎬 Analyse de critiques de films par aspect

**Extraction d'aspects et de sentiments avec un LLM local (Qwen2.5 1.5B via Ollama), comparée à une méthode par mots-clés.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Ollama](https://img.shields.io/badge/LLM-Qwen2.5%201.5B-000000)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Pydantic](https://img.shields.io/badge/Validation-Pydantic-E92063)

Mini-projet n°6 — IA — Licence 3 Mathématiques et Informatique — 2026-2027
**Auteures :** Rima Ben Arfi, Tasnim Ben Romdhane · **Établissement :** Faculté des Sciences Tunis

---

## 📑 Sommaire

1. [Objectif et problématique](#-objectif-et-problématique)
2. [Pipeline](#-pipeline)
3. [Données et annotation](#-données-et-annotation)
4. [Méthodes](#-méthodes)
5. [Installation et utilisation](#-installation-et-utilisation)
6. [Résultats](#-résultats)
7. [Passage à l'échelle (300 critiques)](#-passage-à-léchelle-300-critiques)
8. [Analyse des erreurs](#-analyse-des-erreurs)
9. [Tableau de bord](#-tableau-de-bord)
10. [Difficultés et solutions](#-difficultés-et-solutions)
11. [Limites et perspectives](#-limites-et-perspectives)
12. [Répartition du travail](#-répartition-du-travail)
13. [Structure du dépôt](#-structure-du-dépôt)
14. [Annexe : prompt](#-annexe--prompt)
15. [Références](#-références)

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

**Réponse courte :** le LLM est nettement meilleur sur le **sentiment** et le **rappel**, mais il **invente des aspects** absents (précision faible sur `musique` et `duree`). Les mots-clés sont très précis mais ratent la majorité des aspects.

---

## 🧭 Pipeline

```mermaid
flowchart LR
    A[("Allociné<br/>20 000 critiques (test)")] --> B["preparer.py<br/>50 critiques"]
    B --> C["annotation.xlsx<br/>annotation manuelle"]
    B --> D["predire.py<br/>Qwen2.5 1.5B"]
    D --> E["predictions.json"]
    C --> F["evaluer.py / mots-cles.py"]
    E --> F
    F --> G["resultats.csv<br/>resultats_mots_cles.csv"]
    F --> H["erreurs.py → erreurs.csv"]
    H --> J["preparer-analyse.py<br/>analyse_erreurs.xlsx"]
    A --> K["preparer-300.py"]
    K --> L["predire-300.py<br/>predictions_300.json"]
    L --> M["verifier-300.py"]
    G --> I["dashboard.py<br/>Streamlit"]
    E --> I
    C --> I
    L --> I
```

---

## 📚 Données et annotation

| Élément | Détail |
|---|---|
| Source | Jeu **Allociné** (`tblard/allocine`, Hugging Face), critiques en français |
| Partition | `test` (20 000 critiques) |
| Échantillon annoté | 50 critiques au hasard (`seed = 42`), 150 à 500 caractères |
| Annotation | Manuelle dans `annotation.xlsx` : 25 critiques par annotatrice |
| Échantillon étendu | 300 critiques (les 50 + 250 autres), dans `critiques_300.xlsx` |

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

## 🔬 Méthodes

### 1. LLM (Ollama)

- Modèle `qwen2.5:1.5b`, exécuté en local.
- Sortie **contrainte en JSON** (paramètre `format` d'Ollama) avec un schéma **Pydantic**, puis validée avec `Resultat.model_validate_json(...)`.

```python
class Aspect(BaseModel):
    aspect: Literal["scenario", "acteurs", "realisation", "musique", "duree"]
    sentiment: Literal["positif", "negatif", "neutre"]
    extrait: str

class Resultat(BaseModel):
    aspects: List[Aspect]
```

- `predire-300.py` sauvegarde après chaque critique et **reprend automatiquement** après un arrêt.

### 2. Mots-clés (référence)

- Une liste de mots par aspect (ex. « musique », « bande originale »).
- Découpage en phrases, retenue des phrases contenant un mot-clé.
- Sentiment = comparaison du nombre de mots positifs et négatifs.

### 3. Métriques (par aspect)

| Métrique | Signification |
|---|---|
| Précision | part des aspects annoncés qui sont réellement mentionnés |
| Rappel | part des aspects mentionnés qui sont retrouvés |
| F1 | moyenne harmonique précision / rappel |
| Sentiment correct | sentiments identiques parmi les aspects trouvés par les deux |
| JSON valides | part des sorties conformes au schéma |

---

## ⚙️ Installation et utilisation

**Prérequis :** Python 3.10+ et [Ollama](https://ollama.com).

```bash
python -m venv venv
venv\Scripts\activate            # Windows  (Linux/macOS : source venv/bin/activate)
pip install datasets ollama pydantic scikit-learn pandas matplotlib streamlit openpyxl
ollama pull qwen2.5:1.5b
```

Exécuter dans cet ordre :

```bash
python preparer.py           # 1. crée annotation.xlsx (annoter à la main ensuite)
python predire.py            # 2. LLM sur 50 critiques → predictions.json
python evaluer.py            # 3. métriques du LLM → resultats.csv
python mots-cles.py          # 4. métriques des mots-clés
python erreurs.py            # 5. erreurs classées → erreurs.csv
python preparer-analyse.py   # 6. 10 erreurs à commenter → analyse_erreurs.xlsx
python preparer-300.py       # 7. crée critiques_300.xlsx
python predire-300.py        # 8. LLM sur 300 critiques (relancer si arrêt)
python verifier-300.py       # 9. contrôle des 300 sorties
streamlit run dashboard.py   # 10. dashboard → http://localhost:8501
```

> Sur un PC de 8 Go de RAM sans GPU : 15 à 50 s par critique (environ 25 s en moyenne), soit environ 2 h pour 300 critiques.

---

## 📊 Résultats

JSON valides : **50 / 50** (et **300 / 300** sur l'échantillon étendu).

### F1 par aspect

| Aspect | LLM | Mots-clés |
|---|:---:|:---:|
| scenario | 1.00 | 0.55 |
| acteurs | 0.73 | 0.73 |
| realisation | 0.81 | 0.48 |
| musique | 0.21 | 0.29 |
| duree | 0.10 | 0.25 |

### Précision / rappel

| Aspect | LLM — Précision | LLM — Rappel | Mots-clés — Précision | Mots-clés — Rappel |
|---|:---:|:---:|:---:|:---:|
| scenario | 1.00 | 1.00 | 1.00 | 0.38 |
| acteurs | 0.60 | 0.93 | 0.95 | 0.60 |
| realisation | 0.74 | 0.89 | 1.00 | 0.32 |
| musique | 0.12 | 0.67 | 1.00 | 0.17 |
| duree | 0.06 | 0.29 | 1.00 | 0.14 |

### Sentiment correct

| Aspect | LLM | Mots-clés |
|---|:---:|:---:|
| scenario | 40 / 50 | 7 / 19 |
| acteurs | 21 / 28 | 7 / 18 |
| realisation | 18 / 34 | 4 / 12 |
| musique | 2 / 4 | 1 / 1 |
| duree | 2 / 2 | 0 / 1 |

### Lecture

- Le **LLM** a un rappel élevé mais **ajoute des aspects absents** (précision faible sur `musique` et `duree`).
- Les **mots-clés** sont précis mais **ratent beaucoup d'aspects** (listes limitées, formulations indirectes non comprises).
- Sur le **sentiment**, le LLM est nettement meilleur (ex. 40/50 contre 7/19 sur `scenario`).
- Le F1 de 1,00 sur `scenario` est **trivial** (aspect présent dans 50/50 critiques) : la comparaison pertinente porte sur le sentiment.
- `musique` (6) et `duree` (7) ont **très peu d'exemples** : scores peu fiables.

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

`erreurs.py` classe chaque désaccord (50 critiques × 5 aspects) :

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

1. Le modèle **invente** `musique` et `duree`, souvent avec `neutre`.
2. Les aspects **ratés** sont des mentions implicites (« perdu 1h40 », moquerie noyée dans une énumération).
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
| Pas de titre de film | Analyse par aspect |

---

## ⚠️ Limites et perspectives

**Limites**

- Petit modèle : invente des aspects, comprend mal l'ironie et les formulations indirectes.
- 50 critiques annotées seulement ; `musique` (6) et `duree` (7) peu fiables.
- Annotation par deux personnes, **sans mesure d'accord**.
- Annotation imparfaite, revue d'erreurs partielle (10 cas, uniquement des désaccords).
- 250 critiques sans annotation : distributions gonflées.
- Méthode par mots-clés volontairement simple.

**Fait**

- [x] Sortie JSON contrainte et validée
- [x] Méthode par mots-clés
- [x] Précision, rappel, F1 par aspect
- [x] Analyse d'erreurs (141 classées, 10 relues)
- [x] Dashboard Streamlit (4 onglets)
- [x] Exécution sur 300 critiques avec reprise

**À faire**

- [ ] Revoir les 35 désaccords de sentiment et corriger l'annotation
- [ ] Mesurer l'accord entre annotatrices (kappa de Cohen)
- [ ] Prompt few-shot interdisant d'inventer des aspects
- [ ] Tester un modèle plus grand (3B ou 7B)
- [ ] Annoter plus de critiques avec `musique` et `duree`
- [ ] Enrichir les listes de mots-clés

---

## 👥 Répartition du travail

| Membre | Tâches |
|---|---|
| Rima Ben Arfi | Annotation de 25 critiques ; *[à compléter : scripts, rédaction…]* |
| Tasnim Ben Romdhane | Annotation de 25 critiques ; *[à compléter : scripts, rédaction…]* |
| Ensemble | *[ le reste du travaille]* |

---

## 🗂️ Structure du dépôt

```
project 6 ia/
├── preparer.py              # tire 50 critiques, crée annotation.xlsx
├── predire.py               # LLM sur 50 critiques → predictions.json
├── evaluer.py               # métriques du LLM → resultats.csv
├── mots-cles.py             # méthode par mots-clés → resultats_mots_cles.csv
├── erreurs.py               # erreurs classées → erreurs.csv
├── preparer-analyse.py      # 10 erreurs → analyse_erreurs.xlsx
├── preparer-300.py          # 300 critiques → critiques_300.xlsx
├── predire-300.py           # LLM sur 300 critiques (reprise auto)
├── verifier-300.py          # contrôle des 300 sorties
├── dashboard.py             # tableau de bord Streamlit
├── extraction.py            # test d'extraction
├── test.py                  # test datasets + Ollama
├── annotation.xlsx          # vérité terrain (50 critiques)
├── predictions.json         # sorties du LLM (50)
├── predictions_300.json     # sorties du LLM (300)
├── critiques_300.xlsx       # les 300 critiques
├── resultats.csv            # métriques du LLM
├── resultats_mots_cles.csv  # métriques des mots-clés
├── erreurs.csv              # erreurs classées
├── analyse_erreurs.xlsx     # analyse manuelle de 10 erreurs
├── docs/                    # captures d'écran
├── requirements.txt
└── README.md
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