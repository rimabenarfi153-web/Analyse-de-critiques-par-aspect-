import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import precision_score, recall_score, f1_score

ASPECTS = ["scenario", "acteurs", "realisation", "musique", "duree"]
df = pd.read_excel("annotation.xlsx")
textes = df["critique"].astype(str)

lignes = []
for asp in ASPECTS:
    y = (df[asp].fillna("").astype(str).str.strip() != "").astype(int)
    if y.nunique() < 2:
        print(asp, ": une seule classe (50/50 mentionné), non entraînable")
        continue
    k = min(5, int(y.sum()), int((1 - y).sum()))
    modele = make_pipeline(
        TfidfVectorizer(),
        LogisticRegression(class_weight="balanced", max_iter=1000),
    )
    cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)
    pred = cross_val_predict(modele, textes, y, cv=cv)
    lignes.append({
        "aspect": asp,
        "precision": precision_score(y, pred, zero_division=0),
        "rappel": recall_score(y, pred, zero_division=0),
        "F1": f1_score(y, pred, zero_division=0),
    })

res = pd.DataFrame(lignes).round(2)
res.to_csv("resultats_entrainement.csv", index=False)
print(res.to_string(index=False))