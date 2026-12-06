import os
import re
import joblib
import pandas as pd

ASPECTS = ["scenario", "acteurs", "realisation", "musique", "duree"]

# mêmes mots-clés que mots-cles.py (comparaison équitable)
MOTS = {
    "scenario": ["scénario", "scenario", "histoire", "intrigue", "dialogue", "récit"],
    "acteurs": ["acteur", "actrice", "jeu", "interprétation", "casting", "comédien"],
    "realisation": ["réalisation", "réalisateur", "mise en scène", "image",
                    "effets spéciaux", "photographie"],
    "musique": ["musique", "bande originale", "bande-son"],
    "duree": ["trop long", "trop court", "durée", "longueur", "longuet", "interminable"],
}


def contient(texte, mots):
    return any(re.search(r"\b" + re.escape(m), texte) for m in mots)


modele = joblib.load("modele_sentiment.joblib")  # classes : 0 = negatif, 1 = positif
df = pd.read_excel("annotation.xlsx")


def proba_aspects(critique):
    texte = str(critique).lower()
    phrases = [p for p in re.split(r"[.!?;\n]", texte) if p.strip()]
    res = {}
    for asp in ASPECTS:
        sel = [p for p in phrases if contient(p, MOTS[asp])]
        if sel:
            res[asp] = float(modele.predict_proba(sel)[:, 1].mean())
    return res


def etiquette(p, bas, haut):
    if p >= haut:
        return "positif"
    if p <= bas:
        return "negatif"
    return "neutre"


probs = [proba_aspects(c) for c in df["critique"]]

# (seuil bas, seuil haut) : entre les deux = neutre
CONFIGS = [(0.5, 0.5), (0.4, 0.6), (0.3, 0.7)]

lignes = []
tot = {c: [0, 0] for c in CONFIGS}
for asp in ASPECTS:
    ligne = {"aspect": asp}
    for bas, haut in CONFIGS:
        bons = commun = 0
        for (_, row), pr in zip(df.iterrows(), probs):
            g = row[asp]
            if isinstance(g, str) and g.strip() and asp in pr:
                commun += 1
                if g.strip() == etiquette(pr[asp], bas, haut):
                    bons += 1
        ligne[f"seuils {bas}/{haut}"] = f"{bons}/{commun}"
        tot[(bas, haut)][0] += bons
        tot[(bas, haut)][1] += commun
    lignes.append(ligne)

res = pd.DataFrame(lignes)
if os.path.exists("resultats_mots_cles.csv"):
    mc = pd.read_csv("resultats_mots_cles.csv")[["aspect", "sentiment correct"]]
    mc = mc.rename(columns={"sentiment correct": "mots-cles (comptage)"})
    res = res.merge(mc, on="aspect", how="left")

total = {"aspect": "TOTAL"}
for (bas, haut), (b, c) in tot.items():
    total[f"seuils {bas}/{haut}"] = f"{b}/{c}"
res = pd.concat([res, pd.DataFrame([total])], ignore_index=True)

print(res.to_string(index=False))
res.to_csv("resultats_sentiment_aspects.csv", index=False, encoding="utf-8-sig")