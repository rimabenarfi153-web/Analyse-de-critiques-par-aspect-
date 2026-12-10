"""
Mots-clés + sentiment appris : TF-IDF (modele_sentiment.joblib) contre TextCNN (modele_cnn.pt).
Même détection (mots-clés de mots-cles.py), mêmes phrases, mêmes cas, mêmes seuils :
seul le jugement de sentiment change. Sortie : resultats_sentiment_cnn.csv
"""
import os
import re

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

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


# --- Modèle 1 : TF-IDF + régression logistique (classes : 0 = negatif, 1 = positif) ---
tfidf = joblib.load("modele_sentiment.joblib")

# --- Modèle 2 : TextCNN (étape 5) ---
sauve = torch.load("modele_cnn.pt")
vocab = sauve["vocab"]
MAX_LEN, EMB_DIM, N_FILTRES, TAILLES = 120, 100, 64, (2, 3, 4)


class TextCNN(nn.Module):
    def __init__(self, taille_vocab):
        super().__init__()
        self.emb = nn.Embedding(taille_vocab, EMB_DIM, padding_idx=0)
        self.convs = nn.ModuleList([nn.Conv1d(EMB_DIM, N_FILTRES, k) for k in TAILLES])
        self.drop = nn.Dropout(0.5)
        self.fc = nn.Linear(N_FILTRES * len(TAILLES), 2)

    def forward(self, x):
        e = self.emb(x).transpose(1, 2)
        pools = [torch.relu(c(e)).max(dim=2).values for c in self.convs]
        return self.fc(self.drop(torch.cat(pools, dim=1)))


cnn = TextCNN(len(vocab))
cnn.load_state_dict(sauve["etat"])
cnn.eval()


def tokeniser(texte):
    return re.findall(r"\w+|[!?]", texte.lower())


def proba_cnn(phrases):
    X = np.zeros((len(phrases), MAX_LEN), dtype=np.int64)
    for i, t in enumerate(phrases):
        ids = [vocab.get(m, 1) for m in tokeniser(t)][:MAX_LEN]
        X[i, : len(ids)] = ids
    with torch.no_grad():
        return torch.softmax(cnn(torch.tensor(X)), dim=1)[:, 1].numpy()


df = pd.read_excel("annotation.xlsx")


def proba_aspects(critique):
    """Pour chaque aspect trouvé par les mots-clés : proba moyenne « positif » des phrases retenues."""
    texte = str(critique).lower()
    phrases = [p for p in re.split(r"[.!?;\n]", texte) if p.strip()]
    r_tfidf, r_cnn = {}, {}
    for asp in ASPECTS:
        sel = [p for p in phrases if contient(p, MOTS[asp])]
        if sel:
            r_tfidf[asp] = float(tfidf.predict_proba(sel)[:, 1].mean())
            r_cnn[asp] = float(proba_cnn(sel).mean())
    return r_tfidf, r_cnn


def etiquette(p, bas, haut):
    if p >= haut:
        return "positif"
    if p <= bas:
        return "negatif"
    return "neutre"


paires = [proba_aspects(c) for c in df["critique"]]
probs_tfidf = [p[0] for p in paires]
probs_cnn = [p[1] for p in paires]

CONFIGS = [(0.5, 0.5), (0.4, 0.6), (0.3, 0.7)]  # entre les deux seuils = neutre
MODELES = {"TF-IDF": probs_tfidf, "TextCNN": probs_cnn}


def evaluer(probs, asp, bas, haut):
    bons = commun = 0
    for (_, row), pr in zip(df.iterrows(), probs):
        g = row[asp]
        if isinstance(g, str) and g.strip() and asp in pr:
            commun += 1
            if g.strip() == etiquette(pr[asp], bas, haut):
                bons += 1
    return bons, commun


lignes = []
totaux = {(nom, c): [0, 0] for nom in MODELES for c in CONFIGS}
for asp in ASPECTS:
    ligne = {"aspect": asp}
    for nom, probs in MODELES.items():
        for bas, haut in CONFIGS:
            b, n = evaluer(probs, asp, bas, haut)
            ligne[f"{nom} {bas}/{haut}"] = f"{b}/{n}"
            totaux[(nom, (bas, haut))][0] += b
            totaux[(nom, (bas, haut))][1] += n
    lignes.append(ligne)

res = pd.DataFrame(lignes)
if os.path.exists("resultats_mots_cles.csv"):
    mc = pd.read_csv("resultats_mots_cles.csv")[["aspect", "sentiment correct"]]
    mc = mc.rename(columns={"sentiment correct": "mots-cles (comptage)"})
    res = res.merge(mc, on="aspect", how="left")

total = {"aspect": "TOTAL"}
for (nom, (bas, haut)), (b, n) in totaux.items():
    pct = f" ({100 * b / max(n, 1):.0f} %)"
    total[f"{nom} {bas}/{haut}"] = f"{b}/{n}{pct}"
res = pd.concat([res, pd.DataFrame([total])], ignore_index=True)

print("=== TF-IDF (doit redonner votre tableau du README) ===")
print(res[["aspect"] + [c for c in res.columns if c.startswith("TF-IDF")]].to_string(index=False))
print("\n=== TextCNN ===")
print(res[["aspect"] + [c for c in res.columns if c.startswith("TextCNN")]].to_string(index=False))
if "mots-cles (comptage)" in res.columns:
    print("\n=== Mots-clés (comptage de mots) ===")
    print(res[["aspect", "mots-cles (comptage)"]].to_string(index=False))

# La zone « neutre » est-elle utilisée ? (sur les moyennes par aspect trouvé)
for nom, probs in MODELES.items():
    valeurs = np.array([v for pr in probs for v in pr.values()])
    part = 100 * np.mean((valeurs > 0.4) & (valeurs < 0.6))
    print(f"\n{nom} : {part:.0f} % des moyennes sont entre 0.4 et 0.6 (zone neutre) sur {len(valeurs)} aspects trouvés")

res.to_csv("resultats_sentiment_cnn.csv", index=False, encoding="utf-8-sig")
print("\nSauvegardé : resultats_sentiment_cnn.csv")