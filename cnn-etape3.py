import re
from collections import Counter
from datasets import load_dataset
from sklearn.model_selection import train_test_split
import numpy as np

# --- Données (étape 2) ---
ds = load_dataset("tblard/allocine", split="validation")
textes, labels = list(ds["review"]), list(ds["label"])
tr_t, te_t, tr_y, te_y = train_test_split(
    textes, labels, test_size=0.2, random_state=42, stratify=labels
)

# --- 1. Découper en mots ---
# On garde « pas », « ne » et la ponctuation : on ne supprime pas les stop words
def tokeniser(texte):
    return re.findall(r"\w+|[!?]", texte.lower())

print(tokeniser("Ce film n'est pas bon !"))

# --- 2. Construire le vocabulaire (sur l'ENTRAÎNEMENT seulement) ---
compte = Counter(m for t in tr_t for m in tokeniser(t))
vocab = {"<pad>": 0, "<unk>": 1}      # 0 = remplissage, 1 = mot inconnu
for mot, n in compte.items():
    if n >= 3:                          # on garde les mots vus au moins 3 fois
        vocab[mot] = len(vocab)
print("Taille du vocabulaire :", len(vocab))
print("Numéro de 'film' :", vocab.get("film"))
print("Numéro de 'nul' :", vocab.get("nul"))

# --- 3. Remplacer chaque critique par une liste de numéros ---
MAX_LEN = 120
def encoder(textes):
    X = np.zeros((len(textes), MAX_LEN), dtype=np.int64)
    for i, t in enumerate(textes):
        ids = [vocab.get(m, 1) for m in tokeniser(t)][:MAX_LEN]
        X[i, :len(ids)] = ids
    return X

Xtr, Xte = encoder(tr_t), encoder(te_t)
print("Forme Xtr :", Xtr.shape)
print("Forme Xte :", Xte.shape)

# --- Vérification sur un exemple ---
print("\nTexte :", tr_t[0][:100])
print("Mots :", tokeniser(tr_t[0])[:10])
print("Numéros :", Xtr[0][:10])

# --- Les critiques sont-elles plus longues que MAX_LEN ? ---
longueurs = [len(tokeniser(t)) for t in tr_t]
print("\nLongueur moyenne :", round(np.mean(longueurs)), "mots")
print("Critiques > 120 mots :", round(100 * np.mean(np.array(longueurs) > MAX_LEN)), "%")