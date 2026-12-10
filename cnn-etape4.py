import re
from collections import Counter
import numpy as np
import torch
import torch.nn as nn
from datasets import load_dataset
from sklearn.model_selection import train_test_split

torch.manual_seed(42)

# --- Données et vocabulaire (étapes 2 et 3) ---
ds = load_dataset("tblard/allocine", split="validation")
textes, labels = list(ds["review"]), list(ds["label"])
tr_t, te_t, tr_y, te_y = train_test_split(
    textes, labels, test_size=0.2, random_state=42, stratify=labels
)

def tokeniser(texte):
    return re.findall(r"\w+|[!?]", texte.lower())

compte = Counter(m for t in tr_t for m in tokeniser(t))
vocab = {"<pad>": 0, "<unk>": 1}
for mot, n in compte.items():
    if n >= 3:
        vocab[mot] = len(vocab)

MAX_LEN = 120
def encoder(textes):
    X = np.zeros((len(textes), MAX_LEN), dtype=np.int64)
    for i, t in enumerate(textes):
        ids = [vocab.get(m, 1) for m in tokeniser(t)][:MAX_LEN]
        X[i, :len(ids)] = ids
    return torch.tensor(X)

Xtr = encoder(tr_t)

# --- Le modèle ---
EMB_DIM = 100        # chaque mot devient un vecteur de 100 nombres
N_FILTRES = 64       # nombre de filtres par taille
TAILLES = (2, 3, 4)  # les filtres regardent 2, 3 ou 4 mots d'affilée

class TextCNN(nn.Module):
    def __init__(self, taille_vocab):
        super().__init__()
        self.emb = nn.Embedding(taille_vocab, EMB_DIM, padding_idx=0)
        self.convs = nn.ModuleList(
            [nn.Conv1d(EMB_DIM, N_FILTRES, k) for k in TAILLES]
        )
        self.drop = nn.Dropout(0.5)
        self.fc = nn.Linear(N_FILTRES * len(TAILLES), 2)

    def forward(self, x, afficher=False):
        e = self.emb(x)                  # (batch, 120, 100)
        e = e.transpose(1, 2)            # (batch, 100, 120) : format attendu par Conv1d
        sorties = [torch.relu(c(e)) for c in self.convs]
        pools = [s.max(dim=2).values for s in sorties]   # on garde le max de chaque filtre
        concat = torch.cat(pools, dim=1)                 # (batch, 192)
        resultat = self.fc(self.drop(concat))            # (batch, 2)
        if afficher:
            print("Entrée            :", tuple(x.shape))
            print("Après embedding   :", tuple(self.emb(x).shape))
            for k, s in zip(TAILLES, sorties):
                print(f"Après convolution k={k}:", tuple(s.shape))
            print("Après max-pooling :", tuple(pools[0].shape), "x 3")
            print("Concaténé         :", tuple(concat.shape))
            print("Sortie finale     :", tuple(resultat.shape))
        return resultat

modele = TextCNN(len(vocab))
print(modele)

nb_params = sum(p.numel() for p in modele.parameters())
print("\nNombre de paramètres :", nb_params)

# --- Test sur 4 critiques ---
modele.eval()
with torch.no_grad():
    scores = modele(Xtr[:4], afficher=True)
    probas = torch.softmax(scores, dim=1)

print("\nProbabilités [négatif, positif] (modèle NON entraîné) :")
print(probas.numpy().round(2))