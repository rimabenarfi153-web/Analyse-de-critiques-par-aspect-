import re
import time
from collections import Counter
import numpy as np
import torch
import torch.nn as nn
from datasets import load_dataset
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

torch.manual_seed(42)
np.random.seed(42)

# --- Données et vocabulaire ---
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

Xtr, Xte = encoder(tr_t), encoder(te_t)
ytr = torch.tensor(tr_y)

# --- Modèle ---
EMB_DIM = 100
N_FILTRES = 64
TAILLES = (2, 3, 4)

class TextCNN(nn.Module):
    def __init__(self, taille_vocab):
        super().__init__()
        self.emb = nn.Embedding(taille_vocab, EMB_DIM, padding_idx=0)
        self.convs = nn.ModuleList(
            [nn.Conv1d(EMB_DIM, N_FILTRES, k) for k in TAILLES]
        )
        self.drop = nn.Dropout(0.5)
        self.fc = nn.Linear(N_FILTRES * len(TAILLES), 2)

    def forward(self, x):
        e = self.emb(x).transpose(1, 2)
        pools = [torch.relu(c(e)).max(dim=2).values for c in self.convs]
        return self.fc(self.drop(torch.cat(pools, dim=1)))

def predire(modele, X):
    modele.eval()
    sorties = []
    with torch.no_grad():
        for i in range(0, len(X), 256):
            sorties.append(modele(X[i:i + 256]))
    return torch.cat(sorties)

# --- Entraînement ---
EPOCHS = 6
BATCH = 64

modele = TextCNN(len(vocab))
optimiseur = torch.optim.Adam(modele.parameters(), lr=1e-3)
perte_fn = nn.CrossEntropyLoss()

print("Début de l'entraînement\n")
for epoch in range(1, EPOCHS + 1):
    debut = time.time()
    modele.train()
    ordre = torch.randperm(len(Xtr))
    perte_totale = 0.0

    for i in range(0, len(Xtr), BATCH):
        idx = ordre[i:i + BATCH]
        optimiseur.zero_grad()
        perte = perte_fn(modele(Xtr[idx]), ytr[idx])
        perte.backward()
        optimiseur.step()
        perte_totale += perte.item() * len(idx)

    acc_train = accuracy_score(tr_y, predire(modele, Xtr).argmax(1).numpy())
    acc_test = accuracy_score(te_y, predire(modele, Xte).argmax(1).numpy())
    print(f"Époque {epoch}/{EPOCHS} | perte {perte_totale / len(Xtr):.4f} | "
          f"accuracy train {acc_train:.3f} | accuracy test {acc_test:.3f} | "
          f"{time.time() - debut:.0f} s")

torch.save({"etat": modele.state_dict(), "vocab": vocab}, "modele_cnn.pt")
print("\nModèle sauvegardé : modele_cnn.pt")
print("Référence TF-IDF + régression logistique : accuracy 0,922")