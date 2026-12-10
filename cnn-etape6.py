import re
from collections import Counter
import numpy as np
import torch
import torch.nn as nn
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

# --- Données (même découpage qu'avant) ---
ds = load_dataset("tblard/allocine", split="validation")
textes, labels = list(ds["review"]), list(ds["label"])
tr_t, te_t, tr_y, te_y = train_test_split(
    textes, labels, test_size=0.2, random_state=42, stratify=labels
)

# --- Rechargement du modèle sauvegardé ---
sauve = torch.load("modele_cnn.pt")
vocab = sauve["vocab"]

def tokeniser(texte):
    return re.findall(r"\w+|[!?]", texte.lower())

MAX_LEN = 120
def encoder(textes):
    X = np.zeros((len(textes), MAX_LEN), dtype=np.int64)
    for i, t in enumerate(textes):
        ids = [vocab.get(m, 1) for m in tokeniser(t)][:MAX_LEN]
        X[i, :len(ids)] = ids
    return torch.tensor(X)

EMB_DIM, N_FILTRES, TAILLES = 100, 64, (2, 3, 4)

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

modele = TextCNN(len(vocab))
modele.load_state_dict(sauve["etat"])
modele.eval()

def proba_positif(liste_textes):
    with torch.no_grad():
        scores = modele(encoder(liste_textes))
    return torch.softmax(scores, dim=1)[:, 1].numpy()

# --- 1. Évaluation du TextCNN sur les 4000 critiques de test ---
p_cnn = np.concatenate([proba_positif(te_t[i:i + 500]) for i in range(0, len(te_t), 500)])
pred_cnn = (p_cnn >= 0.5).astype(int)

print("=== TextCNN ===")
print(classification_report(te_y, pred_cnn, target_names=["negatif", "positif"], digits=3))
print("Matrice de confusion (lignes = réel, colonnes = prédit) :")
print(confusion_matrix(te_y, pred_cnn))

# --- 2. TF-IDF + régression logistique, même découpage ---
tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True)
Xtr_tfidf = tfidf.fit_transform(tr_t)
reg = LogisticRegression(max_iter=1000).fit(Xtr_tfidf, tr_y)
pred_tfidf = reg.predict(tfidf.transform(te_t))

print("\n=== TF-IDF + régression logistique ===")
print(classification_report(te_y, pred_tfidf, target_names=["negatif", "positif"], digits=3))
print("Matrice de confusion :")
print(confusion_matrix(te_y, pred_tfidf))

print("\n=== Comparaison ===")
print(f"TextCNN : accuracy {accuracy_score(te_y, pred_cnn):.3f}")
print(f"TF-IDF  : accuracy {accuracy_score(te_y, pred_tfidf):.3f}")

# --- 3. Phrases pièges ---
phrases = [
    "Quel film génial, je recommande !",
    "Ce film n'est pas bon.",
    "Ce n'est pas mal du tout.",
    "Super, encore deux heures de perdues.",
    "La musique est magnifique.",
    "Les acteurs sont mauvais.",
    "J'ai perdu 1h40 de ma vie.",
]
p_c = proba_positif(phrases)
p_t = reg.predict_proba(tfidf.transform(phrases))[:, 1]

print("\n=== Phrases pièges (probabilité d'être positif) ===")
print(f"{'phrase':45} {'CNN':>6} {'TF-IDF':>7}")
for ph, a, b in zip(phrases, p_c, p_t):
    print(f"{ph:45} {a:6.2f} {b:7.2f}")