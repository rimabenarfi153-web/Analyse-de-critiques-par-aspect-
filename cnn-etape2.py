from datasets import load_dataset
from sklearn.model_selection import train_test_split

# Partition 'validation' d'Allociné : label 0 = négatif, 1 = positif
ds = load_dataset("tblard/allocine", split="validation")
textes = list(ds["review"])
labels = list(ds["label"])
print("Total :", len(textes))

# Même découpage que sentiment_allocine.py (80 % / 20 %, seed 42)
tr_t, te_t, tr_y, te_y = train_test_split(
    textes, labels, test_size=0.2, random_state=42, stratify=labels
)
print("Entraînement :", len(tr_t))
print("Test :", len(te_t))
print("Positifs dans le train :", sum(tr_y))

# Un exemple
print("\nExemple :", tr_t[0][:200])
print("Label :", tr_y[0])