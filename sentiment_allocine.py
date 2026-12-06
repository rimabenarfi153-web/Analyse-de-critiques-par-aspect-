import joblib
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

ds = load_dataset(
    "tblard/allocine",
    data_files={"validation": "allocine/validation-00000-of-00001.parquet"},
    split="validation",
)
df = ds.to_pandas()
print("Taille:", len(df), df["label"].value_counts().to_dict())

X_tr, X_te, y_tr, y_te = train_test_split(
    df["review"], df["label"],
    test_size=0.2, random_state=42, stratify=df["label"],
)
print("Entraînement:", len(X_tr), "| Test:", len(X_te))

modele = make_pipeline(
    TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True),
    LogisticRegression(max_iter=1000),
)
modele.fit(X_tr, y_tr)

pred = modele.predict(X_te)
print("Accuracy:", round(accuracy_score(y_te, pred), 3))
print(classification_report(y_te, pred, target_names=["negatif", "positif"]))

joblib.dump(modele, "modele_sentiment.joblib")
print("Modèle sauvegardé: modele_sentiment.joblib")