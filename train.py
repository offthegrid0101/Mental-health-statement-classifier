from src.preprocess import preprocess
from src.model import CosineGroupClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, f1_score)
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
import pandas as pd
import matplotlib.pyplot as plt
import os
import joblib
import matplotlib
matplotlib.use("Agg")


# 1. Load and clean
df = pd.read_csv("data/Combined_Data.csv")[["statement", "status"]]
print("Raw rows:", len(df))
df = df.dropna().drop_duplicates(subset="statement")
print("After removing missing and duplicate rows:", len(df))
df["clean"] = df["statement"].map(preprocess)
df = df[df["clean"] != ""].drop_duplicates(subset="clean")
print("After preprocessing:", len(df))
print(df["status"].value_counts(), "\n")

# 2. Split BEFORE building the vocabulary (avoids data leakage)
X_train, X_test, y_train, y_test = train_test_split(
    df["clean"], df["status"], test_size=0.2, stratify=df["status"], random_state=42)

# 3. Top 1,000 words by frequency
vec = CountVectorizer(max_features=1000)
A, B = vec.fit_transform(X_train), vec.transform(X_test)

# 4. Main model
model = CosineGroupClassifier().fit(A, y_train)
pred = model.predict(B)
report = classification_report(y_test, pred, digits=3)
print(report)


def score(name, p):
    return {"model": name,
            "accuracy": round(accuracy_score(y_test, p), 3),
            "macro_f1": round(f1_score(y_test, p, average="macro"), 3)}


# 5. Comparisons on the same split
tfidf = TfidfTransformer()
At, Bt = tfidf.fit_transform(A), tfidf.transform(B)
majority = [y_train.mode()[0]] * len(y_test)
results = pd.DataFrame([
    score("Majority class baseline", majority),
    score("Cosine similarity (counts)", pred),
    score("Cosine similarity (TF-IDF)",
          CosineGroupClassifier().fit(At, y_train).predict(Bt)),
    score("Multinomial Naive Bayes", MultinomialNB().fit(A, y_train).predict(B)),
    score("Logistic Regression (TF-IDF)",
          LogisticRegression(max_iter=2000).fit(At, y_train).predict(Bt)),
])
print(results.to_string(index=False))

os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

# 6. Save
results.to_csv("reports/model_comparison.csv", index=False)
open("reports/classification_report.txt", "w").write(report)
ConfusionMatrixDisplay.from_predictions(
    y_test, pred, normalize="true", values_format=".2f",
    xticks_rotation=45, cmap="Blues")
plt.tight_layout()
plt.savefig("reports/confusion_matrix.png", dpi=150)
joblib.dump({"vectorizer": vec, "model": model}, "models/model.joblib")
