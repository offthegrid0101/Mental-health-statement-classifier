import joblib

from src.preprocess import preprocess

bundle = joblib.load("models/model.joblib")
vec, model = bundle["vectorizer"], bundle["model"]


def predict(text):
    """Return (label or None, {label: similarity})."""
    X = vec.transform([preprocess(text)])
    scores = dict(zip(model.classes_, model.similarity(X)[0]))
    if X.nnz == 0:  # no known words, so do not guess
        return None, scores
    return max(scores, key=scores.get), scores


if __name__ == "__main__":
    while True:
        text = input("\nEnter a statement (blank to quit): ").strip()
        if not text:
            break
        label, scores = predict(text)
        print("Prediction:", label or "not enough known words")
        for name, s in sorted(scores.items(), key=lambda kv: -kv[1]):
            print(f"  {name:22s}{s:.3f}")
