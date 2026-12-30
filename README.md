# Mental Health Statement Classifier

Classifies a text statement into 7 groups using word counts and cosine similarity.
**Educational project only. Not a diagnostic or crisis tool.**

## Data
"Sentiment Analysis for Mental Health" by Suchintika Sarkar (check its licence):
https://www.kaggle.com/datasets/suchintikasarkar/sentiment-analysis-for-mental-health

Download it and save the CSV as `data/Combined_Data.csv`.

## Run
    pip install -r requirements.txt
    python train.py
    python predict.py
    streamlit run app.py

## Method
Clean and deduplicate, preprocess with NLTK (negations kept), 80/20 stratified split,
CountVectorizer (top 1,000 words), one summed vector per label, highest cosine similarity wins.

## Results (10,112 test statements)
| Model | Accuracy | Macro F1 |
|---|---|---|
| Majority class baseline | 0.309 | 0.067 |
| Cosine similarity (counts) | 0.536 | 0.476 |
| Cosine similarity (TF-IDF) | 0.604 | 0.553 |
| Multinomial Naive Bayes | 0.682 | 0.640 |
| Logistic Regression (TF-IDF) | 0.754 | 0.699 |

## Limitations
Labels come from online sources, not clinical diagnosis. Classes are imbalanced,
bag-of-words ignores context, and English only.
