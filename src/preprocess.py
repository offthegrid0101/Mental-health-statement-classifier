import re
import string

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

nltk.download("stopwords", quiet=True)

# Keep negations: "not happy" must not turn into "happy"
STOPWORDS = set(stopwords.words("english")) - {"no", "not", "nor"}
STEMMER = PorterStemmer()
PUNCT = str.maketrans(string.punctuation, " " * len(string.punctuation))
CACHE = {}


def stem(word):
    if word not in CACHE:
        CACHE[word] = STEMMER.stem(word)
    return CACHE[word]


def preprocess(text):
    """Lowercase, remove URLs/punctuation/stopwords, then stem."""
    text = re.sub(r"http\S+|www\.\S+", " ", str(text).lower())
    text = text.replace("\u2019", "").replace("'", "")
    words = text.translate(PUNCT).split()
    return " ".join(stem(w) for w in words if w not in STOPWORDS)
