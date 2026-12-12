"""Text signals from news and GP communications.

Two approaches:

* a dictionary score in the spirit of Loughran & McDonald (2011): finance-
  specific positive and negative words, net tone = (pos - neg) / (pos + neg);
* TF-IDF features for supervised models, which learn which words matter
  from the data instead of relying on a fixed list.

The word lists below are a short illustrative subset written for this
project. For research on real letters, download the full Loughran-McDonald
Master Dictionary from the authors' website and pass it to `lexicon_tone`.
"""

from __future__ import annotations

import re

from sklearn.feature_extraction.text import TfidfVectorizer

POSITIVE = {
    "strong", "growth", "successful", "attractive", "improved", "exceeded", "robust",
    "favorable", "strengthened", "solid", "achieved", "gains", "outperformed", "upside",
}
NEGATIVE = {
    "weak", "pressure", "impairment", "inflation", "delays", "breached", "postponed",
    "challenging", "declined", "uncertain", "losses", "reserves", "default", "downturn",
}

_TOKEN = re.compile(r"[a-z]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def lexicon_tone(text: str, positive: set[str] = POSITIVE,
                 negative: set[str] = NEGATIVE) -> float:
    """Net tone in [-1, 1]; 0 when the text has no tone words."""
    tokens = tokenize(text)
    pos = sum(t in positive for t in tokens)
    neg = sum(t in negative for t in tokens)
    return 0.0 if pos + neg == 0 else (pos - neg) / (pos + neg)


def tfidf_vectorizer(max_features: int = 300) -> TfidfVectorizer:
    """Unigrams and bigrams, English stop words removed."""
    return TfidfVectorizer(ngram_range=(1, 2), stop_words="english", min_df=3,
                           max_features=max_features, sublinear_tf=True)
