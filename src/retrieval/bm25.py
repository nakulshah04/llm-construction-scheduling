"""Pure-python BM25 (no model download; runs offline in tests and on PACE)."""
import math
import re
from collections import Counter

STOPWORDS = frozenset("a an and are as at be by for from in is it of on or that the to with this these those".split())


def tokenize(text):
    tokens = []
    for token in re.findall(r"[a-z0-9]+", text.lower()):
        if token in STOPWORDS or len(token) < 2 and not token.isdigit():
            continue
        if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
            token = token[:-1]
        tokens.append(token)
    return tokens


class BM25Index:
    def __init__(self, passages, k1=1.5, b=0.75):
        self.passages = list(passages)
        self.k1, self.b = k1, b
        self.tf = [Counter(tokenize(p.text + " " + (p.section or ""))) for p in self.passages]
        self.lengths = [sum(c.values()) for c in self.tf]
        self.avg = sum(self.lengths) / len(self.lengths) if self.lengths else 0.0
        df = Counter(t for c in self.tf for t in c)
        n = len(self.passages)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def score_all(self, query):
        terms = Counter(tokenize(query))
        scores = [0.0] * len(self.passages)
        for term in terms:
            idf = self.idf.get(term)
            if idf is None:
                continue
            for i, counts in enumerate(self.tf):
                f = counts.get(term)
                if f:
                    norm = 1 - self.b + self.b * self.lengths[i] / self.avg if self.avg else 1
                    scores[i] += idf * f * (self.k1 + 1) / (f + self.k1 * norm)
        return scores

    def search(self, query, k=5, keep=None):
        """Top-k (passage, score) with score>0. `keep(passage)->bool` filters candidates."""
        scores = self.score_all(query)
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], self.passages[i].chunk_id))
        out = []
        for i in order:
            if scores[i] <= 0:
                break
            if keep is None or keep(self.passages[i]):
                out.append((self.passages[i], scores[i]))
                if len(out) == k:
                    break
        return out
