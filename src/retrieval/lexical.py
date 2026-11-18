"""Okapi BM25 over passages, standard library only."""
from collections import Counter, defaultdict
import math
import re

STOPWORDS = frozenset('''a an and are as at be by for from has have in into is it its of on or
that the their this to was were will with which what when where who after before than then'''.split())
TOKEN = re.compile(r'[a-z0-9]+')


def tokenize(text):
    return [t for t in TOKEN.findall(text.lower()) if t not in STOPWORDS]


class BM25:
    def __init__(self, texts, k1=1.2, b=0.75):
        self.k1, self.b = k1, b
        self.lengths = []
        self.postings = defaultdict(list)
        for index, text in enumerate(texts):
            counts = Counter(tokenize(text))
            self.lengths.append(sum(counts.values()))
            for term, count in counts.items():
                self.postings[term].append((index, count))
        self.size = len(self.lengths)
        self.average = sum(self.lengths) / self.size if self.size else 0.0
        self.idf = {term: math.log(1 + (self.size - len(p) + 0.5) / (len(p) + 0.5))
                    for term, p in self.postings.items()}

    def scores(self, query):
        result = defaultdict(float)
        for term in set(tokenize(query)):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for index, count in self.postings[term]:
                norm = 1 - self.b + self.b * self.lengths[index] / (self.average or 1)
                result[index] += idf * count * (self.k1 + 1) / (count + self.k1 * norm)
        return result

    def top(self, query, k):
        """Indices of the k best passages, ties broken by index for determinism."""
        scored = self.scores(query)
        return [i for i, _ in sorted(scored.items(), key=lambda x: (-x[1], x[0]))[:k]]
