from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
from typing import Any

# Standard English stop words
STOP_WORDS = frozenset({
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "aren't", "as", "at", "be", "because", "been", "before", "being",
    "below", "between", "both", "but", "by", "can't", "cannot", "could", "couldn't",
    "did", "didn't", "do", "does", "doesn't", "doing", "don't", "down", "during",
    "each", "few", "for", "from", "further", "had", "hadn't", "has", "hasn't",
    "have", "haven't", "having", "he", "he'd", "he'll", "he's", "her", "here",
    "here's", "hers", "herself", "him", "himself", "his", "how", "how's", "i",
    "i'd", "i'll", "i'm", "i've", "if", "in", "into", "is", "isn't", "it", "it's",
    "its", "itself", "let's", "me", "more", "most", "mustn't", "my", "myself",
    "no", "nor", "not", "of", "off", "on", "once", "only", "or", "other", "ought",
    "our", "ours", "ourselves", "out", "over", "own", "same", "shan't", "she",
    "she'd", "she'll", "she's", "should", "shouldn't", "so", "some", "such",
    "than", "that", "that's", "the", "their", "theirs", "them", "themselves",
    "then", "there", "there's", "these", "they", "they'd", "they'll", "they're",
    "they've", "this", "those", "through", "to", "too", "under", "until", "up",
    "very", "was", "wasn't", "we", "we'd", "we'll", "we're", "we've", "were",
    "weren't", "what", "what's", "when", "when's", "where", "where's", "which",
    "while", "who", "who's", "whom", "why", "why's", "with", "won't", "would",
    "wouldn't", "you", "you'd", "you'll", "you're", "you've", "your", "yours",
    "yourself", "yourselves"
})

TOKEN_PATTERN = re.compile(r"\b[a-zA-Z0-9_-]+\b")


def tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    """Tokenize input text into lowercase alphanumeric terms, optionally removing stopwords."""
    if not text:
        return []
    tokens = [token.lower() for token in TOKEN_PATTERN.findall(text)]
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOP_WORDS and len(t) > 1]
    return tokens


@dataclass
class SparseVectorRecord:
    indices: list[int]
    values: list[float]

    def to_dict(self) -> dict[str, list]:
        return {"indices": self.indices, "values": self.values}


@dataclass
class BM25Model:
    """Okapi BM25 implementation with offline vocabulary/statistics persistence.
    
    Formulation:
      IDF(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5)) (Lucene / Robertson standard)
      Doc Weight(t, d) = IDF(t) * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * (dl / avgdl)))
      Query Weight(t, q) = 1.0 (or query tf)
      
      When matched via dot product in Qdrant SparseVector,
      dot_product(query_sparse, doc_sparse) = sum_{t in Q intersect D} Query Weight(t) * Doc Weight(t)
      which exactly computes BM25 relevance score.
    """
    k1: float = 1.5
    b: float = 0.75
    vocab: dict[str, int] = field(default_factory=dict)
    inv_vocab: dict[int, str] = field(default_factory=dict)
    doc_freqs: dict[str, int] = field(default_factory=dict)
    idf: dict[str, float] = field(default_factory=dict)
    doc_count: int = 0
    avg_doc_len: float = 0.0

    def fit(self, corpus_texts: list[str]) -> BM25Model:
        """Fit BM25 statistics from a list of document strings."""
        self.doc_count = len(corpus_texts)
        if self.doc_count == 0:
            self.avg_doc_len = 0.0
            self.vocab = {}
            self.inv_vocab = {}
            self.doc_freqs = {}
            self.idf = {}
            return self

        total_tokens = 0
        df_counter: Counter[str] = Counter()

        tokenized_corpus = []
        for text in corpus_texts:
            tokens = tokenize(text)
            total_tokens += len(tokens)
            tokenized_corpus.append(tokens)
            unique_terms = set(tokens)
            df_counter.update(unique_terms)

        self.avg_doc_len = float(total_tokens) / float(self.doc_count) if self.doc_count > 0 else 0.0

        # Build vocabulary sorted alphabetically for determinism
        sorted_terms = sorted(df_counter.keys())
        self.vocab = {term: idx for idx, term in enumerate(sorted_terms)}
        self.inv_vocab = {idx: term for term, idx in self.vocab.items()}
        self.doc_freqs = dict(df_counter)

        # Calculate Lucene / Robertson standard IDF: ln(1 + (N - df + 0.5) / (df + 0.5))
        self.idf = {}
        for term, df in df_counter.items():
            idf_val = math.log(1.0 + (float(self.doc_count) - float(df) + 0.5) / (float(df) + 0.5))
            self.idf[term] = max(0.0, float(idf_val))

        return self

    def transform_document(self, text: str) -> SparseVectorRecord:
        """Generate sparse vector for a document chunk using BM25 term weighting."""
        tokens = tokenize(text)
        dl = len(tokens)
        if dl == 0 or self.doc_count == 0 or self.avg_doc_len == 0:
            return SparseVectorRecord(indices=[], values=[])

        tf_counter = Counter(tokens)
        indices: list[int] = []
        values: list[float] = []

        for term, tf in tf_counter.items():
            if term in self.vocab:
                term_idx = self.vocab[term]
                term_idf = self.idf.get(term, 0.0)
                denom = tf + self.k1 * (1.0 - self.b + self.b * (float(dl) / self.avg_doc_len))
                term_weight = term_idf * (float(tf) * (self.k1 + 1.0)) / denom if denom > 0 else 0.0
                if term_weight > 0.0:
                    indices.append(term_idx)
                    values.append(round(float(term_weight), 6))

        # Sort indices for Qdrant sparse vector format
        sorted_pairs = sorted(zip(indices, values), key=lambda x: x[0])
        return SparseVectorRecord(
            indices=[p[0] for p in sorted_pairs],
            values=[p[1] for p in sorted_pairs],
        )

    def transform_query(self, query: str) -> SparseVectorRecord:
        """Generate sparse vector for a query.
        
        Using query term frequency as query weight. For standard unique-word queries, weight is 1.0.
        Dot product with document sparse vector yields standard BM25 score.
        """
        tokens = tokenize(query)
        if not tokens or self.doc_count == 0:
            return SparseVectorRecord(indices=[], values=[])

        tf_counter = Counter(tokens)
        indices: list[int] = []
        values: list[float] = []

        for term, qtf in tf_counter.items():
            if term in self.vocab:
                term_idx = self.vocab[term]
                # Query term weight: qtf (typically 1.0)
                indices.append(term_idx)
                values.append(float(qtf))

        sorted_pairs = sorted(zip(indices, values), key=lambda x: x[0])
        return SparseVectorRecord(
            indices=[p[0] for p in sorted_pairs],
            values=[p[1] for p in sorted_pairs],
        )

    def encode_query(self, query: str) -> dict[int, float]:
        rec = self.transform_query(query)
        return dict(zip(rec.indices, rec.values))

    def encode_document(self, text: str) -> dict[int, float]:
        rec = self.transform_document(text)
        return dict(zip(rec.indices, rec.values))

    def to_dict(self) -> dict[str, Any]:
        return {
            "k1": self.k1,
            "b": self.b,
            "doc_count": self.doc_count,
            "avg_doc_len": self.avg_doc_len,
            "vocab": self.vocab,
            "doc_freqs": self.doc_freqs,
            "idf": self.idf,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BM25Model:
        model = cls(
            k1=float(data.get("k1", 1.5)),
            b=float(data.get("b", 0.75)),
            vocab=data.get("vocab", {}),
            doc_freqs=data.get("doc_freqs", {}),
            idf=data.get("idf", {}),
            doc_count=int(data.get("doc_count", 0)),
            avg_doc_len=float(data.get("avg_doc_len", 0.0)),
        )
        model.inv_vocab = {idx: term for term, idx in model.vocab.items()}
        return model

    def save(self, file_path: Path | str) -> None:
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, file_path: Path | str) -> BM25Model:
        path = Path(file_path)
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)
