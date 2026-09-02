"""Supported lexical TF-IDF retriever (numpy cosine; no scikit-learn)."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np

from rag.chunk.types import Chunk
from rag.embed.encoder import l2_normalize
from rag.retrieve.search import retrieve_from_vectors
from rag.retrieve.types import RetrieveConfig, RetrievalHit

_TOKEN = re.compile(r"[a-zà-ÿ0-9]+", re.IGNORECASE)


def _doc_text(chunk: Chunk) -> str:
    return f"{chunk.title}\n{chunk.section_path}\n{chunk.text}"


def tokenize(text: str) -> list[str]:
    return [m.group(0).lower() for m in _TOKEN.finditer(text)]


@dataclass
class LexicalIndex:
    vectors: np.ndarray
    chunks: tuple[Chunk, ...]
    vocab: dict[str, int]
    idf: np.ndarray

    def encode_query(self, query: str) -> np.ndarray:
        tokens = tokenize(query)
        raw = np.zeros((1, len(self.vocab)), dtype=np.float32)
        tf: dict[str, int] = {}
        for token in tokens:
            tf[token] = tf.get(token, 0) + 1
        for token, count in tf.items():
            col = self.vocab.get(token)
            if col is None:
                continue
            raw[0, col] = count * self.idf[col]
        return l2_normalize(raw)


def build_lexical_index(chunks: tuple[Chunk, ...]) -> LexicalIndex:
    docs = [tokenize(_doc_text(chunk)) for chunk in chunks]
    df: dict[str, int] = {}
    for tokens in docs:
        for token in set(tokens):
            df[token] = df.get(token, 0) + 1
    vocab = {token: i for i, token in enumerate(sorted(df))}
    n_docs = max(len(docs), 1)
    idf = np.zeros(len(vocab), dtype=np.float32)
    for token, col in vocab.items():
        idf[col] = math.log((1.0 + n_docs) / (1.0 + df[token])) + 1.0
    matrix = np.zeros((len(docs), len(vocab)), dtype=np.float32)
    for row, tokens in enumerate(docs):
        tf: dict[str, int] = {}
        for token in tokens:
            tf[token] = tf.get(token, 0) + 1
        for token, count in tf.items():
            col = vocab[token]
            matrix[row, col] = count * idf[col]
    return LexicalIndex(
        vectors=l2_normalize(matrix),
        chunks=chunks,
        vocab=vocab,
        idf=idf,
    )


def lexical_retrieve(
    query: str,
    index: LexicalIndex,
    *,
    config: RetrieveConfig | None = None,
) -> tuple[RetrievalHit, ...]:
    qvec = index.encode_query(query)
    return retrieve_from_vectors(qvec, index.vectors, index.chunks, config=config)
