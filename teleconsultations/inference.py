"""Utilitários de decisão por threshold com fallback 'Sem sugestão'."""

from __future__ import annotations

from typing import Sequence

import numpy as np


def suggest_labels_with_threshold(
    probs: Sequence[float],
    labels: Sequence[str],
    *,
    threshold: float = 0.35,
    low_confidence_threshold: float | None = None,
    fallback_label: str = "Sem sugestão",
    top_k: int | None = None,
) -> list[str]:
    """
    Seleciona rótulos com probabilidade >= `threshold`.

    Regras:
    - Se `low_confidence_threshold` for definido e max(prob) < esse valor,
      retorna apenas fallback.
    - Se nenhum rótulo passar no threshold, retorna fallback.
    - `top_k` opcional limita o número de rótulos selecionados.
    """
    arr = np.asarray(probs, dtype=float)
    if arr.ndim != 1:
        raise ValueError("`probs` deve ser um vetor 1D.")
    if len(arr) != len(labels):
        raise ValueError("`probs` e `labels` devem ter o mesmo comprimento.")

    if arr.size == 0:
        return [fallback_label]

    if low_confidence_threshold is not None and float(arr.max()) < low_confidence_threshold:
        return [fallback_label]

    idx = np.where(arr >= threshold)[0].tolist()
    if not idx:
        return [fallback_label]

    # Ordena por confiança decrescente
    idx.sort(key=lambda i: float(arr[i]), reverse=True)
    if top_k is not None and top_k > 0:
        idx = idx[:top_k]
    return [labels[i] for i in idx]

