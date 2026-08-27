"""
Pipeline de teleconsultas: carregamento do export interno, featurização
(texto + códigos CIAP-2 / CID-10 a partir de texto) e rótulo de especialidade.
"""

from .dataset import (
    build_classification_table,
    default_text_columns,
    load_internal,
)
from .inference import suggest_labels_with_threshold

__all__ = [
    "build_classification_table",
    "default_text_columns",
    "load_internal",
    "suggest_labels_with_threshold",
]
