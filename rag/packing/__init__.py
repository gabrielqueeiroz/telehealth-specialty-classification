"""Evidence packing: retrieval chunks stay chunk_v1; packing may split text."""

from rag.packing.pack import pack_acquired
from rag.packing.schema import load_packing_config

__all__ = ["load_packing_config", "pack_acquired"]
