"""Independent baseline implementations for fair MemoryMesh evaluation."""

from benchmarks.naive_rag import (
    SURFACE_SUPPORT,
    BaselineRetrievalResult,
    ChunkRecord,
    MetadataRBACNaiveRAG,
    NaiveRAGBaseline,
    RetrievedChunk,
)

__all__ = [
    "SURFACE_SUPPORT",
    "BaselineRetrievalResult",
    "ChunkRecord",
    "MetadataRBACNaiveRAG",
    "NaiveRAGBaseline",
    "RetrievedChunk",
]
