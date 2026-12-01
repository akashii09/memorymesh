"""
MemoryMesh: Conflict-Aware Long-Term AI Memory.

Day 1 core package containing:
- config: Environment and LLM provider configuration (.env + local fallback)
- models: Pydantic schemas for MemoryNodes, MemoryEdges, provenance, and permissions
- store: Persistent SQLite + in-memory graph storage with temporal & RBAC queries
- llm_adapter: Hybrid local + Gemini (priority) / OpenAI adapter
"""

from memorymesh.config import Settings, get_settings
from memorymesh.engine import MemoryEngine
from memorymesh.llm_adapter import LLMAdapter
from memorymesh.models import (
    EdgeType,
    IngestionResult,
    MemoryEdge,
    MemoryNode,
    MemoryStatus,
    ResolutionAction,
    SourceAuthority,
    SourceProvenance,
)
from memorymesh.retriever import (
    ExcludedMemory,
    ExclusionReason,
    MemoryRetriever,
    RetrievalResult,
    ScoredMemory,
)
from memorymesh.store import MemoryGraphStore

__all__ = [
    "Settings",
    "get_settings",
    "MemoryEngine",
    "LLMAdapter",
    "EdgeType",
    "IngestionResult",
    "MemoryEdge",
    "MemoryNode",
    "MemoryStatus",
    "ResolutionAction",
    "SourceAuthority",
    "SourceProvenance",
    "ExcludedMemory",
    "ExclusionReason",
    "MemoryRetriever",
    "RetrievalResult",
    "ScoredMemory",
    "MemoryGraphStore",
]
