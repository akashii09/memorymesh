# MemoryMesh: Conflict-Aware Long-Term AI Memory

**SNH’26 Hackathon Project** — Solving outdated, contradictory, duplicated, context-mixed, unreliable, and permission-unaware AI agent memory.

---

## Why MemoryMesh?
Standard AI memory treats knowledge as flat text chunks (`Store → Retrieve → Generate`). Real-world knowledge evolves over time, conflicts across sources, depends on context (e.g., `staging` vs. `prod`), and requires strict access controls.

MemoryMesh models AI memory as a **Conflict-Aware, Temporal, Permissioned Knowledge Graph**:
- **5-Way Conflict Resolution**: `SUPERSEDE`, `MODIFY`, `COEXIST`, `MERGE`, `CONTEST / REJECT`.
- **Temporal Reasoning**: Full `valid_from → valid_to` history & point-in-time ("time-travel") queries.
- **Provenance & Confidence**: Source authority weighting (`verified_system` > `authenticated_user` > `chat_claim` > `unverified_external`).
- **Dependency-Aware Cascades**: Automatically flags downstream memories when an upstream fact changes.
- **Permission-Aware & Explainable**: Role-based retrieval filtering + human-readable decision traces.

---

## Project Structure (Day 1 Complete)

```text
memorymesh/
├── .env.example              # Copy to .env to optionally enable Gemini/OpenAI API
├── .gitignore                # Keeps secrets and local DB files out of Git
├── README.md                 # Project guide and setup instructions
├── requirements.txt          # Minimal Python dependencies
├── THIRD_PARTY_DISCLOSURES.md# SNH'26 required third-party disclosure
├── memorymesh/
│   ├── __init__.py           # Public package exports
│   ├── config.py             # .env loader (Local default, Gemini priority, OpenAI fallback)
│   ├── models.py             # Pydantic schemas (MemoryNode, MemoryEdge, SourceProvenance)
│   ├── store.py              # SQLite + graph store (CRUD, time-travel, RBAC, BFS cascade)
│   └── llm_adapter.py        # Hybrid Local + Gemini REST + OpenAI REST adapter
└── tests/
    └── test_day1_store.py    # Unit tests for Day 1 core functionality
```

---

## Setup & Running Tests

### 1. Create and activate a virtual environment (recommended)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Optional: Enable Gemini API
MemoryMesh runs **100% locally with zero API keys**. To enable Gemini-powered extraction and chat:
```bash
cp .env.example .env
# Edit .env and paste your GEMINI_API_KEY=...
```

### 3. Run the Day 1 test suite
```bash
pytest -v
```
