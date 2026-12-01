# Third-Party Disclosures (SNH'26 Compliance)

In accordance with SNH'26 hackathon rules, this file discloses all third-party libraries, APIs, models, and datasets referenced or used by **MemoryMesh**.

## 1. Python Libraries & Frameworks
- **Pydantic & pydantic-settings** (MIT License) — Data schema validation and `.env` configuration.
- **python-dotenv** (BSD-3-Clause) — Environment variable loading.
- **Requests** (Apache-2.0) — Lightweight HTTP client for optional LLM REST APIs.
- **SQLite (`sqlite3`)** (Public Domain, Python stdlib) — Persistent relational storage for nodes, edges, and audit logs.
- **FastAPI & Uvicorn** (MIT / BSD-3-Clause) — REST API and web UI server.
- **NetworkX** (BSD-3-Clause) — Graph representation and dependency traversal utilities.
- **Pytest** (MIT License) — Automated unit and benchmark testing.

## 2. Optional External AI APIs & Models
- **Google Gemini API** (optional, enabled via `GEMINI_API_KEY` in `.env`) — Used only when configured for natural-language claim extraction and response synthesis. The system runs fully locally without any external API key.
- **OpenAI API** (optional secondary fallback, enabled via `OPENAI_API_KEY` in `.env`).

## 3. Research & Industry Citations (for Problem Statement & Evaluation Design)
- **Paligo Enterprise AI Survey (Oct 2026)** — Industry statistics on enterprise AI answer errors and verification overhead.
- **STALE Benchmark (2026, arXiv)** — Inspiration for conflict-aware evaluation categories.
- **Memora Benchmark (2026, ACL Anthology)** — Evidence on long-term memory staleness.
- **APQC Knowledge Management Research & IBM Cost of a Data Breach Report (2025)** — Operational and access-control context.
- **All synthetic evaluation scenarios in MemoryMesh** are newly authored for this project and all reported benchmark metrics are computed dynamically by running our evaluation suite.
