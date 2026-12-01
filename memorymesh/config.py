"""
Configuration loader for MemoryMesh.

Reads settings from environment variables or a local `.env` file.
Priority order in "auto" mode:
1. Gemini API (if GEMINI_API_KEY is configured)
2. OpenAI API (if OPENAI_API_KEY is configured)
3. Local deterministic mode (works 100% offline with zero API keys)
"""

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from `.env` and environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    memorymesh_llm_mode: Literal["auto", "local", "gemini", "openai"] = "auto"

    # Priority 1: Google Gemini API
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"

    # Priority 2: OpenAI API
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"

    # Persistence
    memorymesh_db_path: str = "memorymesh.db"

    def active_provider(self) -> Literal["gemini", "openai", "local"]:
        """Determine which reasoning provider is active right now."""
        mode = self.memorymesh_llm_mode.lower()
        if mode == "local":
            return "local"
        if mode == "gemini" and self.gemini_api_key.strip():
            return "gemini"
        if mode == "openai" and self.openai_api_key.strip():
            return "openai"

        # Auto mode: prioritize Gemini, then OpenAI, otherwise local
        if self.gemini_api_key.strip():
            return "gemini"
        if self.openai_api_key.strip():
            return "openai"
        return "local"


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
