from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(slots=True)
class Settings:
    api_base_url: str
    api_key: str
    openai_api_key: str | None
    openai_base_url: str | None = None
    openai_model: str = "gpt-4o-mini"
    max_rps: float = 3.5
    poll_interval_sec: float = 1.0
    rooms_sync_interval_sec: float = 4.0
    status_sync_interval_sec: float = 6.0
    preassign_lead_minutes: int = 15
    runs_dir: Path = Path("runs")
    control_file: Path = Path("control_commands.jsonl")

    @classmethod
    def from_env(cls, env_file: str | Path | None = None) -> Settings:
        # Allow .env values to override stale/broken shell environment variables
        load_dotenv(dotenv_path=env_file, override=True)

        api_base_url = os.getenv(
            "HOTEL_API_BASE_URL",
            "https://ai-interview.azzurrohotels.com/api/hotel/v1",
        ).rstrip("/")
        api_key = os.getenv("HOTEL_API_KEY", "").strip()

        provider = os.getenv("LLM_PROVIDER", "").strip().lower()
        gemini_key = os.getenv("GEMINI_API_KEY", "").strip() or None
        raw_openai_key = os.getenv("OPENAI_API_KEY", "").strip() or None
        raw_openai_base = os.getenv("OPENAI_BASE_URL", "").strip() or None

        if gemini_key and (provider == "gemini" or raw_openai_key is None):
            openai_api_key = gemini_key
            openai_base_url = "https://generativelanguage.googleapis.com/v1beta/openai/"
            openai_model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
        else:
            openai_api_key = raw_openai_key
            openai_base_url = raw_openai_base
            openai_model = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"

        return cls(
            api_base_url=api_base_url,
            api_key=api_key,
            openai_api_key=openai_api_key,
            openai_base_url=openai_base_url,
            openai_model=openai_model,
        )
