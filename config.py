import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
    browser_headless: bool = os.getenv("BROWSER_HEADLESS", "false").strip().lower() in {
        "1",
        "true",
        "yes",
    }
    sqlite_path: str = os.getenv("SQLITE_PATH", "database/agent_memory.sqlite")
    action_timeout_ms: int = 10000
    max_read_chars: int = 3000


settings = Settings()