from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- storage ---
    database_url: str = "sqlite:///./data/app.db"  # postgresql+psycopg://... in docker
    checkpoint_db: str = "./data/checkpoints.db"  # used when database_url is sqlite
    chroma_path: str = "./data/chroma"
    chroma_host: str = ""  # set in docker to use the ChromaDB server
    chroma_port: int = 8000
    vector_backend: str = "auto"  # auto | chroma | local

    # --- queue ---
    redis_url: str = ""  # empty => no Celery, jobs run in a local thread
    sync_execution: bool = False  # run jobs inline (tests)

    # --- LLMs ---
    anthropic_api_key: str = ""
    openai_api_key: str = ""
    anthropic_model: str = "claude-sonnet-5-5"
    openai_model: str = "gpt-4o-mini"
    openai_structured_method: str = "json_schema"  # for compat endpoints; use function_calling if a host lacks json_schema
    openai_base_url: str = ""  # any OpenAI-compatible endpoint (Gemini, Groq, OpenRouter, Ollama)
    supervisor_provider: str = "auto"  # auto | anthropic | openai | fake
    agent_provider: str = "auto"
    cheap_provider: str = "auto"  # memory extraction / responder
    llm_timeout_s: int = 60
    llm_max_retries: int = 2

    # --- behaviour / guard rails ---
    refund_approval_threshold: float = 100.0
    max_steps: int = 8
    max_tool_iterations: int = 4
    low_confidence: float = 0.4
    max_thread_cost_usd: float = 0.50
    memory_top_k: int = 4
    memory_dedupe_similarity: float = 0.92
    reviewer_token: str = ""  # if set, reviewer endpoints require X-Reviewer-Token

    def ensure_dirs(self) -> None:
        Path(self.checkpoint_db).parent.mkdir(parents=True, exist_ok=True)
        Path(self.chroma_path).mkdir(parents=True, exist_ok=True)
        if self.database_url.startswith("sqlite:///"):
            Path(self.database_url.replace("sqlite:///", "", 1)).parent.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    s.ensure_dirs()
    return s
