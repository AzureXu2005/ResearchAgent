from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "sqlite:///./data/research.db"
    data_dir: Path = Path("data")
    frontend_origin: str = "http://localhost:5173"
    secure_cookies: bool = False
    session_days: int = 7
    max_upload_mb: int = 25
    oss_access_key_id: str = ""
    oss_access_key_secret: str = ""
    oss_bucket: str = ""
    oss_region: str = ""
    oss_endpoint: str = ""
    oss_prefix: str = ""
    drawio_mcp_entry: str = ""
    drawio_mcp_node: str = "node"
    drawio_base_url: str = "https://app.diagrams.net/"
    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-flash"
    clarification_timeout_seconds: int = 86400
    tavily_api_key: str = ""
    qdrant_url: str = ""
    qdrant_api_key: str = ""
    qdrant_collection: str = "research_documents"
    qdrant_memory_collection: str = "research_memories"
    memory_similarity_threshold: float = Field(default=0.35, ge=0, le=1)
    embedding_base_url: str = ""
    embedding_api_key: str = ""
    embedding_model: str = ""
    embedding_dimensions: int = 1024
    embedding_batch_size: int = Field(default=10, ge=1, le=256)
    agent_timeout_seconds: int = 600
    agent_max_turns: int = 30
    agent_search_call_limit: int = Field(default=10, ge=1, le=100)
    agent_search_reserve: int = Field(default=3, ge=0, le=20)
    scratch_retention_days: int = Field(default=7, ge=1, le=90)
    agent_temperature: float = Field(default=0.0, ge=0, le=2)
    agent_tool_call_limit: int = Field(default=90, ge=10, le=2000)
    agent_delegation_limit: int = Field(default=6, ge=0, le=50)
    read_window_chars: int = Field(default=18000, ge=1000, le=100000)
    context_budget_chars: int = 48000
    runtime_context_budget_chars: int = Field(default=240000, ge=12000)
    runtime_context_budget_tokens: int = Field(default=100000, ge=1024)
    max_concurrent_runs: int = 3


@lru_cache
def get_settings() -> Settings:
    return Settings()
