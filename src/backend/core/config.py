import yaml
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field
from pathlib import Path

# Paths
ROOT_DIR = Path(__file__).parent.parent.parent.parent
CONFIG_DIR = ROOT_DIR / "config"
SETTINGS_PATH = CONFIG_DIR / "settings.yml"

# Hugging Face Inference API base URL (kept for reference, not used in offline mode)
HF_INFERENCE_URL = "https://router.huggingface.co/hf-inference/models"

# ─── Local offline model paths (resolved from project root) ──────────────────
EMBEDDING_MODEL_LOCAL_PATH = str(ROOT_DIR / "models" / "mixedbread-ai")
LLM_MODEL_LOCAL_PATH = str(ROOT_DIR / "models" / "llama-3.2-3b-instruct")
# ─────────────────────────────────────────────────────────────────────────────


def load_yaml_config() -> dict:
    if SETTINGS_PATH.exists():
        with open(SETTINGS_PATH, "r") as f:
            return yaml.safe_load(f) or {}
    return {}


class Settings(BaseSettings):
    """
    App configurations combining settings.yml and .env secrets.
    """
    app_name: str = "Docling RAG API"
    app_version: str = "1.0.0"

    # Database connection from .env
    # pydantic-settings auto-maps field names to env vars (case-insensitive)
    postgres_user: str = Field("rag_user")
    postgres_password: str = Field("rag_password")
    postgres_db: str = Field("rag_db")
    postgres_host: str = Field("localhost")
    postgres_port: int = Field(5432)  # matches Docker mapping 5434:5432

    vector_dimensions: int = 1024
    chunk_size: int = 800
    chunk_overlap: int = 100

    # Hugging Face API Token (from .env) — not needed for offline models
    hf_api_token: str = Field("")

    # HuggingFace model IDs (kept for reference)
    embedding_model: str = "mixedbread-ai"
    llm_model: str = "gemma:2b"

    # ─── Local offline model paths ────────────────────────────────────────────
    embedding_model_local_path: str = EMBEDDING_MODEL_LOCAL_PATH
    llm_model_local_path: str = LLM_MODEL_LOCAL_PATH
    # ─────────────────────────────────────────────────────────────────────────

    model_config = SettingsConfigDict(env_file=str(ROOT_DIR / ".env"), env_file_encoding="utf-8", extra="ignore")

    @property
    def database_url(self) -> str:
        return f"postgresql+asyncpg://{self.postgres_user}:{self.postgres_password}@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"

    @property
    def hf_headers(self) -> dict:
        """Common authorization headers for HuggingFace Inference API."""
        return {"Authorization": f"Bearer {self.hf_api_token}"}

    @classmethod
    def from_yaml(cls):
        yaml_data = load_yaml_config()
        
        # Parse database URL from YAML
        from urllib.parse import urlparse
        db_url = yaml_data.get("database", {}).get("url", "")
        parsed = urlparse(db_url)

        base_kwargs = {
            "app_name": yaml_data.get("app", {}).get("name", "Docling RAG API"),
            "app_version": yaml_data.get("app", {}).get("version", "1.0.0"),
            "vector_dimensions": yaml_data.get("vector_search", {}).get("dimensions", 1024),
            "chunk_size": yaml_data.get("vector_search", {}).get("chunk_size", 800),
            "chunk_overlap": yaml_data.get("vector_search", {}).get("chunk_overlap", 100),
            "embedding_model": yaml_data.get("embedding", {}).get("model", "mixedbread-ai"),
            "llm_model": yaml_data.get("llm", {}).get("model", "mistralai/Mistral-7B-Instruct-v0.3"),
            "embedding_model_local_path": yaml_data.get("embedding", {}).get(
                "local_path", EMBEDDING_MODEL_LOCAL_PATH
            ),
            "llm_model_local_path": yaml_data.get("llm", {}).get(
                "local_path", LLM_MODEL_LOCAL_PATH
            ),
            # ── Database from YAML ──────────────────────────────────────────
            "postgres_user": parsed.username or "rag_user",
            "postgres_password": parsed.password or "rag_password",
            "postgres_host": parsed.hostname or "localhost",
            "postgres_port": parsed.port or 5432,
            "postgres_db": parsed.path.lstrip("/") or "rag_db",
        }
        return cls(**base_kwargs)


settings = Settings.from_yaml()