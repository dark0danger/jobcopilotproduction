"""Settings loaded from .env and the environment."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    """One place for the model, the data files and the output folder."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Groq Cloud LLM
    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"
    groq_temperature: float = Field(default=0.0, ge=0.0, le=1.0)
    groq_max_retries: int = Field(default=4, ge=0)
    groq_max_tokens: int = Field(default=4000, gt=0)
    groq_reasoning_effort: str = ""  # only for the gpt-oss models

    # LangSmith observability
    langsmith_tracing: bool = False
    langsmith_endpoint: str = "https://api.smith.langchain.com"
    langsmith_api_key: str = ""
    langsmith_project: str = "jobcopilot-production"

    # Runtime
    max_agent_steps: int = Field(default=16, gt=0)
    app_env: str = "local"

    # Data
    sample_cases_path: Path = PROJECT_ROOT / "data" / "sample_cases.json"
    jobs_path: Path = PROJECT_ROOT / "data" / "jobs.json"

    # Output
    outputs_dir: Path = PROJECT_ROOT / "outputs"

    @field_validator("sample_cases_path", "jobs_path", "outputs_dir", mode="before")
    @classmethod
    def resolve_project_paths(cls, value: str | Path) -> Path:
        """Relative paths are read from the project root, not from the shell."""
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        return path.resolve()

    @property
    def result_path(self) -> Path:
        return self.outputs_dir / "result.json"

    @property
    def report_path(self) -> Path:
        return self.outputs_dir / "report.md"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached settings."""
    return Settings()
