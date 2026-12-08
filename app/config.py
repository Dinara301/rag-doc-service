from pathlib import Path
from typing import Literal, Self

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

CHAT_MODEL: str = "gpt-4o-mini"
EMBEDDING_MODEL: str = "text-embedding-3-small"

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DEFAULT_CHROMA_PATH: Path = PROJECT_ROOT / "data" / "chroma"

_CHROMA_EMBEDDED_FIELDS: frozenset[str] = frozenset({"chroma_path"})
_CHROMA_HTTP_FIELDS: frozenset[str] = frozenset(
    {"chroma_host", "chroma_port", "chroma_ssl", "chroma_timeout_seconds"}
)


class Settings(BaseSettings):
    """Runtime configuration, read from environment variables and a local `.env` file.

    Field names map to upper-case variables (`openai_api_key` -> `OPENAI_API_KEY`).
    Explicit constructor arguments override the environment, which keeps tests hermetic.
    """

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    openai_api_key: SecretStr = SecretStr("")
    chat_model: str = CHAT_MODEL
    embedding_model: str = EMBEDDING_MODEL
    chroma_mode: Literal["embedded", "http"] = "embedded"
    chroma_path: Path = DEFAULT_CHROMA_PATH
    chroma_host: str = Field(default="localhost", min_length=1)
    chroma_port: int = Field(default=8000, ge=1, le=65535)
    chroma_ssl: bool = False
    chroma_timeout_seconds: float = Field(default=10.0, gt=0)
    chunk_size_tokens: int = Field(default=800, gt=0)
    chunk_overlap_tokens: int = Field(default=150, ge=0)
    max_file_bytes: int = Field(default=10 * 1024 * 1024, gt=0)
    max_request_bytes: int = Field(default=50 * 1024 * 1024, gt=0)
    allowed_extensions: frozenset[str] = frozenset({".pdf", ".md", ".markdown", ".txt"})
    openai_timeout_seconds: float = Field(default=30.0, gt=0)
    openai_max_retries: int = Field(default=2, ge=0, le=10)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    log_json: bool = True
    metrics_enabled: bool = True

    @model_validator(mode="after")
    def _overlap_is_smaller_than_chunk(self) -> Self:
        """Reject an overlap that is not smaller than the chunk size (the splitter requires it)."""
        if self.chunk_overlap_tokens >= self.chunk_size_tokens:
            raise ValueError("chunk_overlap_tokens must be smaller than chunk_size_tokens")
        return self

    @model_validator(mode="after")
    def _request_limit_fits_one_file(self) -> Self:
        """Reject a request limit smaller than the per-file limit (one file could never fit)."""
        if self.max_request_bytes < self.max_file_bytes:
            raise ValueError("max_request_bytes must be >= max_file_bytes")
        return self

    @model_validator(mode="after")
    def _chroma_options_match_mode(self) -> Self:
        """Reject Chroma options that the selected mode would silently ignore."""
        if self.chroma_mode == "embedded":
            candidates, hint = _CHROMA_HTTP_FIELDS, "set CHROMA_MODE=http to use them"
        else:
            candidates, hint = _CHROMA_EMBEDDED_FIELDS, "remove it or set CHROMA_MODE=embedded"
        ignored = sorted(name.upper() for name in candidates & self.model_fields_set)
        if ignored:
            raise ValueError(
                f"{', '.join(ignored)} ignored with CHROMA_MODE={self.chroma_mode}: {hint}"
            )
        return self

    @property
    def openai_configured(self) -> bool:
        """Whether a non-empty OpenAI API key is set."""
        return bool(self.openai_api_key.get_secret_value())
