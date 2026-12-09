"""Application configuration loaded securely from environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    """Strongly typed application settings with secret masking for API keys."""

    model_config = SettingsConfigDict(
        env_file=(str(PROJECT_ROOT / ".env"), str(BACKEND_ROOT / ".env")),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application
    app_name: str = "Drone Security Analyst"
    app_env: Literal["development", "staging", "production", "test"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    api_host: str = "0.0.0.0"
    api_port: int = Field(default=8000, ge=1, le=65535)

    # Gemini Vision & LangGraph Reasoning (Backend-only secret)
    gemini_api_key: SecretStr | None = Field(default=None)
    gemini_model: str = Field(default="gemini-2.5-flash", min_length=3)
    gemini_fallback_models: str = Field(
        default="gemini-3.5-flash-lite,gemini-3.5-flash,gemini-3.6-flash"
    )
    gemini_timeout_seconds: int = Field(default=45, ge=5, le=300)
    gemini_max_retries: int = Field(default=2, ge=0, le=5)

    # MongoDB Persistence
    mongodb_uri: str = Field(default="mongodb://localhost:27017", min_length=1)
    mongodb_db_name: str = Field(default="drone_security_analyst", min_length=1)
    mongodb_timeout_ms: int = Field(default=3000, ge=250, le=30000)

    # Video Processing & Frame Extraction
    max_upload_mb: int = Field(default=100, ge=1, le=1024)
    frame_sample_seconds: float = Field(default=2.0, gt=0.1, le=60.0)
    max_frames_per_video: int = Field(default=20, ge=1, le=120)
    motion_delta_threshold: float = Field(default=12.0, ge=0.0, le=255.0)
    upload_dir: Path = Field(default=BACKEND_ROOT / "uploads")
    frames_dir: Path = Field(default=BACKEND_ROOT / "extracted_frames")

    # Security Rule Defaults
    night_hours_start: int = Field(default=22, ge=0, le=23)
    night_hours_end: int = Field(default=5, ge=0, le=23)
    loitering_min_consecutive_frames: int = Field(default=2, ge=2, le=20)

    # CORS
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    @field_validator("gemini_api_key", mode="before")
    @classmethod
    def _reject_placeholder_api_key(cls, value: str | SecretStr | None) -> str | SecretStr | None:
        if value is None:
            return None
        raw = value.get_secret_value() if isinstance(value, SecretStr) else str(value)
        cleaned = raw.strip()
        if not cleaned or cleaned == "your_gemini_api_key_here":
            return None
        return cleaned

    @field_validator("upload_dir", "frames_dir", mode="before")
    @classmethod
    def _resolve_relative_dir(cls, value: str | Path) -> Path:
        path = Path(value)
        if not path.is_absolute():
            return (PROJECT_ROOT / path).resolve()
        return path

    @property
    def cors_origin_list(self) -> list[str]:
        """Parse comma-separated CORS origins into a clean list."""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def gemini_fallback_model_list(self) -> list[str]:
        """Parse comma-separated fallback Gemini models excluding primary model."""
        return [
            m.strip()
            for m in self.gemini_fallback_models.split(",")
            if m.strip() and m.strip() != self.gemini_model
        ]

    @property
    def is_gemini_configured(self) -> bool:
        """Return whether a non-empty Gemini API key is configured without exposing it."""
        return bool(self.gemini_api_key and self.gemini_api_key.get_secret_value().strip())

    def ensure_runtime_directories(self) -> None:
        """Ensure upload and extracted frame directories exist."""
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.frames_dir.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
