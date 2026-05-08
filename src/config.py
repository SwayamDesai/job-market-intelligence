"""
Centralized configuration via pydantic-settings.
Every value comes from .env or environment — nothing hardcoded.

Why pydantic-settings: automatic .env parsing, type validation,
and @lru_cache gives us a cheap singleton pattern across the whole app.
"""
from __future__ import annotations

import json
import logging
import sys
from functools import lru_cache
from logging.handlers import RotatingFileHandler
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── GCP BigQuery ──────────────────────────────────────────────────────────
    gcp_project_id: str = Field(default="your-project-id", alias="GCP_PROJECT_ID")
    gcp_dataset: str = Field(default="job_market", alias="GCP_DATASET")
    gcp_table: str = Field(default="enriched_jobs", alias="GCP_TABLE")
    google_application_credentials: str = Field(
        default="", alias="GOOGLE_APPLICATION_CREDENTIALS"
    )

    # ── Supabase / PostgreSQL (ontology + normalization logs only) ────────────
    supabase_url: str = Field(
        default="postgresql://postgres:password@localhost:5432/postgres",
        alias="SUPABASE_URL",
    )

    # ── vLLM ─────────────────────────────────────────────────────────────────
    vllm_host: str = Field(default="localhost", alias="VLLM_HOST")
    vllm_port: int = Field(default=8000, alias="VLLM_PORT")

    @property
    def vllm_base_url(self) -> str:
        return f"http://{self.vllm_host}:{self.vllm_port}/v1"

    # ── Paths ─────────────────────────────────────────────────────────────────
    raw_data_path: Path = BASE_DIR / "data" / "raw" / "jobs_raw.jsonl"
    processed_data_path: Path = BASE_DIR / "data" / "processed"
    dataset_path: Path = BASE_DIR / "dataset"
    ontology_path: Path = BASE_DIR / "ontology"
    checkpoint_path: Path = BASE_DIR / "checkpoints"
    finetuned_model_path: Path = BASE_DIR / "finetuned-model"
    evaluation_path: Path = BASE_DIR / "evaluation"
    logs_path: Path = BASE_DIR / "logs"

    # ── Scraper ───────────────────────────────────────────────────────────────
    scraper_checkpoint_interval: int = 500
    scraper_session_rotation_interval: int = 100
    scraper_min_delay: float = 2.0
    scraper_max_delay: float = 5.0
    scraper_max_retries: int = 5

    # ── Normalizer ────────────────────────────────────────────────────────────
    fuzzy_match_threshold: float = 0.85
    fuzzy_high_confidence_threshold: float = 0.92
    dedup_similarity_threshold: float = 0.92

    # ── Quality Scorer ────────────────────────────────────────────────────────
    quality_high_threshold: int = 80
    quality_medium_threshold: int = 60

    # ── BigQuery ──────────────────────────────────────────────────────────────
    bq_batch_size: int = 1000

    # ── LLM Client ────────────────────────────────────────────────────────────
    llm_timeout_seconds: int = 30
    llm_max_retries: int = 3
    llm_batch_size: int = 10
    llm_model_name: str = "finetuned-gemma"

    def ensure_dirs(self) -> None:
        """Create all output directories on first use."""
        for p in (
            self.raw_data_path.parent,
            self.processed_data_path,
            self.dataset_path,
            self.ontology_path,
            self.checkpoint_path,
            self.finetuned_model_path,
            self.evaluation_path,
            self.logs_path,
        ):
            p.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached singleton — called everywhere, instantiated once."""
    s = Settings()
    s.ensure_dirs()
    return s


# ── Logging ───────────────────────────────────────────────────────────────────

class _JsonFormatter(logging.Formatter):
    """
    Emit one JSON object per log line.
    Cloud Logging / Datadog / any log aggregator can parse this directly.
    """

    def format(self, record: logging.LogRecord) -> str:
        payload: dict = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        if hasattr(record, "extra"):
            payload.update(record.extra)  # type: ignore[arg-type]
        return json.dumps(payload)


def setup_logging(name: str, level: int = logging.INFO) -> logging.Logger:
    """
    Returns a logger that writes JSON lines to stdout + a rotating file.
    10 MB max per file, 5 backups kept — prevents disk fill on long runs.
    """
    settings = get_settings()
    log_file = settings.logs_path / f"{name}.log"
    formatter = _JsonFormatter()

    file_handler = RotatingFileHandler(
        log_file, maxBytes=10 * 1024 * 1024, backupCount=5
    )
    file_handler.setFormatter(formatter)

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)

    logger = logging.getLogger(name)
    logger.setLevel(level)
    if not logger.handlers:
        logger.addHandler(file_handler)
        logger.addHandler(stream_handler)
    logger.propagate = False
    return logger
