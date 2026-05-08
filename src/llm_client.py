"""
vLLM inference client with retry logic, batching, and rule-based fallback.

Design principles:
- The LLM is not a hard dependency — if it's down, the pipeline keeps running
  via rule_based_labeler. This is graceful degradation.
- Exponential backoff: 1s → 2s → 4s on transient failures
- Batching 10 requests together improves GPU utilisation (KV cache sharing)
- Latency tracked at p50/p90/p99 — the metrics interviewers care about
"""
from __future__ import annotations

import json
import statistics
import time
from dataclasses import asdict, dataclass
from typing import Optional

import httpx

from config import get_settings, setup_logging
from rule_based_labeler import LabeledJob, label_job

logger = setup_logging("llm_client")
settings = get_settings()

INSTRUCTION = (
    "Extract structured signals from this job posting. "
    "Return ONLY valid JSON with no explanation."
)


# ── Metrics tracking ──────────────────────────────────────────────────────────

@dataclass
class InferenceMetrics:
    total_requests: int = 0
    llm_successes: int = 0
    fallback_count: int = 0
    latencies_ms: list = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.latencies_ms is None:
            self.latencies_ms = []

    @property
    def fallback_rate(self) -> float:
        return self.fallback_count / self.total_requests if self.total_requests else 0.0

    def percentile(self, p: int) -> float:
        if not self.latencies_ms:
            return 0.0
        sorted_lat = sorted(self.latencies_ms)
        idx = int(len(sorted_lat) * p / 100)
        return sorted_lat[min(idx, len(sorted_lat) - 1)]

    def summary(self) -> dict:
        return {
            "total_requests": self.total_requests,
            "llm_successes": self.llm_successes,
            "fallback_count": self.fallback_count,
            "fallback_rate": round(self.fallback_rate, 4),
            "p50_latency_ms": round(self.percentile(50), 1),
            "p90_latency_ms": round(self.percentile(90), 1),
            "p99_latency_ms": round(self.percentile(99), 1),
        }


_metrics = InferenceMetrics()


# ── Core client ───────────────────────────────────────────────────────────────

class VLLMClient:
    """
    OpenAI-compatible client for the vLLM endpoint.
    Uses httpx (async-ready) with a configurable timeout.
    """

    def __init__(self) -> None:
        self.base_url = settings.vllm_base_url
        self.model = settings.llm_model_name
        self.timeout = settings.llm_timeout_seconds
        self._client = httpx.Client(timeout=self.timeout)

    def _call_api(self, prompt: str) -> str:
        """Single synchronous API call to /v1/completions."""
        payload = {
            "model": self.model,
            "prompt": prompt,
            "max_tokens": 512,
            "temperature": 0.0,  # deterministic output for structured extraction
            "stop": ["<end_of_turn>", "</s>"],
        }
        response = self._client.post(
            f"{self.base_url}/completions",
            json=payload,
        )
        response.raise_for_status()
        data = response.json()
        return data["choices"][0]["text"].strip()

    def _build_prompt(self, title: str, company: str, location: str, description: str) -> str:
        user_content = (
            f"{INSTRUCTION}\n\n"
            f"Job Title: {title}\nCompany: {company}\nLocation: {location}\n\n"
            f"{description[:1500]}"
        )
        # Gemma chat template
        return (
            f"<bos><start_of_turn>user\n{user_content}<end_of_turn>\n"
            f"<start_of_turn>model\n"
        )

    def extract(
        self,
        title: str,
        company: str,
        location: str,
        description: str,
    ) -> tuple[LabeledJob, str]:
        """
        Extract signals from one job posting.
        Returns (LabeledJob, source) where source is "llm" or "rule_based".

        Retry with exponential backoff on transient errors.
        Falls back to rule_based_labeler on:
          - Connection errors (vLLM is down)
          - Invalid JSON in response
          - 3 consecutive failures
        """
        global _metrics
        _metrics.total_requests += 1

        prompt = self._build_prompt(title, company, location, description)

        for attempt in range(settings.llm_max_retries):
            try:
                t0 = time.monotonic()
                raw_output = self._call_api(prompt)
                latency_ms = (time.monotonic() - t0) * 1000
                _metrics.latencies_ms.append(latency_ms)

                labeled = _parse_llm_output(raw_output, company)
                _metrics.llm_successes += 1
                logger.debug(
                    "LLM extraction success",
                    extra={"latency_ms": round(latency_ms, 1), "title": title[:50]},
                )
                return labeled, "llm"

            except (httpx.ConnectError, httpx.TimeoutException) as e:
                wait = 2 ** attempt
                logger.warning(
                    "LLM endpoint unreachable",
                    extra={"attempt": attempt, "wait_s": wait, "error": str(e)},
                )
                if attempt < settings.llm_max_retries - 1:
                    time.sleep(wait)
                continue

            except (httpx.HTTPStatusError, json.JSONDecodeError, KeyError) as e:
                logger.warning(
                    "LLM response parse failed",
                    extra={"attempt": attempt, "error": str(e)},
                )
                if attempt < settings.llm_max_retries - 1:
                    time.sleep(2 ** attempt)
                continue

        # All retries exhausted — fall back to rule-based
        _metrics.fallback_count += 1
        logger.info("Falling back to rule_based_labeler", extra={"title": title[:50]})
        return label_job(title, company, location, description), "rule_based"

    def extract_batch(
        self,
        jobs: list[dict],
    ) -> list[tuple[LabeledJob, str]]:
        """
        Process a batch of jobs.
        vLLM handles batching internally — we just send requests sequentially
        and let vLLM's continuous batching fill the GPU efficiently.
        """
        results = []
        for job in jobs:
            labeled, source = self.extract(
                title=job.get("title", ""),
                company=job.get("company_name", ""),
                location=job.get("location", ""),
                description=job.get("description", ""),
            )
            results.append((labeled, source))
        return results

    def health_check(self) -> bool:
        """Returns True if vLLM endpoint is reachable."""
        try:
            resp = self._client.get(f"{self.base_url}/models", timeout=5)
            return resp.status_code == 200
        except Exception:
            return False

    def get_metrics(self) -> dict:
        return _metrics.summary()

    def close(self) -> None:
        self._client.close()


# ── Response parsing ──────────────────────────────────────────────────────────

def _parse_llm_output(raw: str, company_fallback: str) -> LabeledJob:
    """
    Parse LLM JSON output into a LabeledJob.
    Handles markdown code blocks (model sometimes wraps JSON in ```json ... ```).
    Raises json.JSONDecodeError if parsing fails entirely — caller handles fallback.
    """
    # Strip markdown code fences if present
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        lines = cleaned.split("\n")
        # Remove first line (```json) and last line (```)
        cleaned = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])

    data = json.loads(cleaned)

    return LabeledJob(
        company_name=data.get("company_name", company_fallback),
        company_name_normalized=data.get("company_name_normalized", company_fallback),
        tech_stack=_ensure_list(data.get("tech_stack", [])),
        seniority=str(data.get("seniority", "mid")),
        seniority_confidence=str(data.get("seniority_confidence", "low")),
        remote_type=str(data.get("remote_type", "unknown")),
        team_size_signal=str(data.get("team_size_signal", "unknown")),
        key_responsibilities=_ensure_list(data.get("key_responsibilities", [])),
        requires_clearance=bool(data.get("requires_clearance", False)),
        visa_sponsorship=bool(data.get("visa_sponsorship", False)),
    )


def _ensure_list(value: object) -> list:
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        return [value] if value else []
    return []


# ── Module-level singleton ────────────────────────────────────────────────────

_client_instance: Optional[VLLMClient] = None


def get_llm_client() -> VLLMClient:
    """Lazy singleton — only creates the HTTP client when first called."""
    global _client_instance
    if _client_instance is None:
        _client_instance = VLLMClient()
    return _client_instance
