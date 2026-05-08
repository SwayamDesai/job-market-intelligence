"""
FastAPI orchestrator — HTTP layer over the full pipeline.

Design decisions:
- Background tasks for pipeline runs: HTTP returns immediately with job_id,
  long-running work happens async. Client polls /pipeline/status.
- In-memory job registry (dict): sufficient for single-node deployment.
  In production, swap for Redis/Firestore to support multiple Cloud Run instances.
- Pydantic models for all request/response: automatic validation + OpenAPI docs
  at /docs (free Swagger UI from FastAPI).
- Lifespan context manager: ensures driver/index resources are properly cleaned up
  on shutdown — important for Cloud Run where instances are recycled.
"""
from __future__ import annotations

import sys
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastapi import BackgroundTasks, FastAPI, HTTPException
from pydantic import BaseModel, Field

from config import get_settings, setup_logging
from llm_client import get_llm_client
from normalizer import NormalizationPipeline
from quality_scorer import score_record
from rule_based_labeler import label_job

logger = setup_logging("app")
settings = get_settings()

# ── In-memory job registry ────────────────────────────────────────────────────
# Maps job_id → status dict. Replace with Redis on multi-instance deployments.

_pipeline_jobs: dict[str, dict] = {}


# ── Pydantic models ───────────────────────────────────────────────────────────

class PipelineRunRequest(BaseModel):
    urls: list[str] = Field(..., description="List of job posting URLs to process")
    batch_size: int = Field(default=100, ge=1, le=1000)


class PipelineRunResponse(BaseModel):
    job_id: str
    status: str
    submitted_at: str


class PipelineStatusRequest(BaseModel):
    job_id: str


class PipelineStatusResponse(BaseModel):
    job_id: str
    status: str          # "running" | "completed" | "failed"
    records_processed: int
    errors: int
    started_at: str
    completed_at: Optional[str] = None
    message: Optional[str] = None


class ExtractRequest(BaseModel):
    description: str = Field(..., min_length=10)
    title: str = Field(default="")
    company: str = Field(default="")
    location: str = Field(default="")
    use_llm: bool = Field(default=True)


class NormalizeRequest(BaseModel):
    company_name: str


class NormalizeResponse(BaseModel):
    raw: str
    canonical: str
    confidence: str
    match_type: str
    similarity_score: float


class HealthResponse(BaseModel):
    status: str
    timestamp: str
    components: dict[str, str]


# ── Shared state (initialised in lifespan) ────────────────────────────────────

_norm_pipeline: Optional[NormalizationPipeline] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialise expensive resources once on startup."""
    global _norm_pipeline
    logger.info("FastAPI starting up")
    _norm_pipeline = NormalizationPipeline()
    yield
    logger.info("FastAPI shutting down")
    # Clean up LLM client HTTP connection pool
    try:
        get_llm_client().close()
    except Exception:
        pass


# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Job Market Intelligence API",
    description="Pipeline orchestration and signal extraction API",
    version="1.0.0",
    lifespan=lifespan,
)


# ── Background pipeline task ──────────────────────────────────────────────────

def _run_pipeline_background(
    job_id: str,
    urls: list[str],
    batch_size: int,
) -> None:
    """
    Full pipeline for a batch of URLs:
    fetch raw content → extract signals → normalize → score → load to BQ
    Runs in FastAPI BackgroundTasks (thread pool) so it doesn't block the event loop.
    """
    import json
    import httpx

    registry = _pipeline_jobs[job_id]
    registry["status"] = "running"
    errors = 0
    processed = 0

    try:
        from bigquery_loader import BigQueryLoader
        bq = BigQueryLoader()
        llm = get_llm_client()
        enriched_batch: list[dict] = []

        for i in range(0, len(urls), batch_size):
            url_chunk = urls[i : i + batch_size]

            for url in url_chunk:
                try:
                    # In a real system, the scraper would pre-populate data/raw.
                    # Here we stub the fetch — replace with scraper output lookup.
                    job_data = {
                        "job_id": str(uuid.uuid4()),
                        "title": "",
                        "company_name": "",
                        "location": "",
                        "description": "",
                        "job_url": url,
                        "scraped_at": datetime.utcnow().isoformat(),
                    }

                    # Extract signals
                    labeled, source = llm.extract(
                        title=job_data["title"],
                        company=job_data["company_name"],
                        location=job_data["location"],
                        description=job_data["description"],
                    )

                    # Normalize
                    norm = _norm_pipeline.process_record(  # type: ignore[union-attr]
                        job_id=job_data["job_id"],
                        title=job_data["title"],
                        company_raw=job_data["company_name"],
                        location=job_data["location"],
                        tech_stack_raw=labeled.tech_stack,
                    )

                    # Score
                    qs = score_record(
                        job_id=job_data["job_id"],
                        company_canonical=norm.company_normalized.canonical_name,
                        tech_stack=norm.tech_stack_normalized,
                        seniority=labeled.seniority,
                        seniority_confidence=labeled.seniority_confidence,
                        remote_type=labeled.remote_type,
                        description_length=len(job_data["description"]),
                        is_duplicate=norm.is_duplicate,
                    )

                    enriched_batch.append({
                        "job_id": job_data["job_id"],
                        "scraped_at": job_data["scraped_at"],
                        "title": job_data["title"],
                        "company_raw": job_data["company_name"],
                        "company_canonical": norm.company_normalized.canonical_name,
                        "company_confidence": norm.company_normalized.confidence,
                        "location": job_data["location"],
                        "remote_type": labeled.remote_type,
                        "seniority": labeled.seniority,
                        "seniority_confidence": labeled.seniority_confidence,
                        "tech_stack": labeled.tech_stack,
                        "tech_stack_normalized": norm.tech_stack_normalized,
                        "tech_categories": norm.tech_categories,
                        "key_responsibilities": labeled.key_responsibilities,
                        "quality_score": qs.total_score,
                        "quality_tier": qs.quality_tier,
                        "is_duplicate": norm.is_duplicate,
                        "source_url": url,
                        "description_length": len(job_data["description"]),
                        "labeler_source": source,
                    })
                    processed += 1

                except Exception as e:
                    logger.error("Record processing failed", extra={"url": url, "error": str(e)})
                    errors += 1

            # Flush batch to BigQuery
            if enriched_batch:
                result = bq.load_batch(enriched_batch)
                logger.info("BQ batch loaded", extra=result)
                enriched_batch = []

        registry["status"] = "completed"
        registry["records_processed"] = processed
        registry["errors"] = errors
        registry["completed_at"] = datetime.utcnow().isoformat()
        logger.info("Pipeline job complete", extra={"job_id": job_id, "processed": processed})

    except Exception as e:
        logger.error("Pipeline job failed", extra={"job_id": job_id, "error": str(e)}, exc_info=True)
        registry["status"] = "failed"
        registry["errors"] = errors
        registry["message"] = str(e)
        registry["completed_at"] = datetime.utcnow().isoformat()


# ── Routes ────────────────────────────────────────────────────────────────────

@app.post("/pipeline/run", response_model=PipelineRunResponse)
async def run_pipeline(
    request: PipelineRunRequest,
    background_tasks: BackgroundTasks,
) -> PipelineRunResponse:
    """
    Trigger the full pipeline for a batch of job URLs.
    Returns immediately with a job_id — poll /pipeline/status to track progress.
    """
    job_id = str(uuid.uuid4())
    now = datetime.utcnow().isoformat()

    _pipeline_jobs[job_id] = {
        "status": "queued",
        "records_processed": 0,
        "errors": 0,
        "started_at": now,
        "completed_at": None,
        "message": None,
    }

    background_tasks.add_task(
        _run_pipeline_background,
        job_id=job_id,
        urls=request.urls,
        batch_size=request.batch_size,
    )

    logger.info("Pipeline job queued", extra={"job_id": job_id, "n_urls": len(request.urls)})
    return PipelineRunResponse(job_id=job_id, status="queued", submitted_at=now)


@app.post("/pipeline/status", response_model=PipelineStatusResponse)
async def pipeline_status(request: PipelineStatusRequest) -> PipelineStatusResponse:
    """Check status of a pipeline run."""
    job = _pipeline_jobs.get(request.job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job ID not found")
    return PipelineStatusResponse(job_id=request.job_id, **job)


@app.post("/extract")
async def extract_signals(request: ExtractRequest) -> dict:
    """
    Extract structured signals from a single job description.
    Useful for testing the pipeline on individual records.
    """
    try:
        if request.use_llm and get_llm_client().health_check():
            labeled, source = get_llm_client().extract(
                title=request.title,
                company=request.company,
                location=request.location,
                description=request.description,
            )
        else:
            labeled = label_job(request.title, request.company, request.location, request.description)
            source = "rule_based"

        return {
            "company_name": labeled.company_name,
            "company_name_normalized": labeled.company_name_normalized,
            "tech_stack": labeled.tech_stack,
            "seniority": labeled.seniority,
            "seniority_confidence": labeled.seniority_confidence,
            "remote_type": labeled.remote_type,
            "team_size_signal": labeled.team_size_signal,
            "key_responsibilities": labeled.key_responsibilities,
            "requires_clearance": labeled.requires_clearance,
            "visa_sponsorship": labeled.visa_sponsorship,
            "labeler_source": source,
        }
    except Exception as e:
        logger.error("Extract endpoint failed", extra={"error": str(e)}, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/normalize", response_model=NormalizeResponse)
async def normalize_company(request: NormalizeRequest) -> NormalizeResponse:
    """Normalize a single company name against the canonical ontology."""
    if _norm_pipeline is None:
        raise HTTPException(status_code=503, detail="Normalizer not initialised")
    result = _norm_pipeline.company_normalizer.normalize(request.company_name)
    return NormalizeResponse(
        raw=result.raw_name,
        canonical=result.canonical_name,
        confidence=result.confidence,
        match_type=result.match_type,
        similarity_score=result.similarity_score,
    )


@app.get("/quality-report")
async def quality_report() -> dict:
    """Return latest quality metrics from BigQuery."""
    try:
        from bigquery_loader import BigQueryLoader
        bq = BigQueryLoader()
        return {"distribution": bq.get_quality_distribution()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Health check — reports status of each component."""
    components: dict[str, str] = {}

    # vLLM
    try:
        components["vllm"] = "ok" if get_llm_client().health_check() else "unavailable"
    except Exception:
        components["vllm"] = "error"

    # Normalizer
    components["normalizer"] = "ok" if _norm_pipeline is not None else "not_initialised"

    # BigQuery
    try:
        from bigquery_loader import BigQueryLoader
        BigQueryLoader()
        components["bigquery"] = "ok"
    except Exception as e:
        components["bigquery"] = f"error: {str(e)[:50]}"

    overall = "ok" if all(v == "ok" for v in components.values()) else "degraded"
    return HealthResponse(
        status=overall,
        timestamp=datetime.utcnow().isoformat(),
        components=components,
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8080, reload=False, workers=1)
