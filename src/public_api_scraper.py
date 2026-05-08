"""
Public-API job scraper — RemoteOK + Hacker News + HuggingFace.

Why this exists alongside the Selenium scraper:
- LinkedIn requires login + has aggressive anti-bot — fragile for demos
- Public APIs return clean JSON, no parsing, no rate limiting issues
- We get real, current job postings with zero friction
- The Selenium scraper is kept to show you can do hard scraping
  but the actual demo runs on these stable sources

Sources:
1. RemoteOK   → https://remoteok.com/api (no auth, ~1000 active jobs)
2. Hacker News "Who is Hiring" → Algolia API (no auth, ~500 jobs/month)
3. HuggingFace jacob-hugging-face/job-descriptions (already-cleaned dataset)

Output: same JSONL format as scraper.py — fully compatible with the rest
of the pipeline.
"""
from __future__ import annotations

import html as html_lib
import json
import re
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import httpx

from config import get_settings, setup_logging

logger = setup_logging("public_scraper")
settings = get_settings()


# ── Shared output schema (matches scraper.py RawJobPosting) ───────────────────

@dataclass
class RawJobPosting:
    job_id: str
    title: str
    company_name: str
    location: str
    description: str
    posted_date: str
    job_url: str
    employment_type: str
    seniority_level: str
    category: str
    source_name: str           # "remoteok" | "hackernews" | "huggingface"
    scraped_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())


# ── Helpers ───────────────────────────────────────────────────────────────────

_HTML_TAG_RE = re.compile(r"<[^>]+>")


def _clean_html(text: str) -> str:
    """Strip HTML tags + decode HTML entities."""
    if not text:
        return ""
    text = _HTML_TAG_RE.sub(" ", text)
    text = html_lib.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


def _categorize(title: str) -> str:
    """Map job title to one of our 10 standard categories."""
    t = title.lower()
    if "data scientist" in t:
        return "Data Scientist"
    if "ml " in t or "machine learning" in t:
        return "ML Engineer"
    if "data engineer" in t:
        return "Data Engineer"
    if "data analyst" in t or "analytics" in t:
        return "Data Analyst"
    if "product manager" in t or " pm " in t:
        return "Product Manager"
    if "ai engineer" in t or "llm" in t or "genai" in t:
        return "AI Engineer"
    if "backend" in t or "back-end" in t:
        return "Backend Engineer"
    if "devops" in t or "sre" in t or "platform" in t:
        return "DevOps Engineer"
    if "full stack" in t or "fullstack" in t or "full-stack" in t:
        return "Full Stack Engineer"
    if "engineer" in t or "developer" in t:
        return "Software Engineer"
    return "Other"


# ── Source 1: RemoteOK ────────────────────────────────────────────────────────

REMOTEOK_API = "https://remoteok.com/api"

# RemoteOK requires a real-looking User-Agent or it returns 403
REMOTEOK_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
    "Accept": "application/json,text/html;q=0.9",
}


def scrape_remoteok(max_records: int = 500) -> list[RawJobPosting]:
    """
    Fetch jobs from RemoteOK's public JSON feed.
    Free, no auth required. Returns ~1000 active remote jobs.
    """
    logger.info("Fetching RemoteOK jobs")
    try:
        with httpx.Client(headers=REMOTEOK_HEADERS, timeout=30) as client:
            resp = client.get(REMOTEOK_API)
            resp.raise_for_status()
            data = resp.json()
    except Exception as e:
        logger.error("RemoteOK fetch failed", extra={"error": str(e)})
        return []

    # First element is metadata — skip it
    jobs_raw = data[1:] if data and isinstance(data[0], dict) and data[0].get("legal") else data

    postings: list[RawJobPosting] = []
    for entry in jobs_raw[:max_records]:
        if not isinstance(entry, dict):
            continue
        try:
            title = entry.get("position", "") or entry.get("title", "")
            company = entry.get("company", "")
            description = _clean_html(entry.get("description", ""))

            if not title or not description or len(description) < 50:
                continue

            posting = RawJobPosting(
                job_id=str(entry.get("id") or entry.get("slug") or uuid.uuid4()),
                title=title,
                company_name=company,
                location=entry.get("location", "Remote"),
                description=description,
                posted_date=entry.get("date", ""),
                job_url=entry.get("url", ""),
                employment_type="full-time",
                seniority_level="",
                category=_categorize(title),
                source_name="remoteok",
            )
            postings.append(posting)
        except Exception as e:
            logger.debug("Skipping RemoteOK row", extra={"error": str(e)})
            continue

    logger.info("RemoteOK done", extra={"count": len(postings)})
    return postings


# ── Source 2: Hacker News "Who is Hiring" via Algolia ────────────────────────

HN_ALGOLIA_API = "https://hn.algolia.com/api/v1/search_by_date"


def scrape_hackernews_hiring(max_records: int = 200) -> list[RawJobPosting]:
    """
    Pull recent comments from HN 'Ask HN: Who is Hiring?' threads.
    Each comment is one job posting written by an employer.

    Why HN: small but extremely high-quality — these are real engineers
    posting real jobs at real companies with detailed tech stacks.
    """
    logger.info("Fetching Hacker News hiring posts")
    params = {
        "tags": "comment",
        "query": "hiring",
        "hitsPerPage": min(max_records, 200),
    }

    try:
        with httpx.Client(timeout=30) as client:
            resp = client.get(HN_ALGOLIA_API, params=params)
            resp.raise_for_status()
            data = resp.json()
    except Exception as e:
        logger.error("HN fetch failed", extra={"error": str(e)})
        return []

    postings: list[RawJobPosting] = []
    for hit in data.get("hits", []):
        text = _clean_html(hit.get("comment_text", ""))
        if len(text) < 100:
            continue

        # Try to extract a job title from the first line
        first_line = text.split(".")[0][:150]
        title_match = re.search(r"(senior|junior|lead|staff|principal|software|data|ml|ai|backend|frontend|full[\-\s]?stack|product|devops|sre)\s+(\w+\s*){0,3}engineer|manager|scientist|analyst", first_line, re.IGNORECASE)
        title = title_match.group(0) if title_match else "Software Engineer"

        # Try to find a company name (often "CompanyName | Role | Location")
        company_match = re.match(r"^([A-Z][A-Za-z0-9& ]{1,30?})\s*[|\-–]\s*", text)
        company = company_match.group(1).strip() if company_match else "Unknown"

        try:
            posting = RawJobPosting(
                job_id=str(hit.get("objectID", uuid.uuid4())),
                title=title.title(),
                company_name=company,
                location="",
                description=text[:3000],
                posted_date=hit.get("created_at", ""),
                job_url=f"https://news.ycombinator.com/item?id={hit.get('objectID', '')}",
                employment_type="",
                seniority_level="",
                category=_categorize(title),
                source_name="hackernews",
            )
            postings.append(posting)
        except Exception as e:
            logger.debug("Skipping HN row", extra={"error": str(e)})
            continue

    logger.info("Hacker News done", extra={"count": len(postings)})
    return postings


# ── Source 3: HuggingFace dataset (already-cleaned) ───────────────────────────

def scrape_huggingface(max_records: int = 500) -> list[RawJobPosting]:
    """
    Use the jacob-hugging-face/job-descriptions dataset as a third source.
    This is pre-cleaned data — no scraping involved, but counts as a "source".
    """
    logger.info("Loading HuggingFace dataset")
    try:
        from datasets import load_dataset
        ds = load_dataset("jacob-hugging-face/job-descriptions", split="train")
    except Exception as e:
        logger.error("HF dataset load failed", extra={"error": str(e)})
        return []

    postings: list[RawJobPosting] = []
    for i, row in enumerate(ds):
        if i >= max_records:
            break
        try:
            posting = RawJobPosting(
                job_id=f"hf-{i}",
                title=row.get("position_title", "") or "",
                company_name=row.get("company_name", "") or "",
                location=row.get("location", "") or "",
                description=row.get("job_description", "") or "",
                posted_date="",
                job_url="",
                employment_type="",
                seniority_level="",
                category=_categorize(row.get("position_title", "") or ""),
                source_name="huggingface",
            )
            if posting.title and posting.description:
                postings.append(posting)
        except Exception as e:
            logger.debug("Skipping HF row", extra={"error": str(e)})
            continue

    logger.info("HuggingFace done", extra={"count": len(postings)})
    return postings


# ── Main orchestrator ─────────────────────────────────────────────────────────

def scrape_all(
    remoteok_limit: int = 500,
    hn_limit: int = 200,
    hf_limit: int = 500,
    output_path: Path | None = None,
) -> dict:
    """
    Run all three public-API sources in sequence.
    Writes to data/raw/jobs_raw.jsonl in the same format as scraper.py.
    Returns stats dict with per-source counts.
    """
    out = output_path or settings.raw_data_path
    out.parent.mkdir(parents=True, exist_ok=True)

    stats = {"remoteok": 0, "hackernews": 0, "huggingface": 0, "total": 0, "errors": 0}
    seen_ids: set[str] = set()

    # Read existing IDs if checkpoint exists
    if out.exists():
        with out.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    seen_ids.add(json.loads(line).get("job_id", ""))
                except json.JSONDecodeError:
                    continue
        logger.info("Resuming with existing records", extra={"existing": len(seen_ids)})

    with out.open("a", encoding="utf-8") as fout:
        for source_func, key, limit in [
            (scrape_remoteok, "remoteok", remoteok_limit),
            (scrape_hackernews_hiring, "hackernews", hn_limit),
            (scrape_huggingface, "huggingface", hf_limit),
        ]:
            try:
                postings = source_func(max_records=limit)
                for p in postings:
                    if p.job_id in seen_ids:
                        continue
                    seen_ids.add(p.job_id)
                    fout.write(json.dumps(asdict(p), ensure_ascii=False) + "\n")
                    fout.flush()
                    stats[key] += 1
                    stats["total"] += 1
            except Exception as e:
                logger.error(f"{key} source failed", extra={"error": str(e)})
                stats["errors"] += 1
            time.sleep(1)  # polite gap between source APIs

    logger.info("Public API scrape complete", extra=stats)
    return stats


if __name__ == "__main__":
    result = scrape_all()
    print(json.dumps(result, indent=2))
