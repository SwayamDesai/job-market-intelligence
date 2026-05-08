"""
ATS (Applicant Tracking System) scraper — the industry-standard way.

This is exactly how LinkUp, Sumble, ZoomInfo, and SeekOut collect job data:
companies post jobs through Greenhouse/Lever/Ashby/Workable, and these ATS
providers expose PUBLIC JSON APIs intended for embedding on company sites.

Why this is better than HTML scraping:
- Zero anti-bot fights — these endpoints are designed to be consumed
- Clean structured JSON, not HTML soup
- Stable schemas — Greenhouse hasn't changed their API in years
- Real-time freshness — same data the company's own careers page shows
- No legal risk — ToS-aligned use of public endpoints

Sumble's JD says: "making sure URLs are associated with the right company...
SERP, and triangulating across sources." That's exactly the slug→company
mapping problem this module solves.

Adapter pattern: each ATS has its own JSON schema, but the public interface
(scrape_company → list[RawJobPosting]) is uniform.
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
from typing import Callable, Optional

import httpx

from config import get_settings, setup_logging

logger = setup_logging("ats_scraper")
settings = get_settings()


# ── Shared schema (matches public_api_scraper.py + scraper.py) ────────────────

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
    source_name: str             # "greenhouse" | "lever" | "ashby" | "workable"
    company_slug: str = ""       # the ATS-side identifier (e.g., "stripe")
    department: str = ""         # ATS often gives us this for free
    scraped_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())


# ── Helpers ───────────────────────────────────────────────────────────────────

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")


def _clean_html(text: str) -> str:
    if not text:
        return ""
    text = _HTML_TAG_RE.sub(" ", text)
    text = html_lib.unescape(text)
    return _WHITESPACE_RE.sub(" ", text).strip()


def _categorize(title: str) -> str:
    t = title.lower()
    if "data scientist" in t:
        return "Data Scientist"
    if "ml " in t or "machine learning" in t:
        return "ML Engineer"
    if "data engineer" in t:
        return "Data Engineer"
    if "data analyst" in t or "analytics engineer" in t:
        return "Data Analyst"
    if "product manager" in t or " pm " in t:
        return "Product Manager"
    if "ai engineer" in t or "applied ai" in t or "llm" in t or "genai" in t:
        return "AI Engineer"
    if "research engineer" in t or "research scientist" in t:
        return "ML Engineer"
    if "backend" in t or "back-end" in t or "back end" in t:
        return "Backend Engineer"
    if "devops" in t or "sre" in t or "platform engineer" in t or "infrastructure" in t:
        return "DevOps Engineer"
    if "full stack" in t or "fullstack" in t or "full-stack" in t:
        return "Full Stack Engineer"
    if "engineer" in t or "developer" in t:
        return "Software Engineer"
    return "Other"


def _seniority_hint(title: str) -> str:
    t = title.lower()
    if "principal" in t or "staff" in t:
        return "principal"
    if "lead" in t or "manager" in t or "head of" in t or "director" in t:
        return "lead"
    if "senior" in t or " sr." in t or " sr " in t:
        return "senior"
    if "junior" in t or " jr." in t or "associate" in t or "entry" in t or "intern" in t:
        return "junior"
    return "mid"


_HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; JobIntelBot/1.0; +https://example.com/bot)",
    "Accept": "application/json",
    "Accept-Encoding": "gzip, deflate",
}


# ── Adapter: Greenhouse ───────────────────────────────────────────────────────
# Docs: https://developers.greenhouse.io/job-board.html
# Endpoint: https://boards-api.greenhouse.io/v1/boards/{slug}/jobs?content=true

def scrape_greenhouse(slug: str, company_name: str) -> list[RawJobPosting]:
    url = f"https://boards-api.greenhouse.io/v1/boards/{slug}/jobs?content=true"
    try:
        with httpx.Client(headers=_HEADERS, timeout=30, follow_redirects=True) as client:
            resp = client.get(url)
            if resp.status_code == 404:
                logger.debug("Greenhouse 404", extra={"slug": slug})
                return []
            resp.raise_for_status()
            data = resp.json()
    except Exception as e:
        logger.warning("Greenhouse fetch failed", extra={"slug": slug, "error": str(e)})
        return []

    postings: list[RawJobPosting] = []
    for job in data.get("jobs", []):
        try:
            location = ""
            if isinstance(job.get("location"), dict):
                location = job["location"].get("name", "") or ""

            # Greenhouse `content` is HTML — clean it
            description = _clean_html(job.get("content", "") or "")
            if len(description) < 80:
                continue

            title = job.get("title", "") or ""
            posting = RawJobPosting(
                job_id=f"gh-{slug}-{job.get('id', uuid.uuid4())}",
                title=title,
                company_name=company_name,
                location=location,
                description=description,
                posted_date=job.get("updated_at", "") or job.get("created_at", "") or "",
                job_url=job.get("absolute_url", "") or "",
                employment_type="",
                seniority_level=_seniority_hint(title),
                category=_categorize(title),
                source_name="greenhouse",
                company_slug=slug,
                department=", ".join(d.get("name", "") for d in job.get("departments", [])),
            )
            postings.append(posting)
        except Exception as e:
            logger.debug("Skipping Greenhouse job", extra={"error": str(e)})
            continue

    logger.info("Greenhouse scraped", extra={"slug": slug, "count": len(postings)})
    return postings


# ── Adapter: Lever ────────────────────────────────────────────────────────────
# Docs: https://help.lever.co/hc/en-us/articles/360020615792-Posting-Group-API
# Endpoint: https://api.lever.co/v0/postings/{slug}?mode=json

def scrape_lever(slug: str, company_name: str) -> list[RawJobPosting]:
    url = f"https://api.lever.co/v0/postings/{slug}?mode=json"
    try:
        with httpx.Client(headers=_HEADERS, timeout=30, follow_redirects=True) as client:
            resp = client.get(url)
            if resp.status_code == 404:
                return []
            resp.raise_for_status()
            data = resp.json()
    except Exception as e:
        logger.warning("Lever fetch failed", extra={"slug": slug, "error": str(e)})
        return []

    postings: list[RawJobPosting] = []
    for job in data:
        try:
            cats = job.get("categories", {}) or {}
            location = cats.get("location", "") or ""
            department = cats.get("team", "") or cats.get("department", "") or ""
            employment = cats.get("commitment", "") or ""

            description = _clean_html(job.get("descriptionPlain") or job.get("description", "") or "")
            if len(description) < 80:
                continue

            # Lever has structured "lists" of bullets — concat them in
            for section in job.get("lists", []):
                description += " " + _clean_html(section.get("content", ""))

            title = job.get("text", "") or ""
            posting = RawJobPosting(
                job_id=f"lv-{slug}-{job.get('id', uuid.uuid4())}",
                title=title,
                company_name=company_name,
                location=location,
                description=description,
                posted_date=str(job.get("createdAt", "")),
                job_url=job.get("hostedUrl", "") or job.get("applyUrl", "") or "",
                employment_type=employment,
                seniority_level=_seniority_hint(title),
                category=_categorize(title),
                source_name="lever",
                company_slug=slug,
                department=department,
            )
            postings.append(posting)
        except Exception as e:
            logger.debug("Skipping Lever job", extra={"error": str(e)})
            continue

    logger.info("Lever scraped", extra={"slug": slug, "count": len(postings)})
    return postings


# ── Adapter: Ashby ────────────────────────────────────────────────────────────
# Docs: https://developers.ashbyhq.com/reference/posting-api-job-board
# Endpoint: https://api.ashbyhq.com/posting-api/job-board/{slug}

def scrape_ashby(slug: str, company_name: str) -> list[RawJobPosting]:
    url = f"https://api.ashbyhq.com/posting-api/job-board/{slug}?includeCompensation=false"
    try:
        with httpx.Client(headers=_HEADERS, timeout=30, follow_redirects=True) as client:
            resp = client.get(url)
            if resp.status_code == 404:
                return []
            resp.raise_for_status()
            data = resp.json()
    except Exception as e:
        logger.warning("Ashby fetch failed", extra={"slug": slug, "error": str(e)})
        return []

    postings: list[RawJobPosting] = []
    for job in data.get("jobs", []):
        try:
            location = job.get("locationName", "") or ""
            description = _clean_html(job.get("descriptionHtml") or job.get("descriptionPlain", "") or "")
            if len(description) < 80:
                continue

            title = job.get("title", "") or ""
            posting = RawJobPosting(
                job_id=f"as-{slug}-{job.get('id', uuid.uuid4())}",
                title=title,
                company_name=company_name,
                location=location,
                description=description,
                posted_date=job.get("publishedAt", "") or "",
                job_url=job.get("jobUrl", "") or job.get("applyUrl", "") or "",
                employment_type=job.get("employmentType", "") or "",
                seniority_level=_seniority_hint(title),
                category=_categorize(title),
                source_name="ashby",
                company_slug=slug,
                department=job.get("department", "") or job.get("teamName", "") or "",
            )
            postings.append(posting)
        except Exception as e:
            logger.debug("Skipping Ashby job", extra={"error": str(e)})
            continue

    logger.info("Ashby scraped", extra={"slug": slug, "count": len(postings)})
    return postings


# ── Adapter: Workable ─────────────────────────────────────────────────────────
# Public job board: https://apply.workable.com/{slug}/
# JSON: https://apply.workable.com/api/v3/accounts/{slug}

def scrape_workable(slug: str, company_name: str) -> list[RawJobPosting]:
    url = f"https://apply.workable.com/api/v3/accounts/{slug}"
    try:
        with httpx.Client(headers=_HEADERS, timeout=30, follow_redirects=True) as client:
            resp = client.get(url)
            if resp.status_code == 404:
                return []
            resp.raise_for_status()
            data = resp.json()
    except Exception as e:
        logger.warning("Workable fetch failed", extra={"slug": slug, "error": str(e)})
        return []

    postings: list[RawJobPosting] = []
    for job in data.get("results", []):
        try:
            location_obj = job.get("location", {}) or {}
            location = ", ".join(filter(None, [
                location_obj.get("city"), location_obj.get("region"), location_obj.get("country"),
            ]))

            description = _clean_html(job.get("description", "") or "")
            if len(description) < 80:
                continue

            title = job.get("title", "") or ""
            posting = RawJobPosting(
                job_id=f"wk-{slug}-{job.get('shortcode', uuid.uuid4())}",
                title=title,
                company_name=company_name,
                location=location,
                description=description,
                posted_date=job.get("published", "") or "",
                job_url=job.get("url", "") or "",
                employment_type=job.get("employment_type", "") or "",
                seniority_level=_seniority_hint(title),
                category=_categorize(title),
                source_name="workable",
                company_slug=slug,
                department=job.get("department", "") or "",
            )
            postings.append(posting)
        except Exception as e:
            logger.debug("Skipping Workable job", extra={"error": str(e)})
            continue

    logger.info("Workable scraped", extra={"slug": slug, "count": len(postings)})
    return postings


# ── Slug discovery via SERP (the "triangulation" piece) ───────────────────────

_ATS_DOMAINS = {
    "boards.greenhouse.io": "greenhouse",
    "boards-api.greenhouse.io": "greenhouse",
    "jobs.lever.co": "lever",
    "api.lever.co": "lever",
    "jobs.ashbyhq.com": "ashby",
    "ashbyhq.com": "ashby",
    "apply.workable.com": "workable",
}

_SLUG_FROM_URL = {
    "greenhouse": re.compile(r"greenhouse\.io/([a-zA-Z0-9_\-]+)"),
    "lever": re.compile(r"lever\.co/([a-zA-Z0-9_\-]+)"),
    "ashby": re.compile(r"ashbyhq\.com/([a-zA-Z0-9_\-]+)"),
    "workable": re.compile(r"workable\.com/([a-zA-Z0-9_\-]+)"),
}


def _candidate_slugs(company_name: str) -> list[str]:
    """
    Generate plausible ATS slugs from a company name.
    "Hugging Face" → ["huggingface", "hugging-face", "hugging_face", "huggingfaceinc"]
    """
    base = company_name.lower().strip()
    no_space = re.sub(r"\s+", "", base)
    dash = re.sub(r"\s+", "-", base)
    underscore = re.sub(r"\s+", "_", base)
    no_punct = re.sub(r"[^a-z0-9]", "", base)

    candidates = [no_space, dash, underscore, no_punct]
    # Plus common suffixes
    candidates += [f"{c}inc" for c in {no_space, no_punct} if c]
    candidates += [f"{c}ai" for c in {no_space, no_punct} if c]

    # Dedup preserving order
    seen, out = set(), []
    for c in candidates:
        if c and c not in seen:
            seen.add(c)
            out.append(c)
    return out


_PROBE_ENDPOINTS = {
    "greenhouse": "https://boards-api.greenhouse.io/v1/boards/{slug}/jobs",
    "lever": "https://api.lever.co/v0/postings/{slug}?mode=json",
    "ashby": "https://api.ashbyhq.com/posting-api/job-board/{slug}",
    "workable": "https://apply.workable.com/api/v3/accounts/{slug}",
}


def discover_ats(company_name: str) -> Optional[tuple[str, str]]:
    """
    Find which ATS a company uses by probing endpoints directly.

    This is more reliable than SERP — we just hit each ATS API with
    plausible slugs derived from the company name. The first 200-OK
    response tells us the answer.

    Returns (ats_provider, slug) or None.
    """
    candidates = _candidate_slugs(company_name)

    with httpx.Client(headers=_HEADERS, timeout=8, follow_redirects=True) as client:
        for ats, url_template in _PROBE_ENDPOINTS.items():
            for slug in candidates:
                url = url_template.format(slug=slug)
                try:
                    resp = client.get(url)
                    if resp.status_code == 200:
                        # Confirm there's actually job data, not an error JSON
                        try:
                            data = resp.json()
                            has_jobs = (
                                (isinstance(data, dict) and data.get("jobs"))
                                or (isinstance(data, list) and data)
                                or (isinstance(data, dict) and data.get("results"))
                            )
                            if has_jobs:
                                logger.info(
                                    "ATS discovered via probe",
                                    extra={"company": company_name, "ats": ats, "slug": slug},
                                )
                                return ats, slug
                        except Exception:
                            continue
                except Exception:
                    continue

    logger.debug("ATS not discovered", extra={"company": company_name})
    return None


# ── Persisted slug cache ──────────────────────────────────────────────────────

_SLUG_CACHE_FILE = settings.ontology_path / "ats_companies.json"


def _load_slug_cache() -> dict[str, dict[str, str]]:
    if not _SLUG_CACHE_FILE.exists():
        return {"greenhouse": {}, "lever": {}, "ashby": {}, "workable": {}}
    data = json.loads(_SLUG_CACHE_FILE.read_text())
    # Strip out the _comment key
    return {k: v for k, v in data.items() if not k.startswith("_")}


def _save_slug_cache(cache: dict[str, dict[str, str]]) -> None:
    payload = {"_comment": "Auto-updated by ats_scraper. Manually edit to add/correct mappings."}
    payload.update(cache)
    _SLUG_CACHE_FILE.write_text(json.dumps(payload, indent=2))


# ── Main orchestrator ─────────────────────────────────────────────────────────

_ADAPTERS: dict[str, Callable[[str, str], list[RawJobPosting]]] = {
    "greenhouse": scrape_greenhouse,
    "lever": scrape_lever,
    "ashby": scrape_ashby,
    "workable": scrape_workable,
}


def scrape_all_ats(
    output_path: Path | None = None,
    delay_between: tuple[float, float] = (0.5, 1.5),
) -> dict:
    """
    Walk the curated company→ATS map and scrape each company's jobs.
    Appends to data/raw/jobs_raw.jsonl, deduping by job_id.

    Returns stats dict: per-ATS counts + totals.
    """
    import random

    out = output_path or settings.raw_data_path
    out.parent.mkdir(parents=True, exist_ok=True)

    cache = _load_slug_cache()
    seen_ids: set[str] = set()

    # Read existing IDs to skip duplicates
    if out.exists():
        with out.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    seen_ids.add(json.loads(line).get("job_id", ""))
                except json.JSONDecodeError:
                    continue
        logger.info("Resuming with existing records", extra={"existing": len(seen_ids)})

    stats: dict[str, int] = {ats: 0 for ats in _ADAPTERS}
    stats.update({"total": 0, "errors": 0, "companies_attempted": 0, "companies_succeeded": 0})

    with out.open("a", encoding="utf-8") as fout:
        for ats, companies in cache.items():
            adapter = _ADAPTERS.get(ats)
            if not adapter:
                continue

            for company_name, slug in companies.items():
                stats["companies_attempted"] += 1
                try:
                    postings = adapter(slug, company_name)
                    if postings:
                        stats["companies_succeeded"] += 1

                    for p in postings:
                        if p.job_id in seen_ids:
                            continue
                        seen_ids.add(p.job_id)
                        fout.write(json.dumps(asdict(p), ensure_ascii=False) + "\n")
                        fout.flush()
                        stats[ats] += 1
                        stats["total"] += 1
                except Exception as e:
                    logger.error(
                        "ATS scrape error",
                        extra={"ats": ats, "company": company_name, "error": str(e)},
                    )
                    stats["errors"] += 1

                time.sleep(random.uniform(*delay_between))

    logger.info("ATS scrape complete", extra=stats)
    return stats


def add_company(company_name: str) -> Optional[tuple[str, str]]:
    """
    Add a new company to the slug cache via SERP discovery.
    Returns (ats, slug) on success, None on failure.
    """
    discovered = discover_ats(company_name)
    if not discovered:
        return None

    ats, slug = discovered
    cache = _load_slug_cache()
    cache.setdefault(ats, {})
    cache[ats][company_name] = slug
    _save_slug_cache(cache)
    return discovered


if __name__ == "__main__":
    result = scrape_all_ats()
    print(json.dumps(result, indent=2))
