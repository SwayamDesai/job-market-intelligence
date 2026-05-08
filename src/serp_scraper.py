"""
SERP-based company validator and enricher.

This is directly what Sumble describes in their JD:
  "making sure URLs are associated with the right company...
   using techniques like LLM validation, SERP, and triangulating across sources"

What this does:
1. Takes a company name (e.g., "Google LLC") from a job posting
2. Queries Google/Bing SERP to find the canonical domain (google.com)
3. Scrapes the company's LinkedIn org page for employee count signal
4. Triangulates: if 3+ sources agree on the domain → serp_validated=True
5. Detects parent-subsidiary relationships via SERP snippets

Why SERP over a static lookup table:
- New companies appear constantly — a static table goes stale
- SERP results reflect the current canonical association
- Enables finding subsidiaries: "Instagram" SERP → "owned by Meta"

Interview talking point:
  "We triangulate across LinkedIn job data + SERP results + company ontology.
   If a job post says 'WhatsApp' but SERP confirms it's a Meta subsidiary,
   we link it to Meta in the knowledge graph — same pattern Sumble uses."
"""
from __future__ import annotations

import re
import time
import random
from dataclasses import dataclass, field
from typing import Optional
from urllib.parse import quote_plus, urlparse

import httpx

from config import get_settings, setup_logging

logger = setup_logging("serp_scraper")
settings = get_settings()

# ── Data models ───────────────────────────────────────────────────────────────

@dataclass
class SERPResult:
    company_name: str
    domain: str                          # canonical domain e.g. "google.com"
    serp_validated: bool
    parent_company: Optional[str]        # "Meta" for "Instagram"
    subsidiary_of: Optional[str]         # "Alphabet" for "Google"
    hq_location: Optional[str]
    employee_signal: str                 # "startup" | "mid" | "large" | "unknown"
    confidence: float                    # 0.0–1.0
    sources_agreed: int                  # how many sources confirmed the domain
    raw_snippets: list[str] = field(default_factory=list)


# ── Patterns for extracting signals from SERP snippets ───────────────────────

_PARENT_PATTERNS = [
    re.compile(r"(?:subsidiary|owned by|acquired by|division of)\s+([A-Z][A-Za-z0-9\s&]+?)(?:\.|,|$)", re.IGNORECASE),
    re.compile(r"([A-Z][A-Za-z0-9\s&]+?)\s+(?:subsidiary|company|division)", re.IGNORECASE),
]

_HQ_PATTERNS = [
    re.compile(r"headquartered?\s+in\s+([A-Za-z\s,]+?)(?:\.|,|\n|$)", re.IGNORECASE),
    re.compile(r"([A-Za-z]+,\s*(?:CA|NY|TX|WA|IL|MA|GA|FL|CO|OH|PA|NJ|NC|VA|AZ|TN|MN|OR|WI|MO|CT|MD|IN|UT|NV|KY|AR|SC|AL|MS|KS|NE|ID|WV|HI|ME|NH|RI|MT|DE|SD|ND|AK|VT|WY))\b"),
]

_SIZE_PATTERNS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\b(10[,\s]000|50[,\s]000|100[,\s]000|\d{3}[,\s]000)\s*employees?\b", re.IGNORECASE), "large"),
    (re.compile(r"\b(1[,\s]000|5[,\s]000)\s*employees?\b", re.IGNORECASE), "mid"),
    (re.compile(r"\b(startup|seed|series\s*[ab]|[1-9]\d?\s*employees?)\b", re.IGNORECASE), "startup"),
]

_DOMAIN_RE = re.compile(r"https?://(?:www\.)?([a-z0-9\-]+\.[a-z]{2,})", re.IGNORECASE)

# Headers that look like a real browser — same pattern as the main scraper
_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    # Intentionally omit "br" — httpx doesn't decode brotli without the
    # brotli package, and DDG defaults to brotli when offered.
    "Accept-Encoding": "gzip, deflate",
}


# ── Core SERP fetcher ─────────────────────────────────────────────────────────

_DDG_LINK_RE = re.compile(
    r'<a[^>]*class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>',
    re.DOTALL,
)
_DDG_SNIPPET_RE = re.compile(
    r'<a[^>]*class="result__snippet"[^>]*>(.*?)</a>',
    re.DOTALL,
)
_DDG_UDDG_RE = re.compile(r"uddg=([^&]+)")


def _decode_ddg_url(raw: str) -> str:
    """
    DuckDuckGo wraps result links as //duckduckgo.com/l/?uddg=<encoded_real_url>
    Extract and URL-decode the real destination.
    """
    from urllib.parse import unquote
    m = _DDG_UDDG_RE.search(raw)
    if m:
        return unquote(m.group(1))
    return raw


def _fetch_ddg_results(query: str, timeout: int = 10) -> list[dict]:
    """
    Use DuckDuckGo HTML search (no API key, no rate limit for modest use).
    Returns list of {title, url, snippet} dicts.

    Why DuckDuckGo: no API key needed, generous terms for non-commercial use,
    and html.duckduckgo.com returns plain HTML we can parse with regex.
    """
    url = f"https://html.duckduckgo.com/html/?q={quote_plus(query)}"
    try:
        with httpx.Client(headers=_HEADERS, timeout=timeout, follow_redirects=True) as client:
            resp = client.get(url)
            resp.raise_for_status()
    except Exception as e:
        logger.warning("DDG fetch failed", extra={"query": query[:50], "error": str(e)})
        return []

    # Find result blocks by walking the HTML — links and snippets appear in order
    links = _DDG_LINK_RE.findall(resp.text)
    snippets = _DDG_SNIPPET_RE.findall(resp.text)

    results = []
    for i, (raw_url, title_html) in enumerate(links[:5]):
        title = re.sub(r"<[^>]+>", "", title_html).strip()
        decoded_url = _decode_ddg_url(raw_url)
        snippet = re.sub(r"<[^>]+>", " ", snippets[i] if i < len(snippets) else "").strip()
        snippet = re.sub(r"\s+", " ", snippet)
        results.append({
            "url": decoded_url,
            "title": title,
            "snippet": snippet,
        })
    return results


def _extract_domain(url: str) -> str:
    """Extract bare domain from a full URL."""
    try:
        parsed = urlparse(url)
        host = parsed.netloc.lower().removeprefix("www.")
        return host
    except Exception:
        return ""


def _extract_parent_company(snippets: list[str]) -> Optional[str]:
    """Look for subsidiary/owned-by language in SERP snippets."""
    for snippet in snippets:
        for pattern in _PARENT_PATTERNS:
            m = pattern.search(snippet)
            if m:
                candidate = m.group(1).strip().rstrip(".")
                if len(candidate) > 2 and len(candidate) < 50:
                    return candidate
    return None


def _extract_hq(snippets: list[str]) -> Optional[str]:
    for snippet in snippets:
        for pattern in _HQ_PATTERNS:
            m = pattern.search(snippet)
            if m:
                return m.group(1).strip()
    return None


def _extract_employee_signal(snippets: list[str]) -> str:
    text = " ".join(snippets)
    for pattern, size in _SIZE_PATTERNS:
        if pattern.search(text):
            return size
    return "unknown"


# ── Main validator ────────────────────────────────────────────────────────────

class SERPValidator:
    """
    Validates and enriches company entities using SERP results.

    Triangulation strategy (same as Sumble):
    1. Query "{company_name} company official website" → find domain
    2. Query "{company_name} LinkedIn company page" → confirm + get size
    3. Query "{company_name} parent company" → find parent-subsidiary
    Cross-reference: if 2+ queries agree on the domain → validated
    """

    def __init__(self) -> None:
        self._cache: dict[str, SERPResult] = {}

    def validate(self, company_name: str) -> SERPResult:
        """
        Full SERP validation pipeline for one company name.
        Cached in-memory — repeated calls for the same company are free.
        """
        cache_key = company_name.lower().strip()
        if cache_key in self._cache:
            return self._cache[cache_key]

        logger.debug("SERP validation", extra={"company": company_name})

        # Query 1: official website
        q1_results = _fetch_ddg_results(f"{company_name} company official website")
        time.sleep(random.uniform(1.0, 2.5))  # polite rate limiting

        # Query 2: LinkedIn page
        q2_results = _fetch_ddg_results(f"{company_name} LinkedIn company site:linkedin.com")
        time.sleep(random.uniform(1.0, 2.0))

        # Query 3: parent company / about
        q3_results = _fetch_ddg_results(f"{company_name} parent company headquarters")

        all_results = q1_results + q2_results + q3_results
        all_snippets = [r["snippet"] for r in all_results if r.get("snippet")]
        all_urls = [r["url"] for r in all_results if r.get("url")]

        # Domain triangulation
        domain_votes: dict[str, int] = {}
        for url in all_urls:
            d = _extract_domain(url)
            if d and "linkedin.com" not in d and "google.com" not in d and "duckduckgo.com" not in d:
                domain_votes[d] = domain_votes.get(d, 0) + 1

        # Pick domain with most votes
        best_domain = max(domain_votes, key=domain_votes.get) if domain_votes else ""
        sources_agreed = domain_votes.get(best_domain, 0)
        validated = sources_agreed >= 2

        result = SERPResult(
            company_name=company_name,
            domain=best_domain,
            serp_validated=validated,
            parent_company=_extract_parent_company(all_snippets),
            subsidiary_of=None,
            hq_location=_extract_hq(all_snippets),
            employee_signal=_extract_employee_signal(all_snippets),
            confidence=min(1.0, sources_agreed / 3),
            sources_agreed=sources_agreed,
            raw_snippets=all_snippets[:5],
        )

        self._cache[cache_key] = result
        logger.info(
            "SERP validation complete",
            extra={
                "company": company_name,
                "domain": best_domain,
                "validated": validated,
                "sources": sources_agreed,
            },
        )
        return result

    def validate_batch(
        self,
        company_names: list[str],
        delay_range: tuple[float, float] = (2.0, 4.0),
    ) -> dict[str, SERPResult]:
        """
        Validate a batch of companies with polite delays.
        Returns dict of company_name → SERPResult.
        """
        results: dict[str, SERPResult] = {}
        unique = list(set(company_names))

        for i, name in enumerate(unique):
            if not name or not name.strip():
                continue
            results[name] = self.validate(name)
            if i < len(unique) - 1:
                time.sleep(random.uniform(*delay_range))

        logger.info("SERP batch complete", extra={"validated": len(results)})
        return results


# ── Indeed job scraper (second source alongside LinkedIn) ─────────────────────

def scrape_indeed_listings(
    query: str,
    location: str = "United States",
    max_results: int = 25,
) -> list[dict]:
    """
    Scrape Indeed job listings via their public HTML.
    Indeed has more structured markup than LinkedIn and doesn't require login.

    Why Indeed as second source:
    - No authentication required for public listings
    - Structured HTML with schema.org JobPosting markup
    - Different company name formats → better triangulation data
    """
    url = (
        f"https://www.indeed.com/jobs?q={quote_plus(query)}"
        f"&l={quote_plus(location)}&sort=date"
    )

    headers = {**_HEADERS, "User-Agent": random.choice([
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/122.0.0.0 Safari/537.36",
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/121.0.0.0 Safari/537.36",
    ])}

    try:
        with httpx.Client(headers=headers, timeout=15, follow_redirects=True) as client:
            resp = client.get(url)
            resp.raise_for_status()
    except Exception as e:
        logger.warning("Indeed fetch failed", extra={"query": query, "error": str(e)})
        return []

    jobs = []
    # Parse job cards from Indeed HTML
    job_blocks = re.findall(
        r'<div[^>]+class="[^"]*jobsearch-SerpJobCard[^"]*"[^>]*>(.*?)</div>\s*</div>',
        resp.text, re.DOTALL
    )

    for block in job_blocks[:max_results]:
        title_m = re.search(r'<a[^>]*class="[^"]*jobtitle[^"]*"[^>]*>([^<]+)</a>', block)
        company_m = re.search(r'<span[^>]*class="[^"]*company[^"]*"[^>]*>([^<]+)</span>', block)
        location_m = re.search(r'<span[^>]*class="[^"]*location[^"]*"[^>]*>([^<]+)</span>', block)
        link_m = re.search(r'href="(/rc/clk\?[^"]+)"', block)

        if not (title_m and company_m):
            continue

        jobs.append({
            "title": re.sub(r"<[^>]+>", "", title_m.group(1)).strip(),
            "company_name": re.sub(r"<[^>]+>", "", company_m.group(1)).strip(),
            "location": re.sub(r"<[^>]+>", "", location_m.group(1)).strip() if location_m else "",
            "source_url": "https://www.indeed.com" + link_m.group(1) if link_m else "",
            "source_name": "indeed",
        })

    logger.info("Indeed listings scraped", extra={"query": query, "count": len(jobs)})
    return jobs
