"""
LinkedIn job posting scraper using undetected-chromedriver.

Key design decisions:
- undetected-chromedriver patches CDP fingerprints so LinkedIn can't detect automation
- Gaussian delays mimic human reading time better than uniform random
- Checkpoint every 500 records so a crash doesn't lose all progress
- Session rotation every 100 requests to avoid long-session detection
- Exponential backoff on 429 / bot detection pages
"""
from __future__ import annotations

import json
import math
import random
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Iterator, Optional

import undetected_chromedriver as uc
from selenium.common.exceptions import (
    NoSuchElementException,
    StaleElementReferenceException,
    TimeoutException,
    WebDriverException,
)
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait

from config import get_settings, setup_logging

logger = setup_logging("scraper")
settings = get_settings()

# ── Constants ─────────────────────────────────────────────────────────────────

JOB_CATEGORIES = [
    "Data Scientist",
    "ML Engineer",
    "Data Engineer",
    "Software Engineer",
    "Product Manager",
    "Data Analyst",
    "AI Engineer",
    "Backend Engineer",
    "DevOps Engineer",
    "Full Stack Engineer",
]

TARGET_PER_CATEGORY = 5_000  # 10 categories × 5000 = 50,000 total

USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:123.0) Gecko/20100101 Firefox/123.0",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_3) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.2 Safari/605.1.15",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/121.0.0.0 Safari/537.36 Edg/121.0.0.0",
    "Mozilla/5.0 (X11; Ubuntu; Linux x86_64; rv:122.0) Gecko/20100101 Firefox/122.0",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 11.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
    "Mozilla/5.0 (iPhone; CPU iPhone OS 17_3 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 Mobile/15E148 Safari/604.1",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/119.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 13_6) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/16.6 Safari/605.1.15",
    "Mozilla/5.0 (X11; Linux x86_64; rv:121.0) Gecko/20100101 Firefox/121.0",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/118.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_14_6) AppleWebKit/537.36 Chrome/122.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; WOW64) AppleWebKit/537.36 Chrome/116.0.0.0 Safari/537.36",
    "Mozilla/5.0 (X11; CrOS x86_64 14541.0.0) AppleWebKit/537.36 Chrome/122.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Linux; Android 13; Pixel 7) AppleWebKit/537.36 Chrome/122.0.0.0 Mobile Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/115.0.0.0 Safari/537.36 OPR/101.0.0.0",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/122.0.0.0 Safari/537.36 Vivaldi/6.6",
]

LINKEDIN_SEARCH_URL = (
    "https://www.linkedin.com/jobs/search/?keywords={query}&location=United+States"
    "&f_TPR=r604800&sortBy=DD"
)

# ── Data model ────────────────────────────────────────────────────────────────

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
    scraped_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    raw_html: str = ""


# ── Checkpoint helpers ────────────────────────────────────────────────────────

def _checkpoint_path() -> Path:
    return settings.raw_data_path.parent / ".scraper_checkpoint.json"


def _load_checkpoint() -> dict:
    cp = _checkpoint_path()
    if cp.exists():
        try:
            return json.loads(cp.read_text())
        except json.JSONDecodeError:
            logger.warning("Corrupt checkpoint file — starting fresh")
    return {"scraped_ids": [], "category_counts": {}}


def _save_checkpoint(scraped_ids: set[str], category_counts: dict[str, int]) -> None:
    cp = _checkpoint_path()
    cp.write_text(
        json.dumps(
            {"scraped_ids": list(scraped_ids), "category_counts": category_counts},
            indent=2,
        )
    )
    logger.info("Checkpoint saved", extra={"total": len(scraped_ids)})


# ── Human-like interaction helpers ───────────────────────────────────────────

def _gaussian_sleep(mean: float = 3.0, sigma: float = 0.7) -> None:
    """
    Sleep for a gaussian-distributed duration.
    Flat uniform delays are easy for bot-detectors to fingerprint;
    gaussian mimics the variance in human reading/scrolling speed.
    """
    delay = max(0.5, random.gauss(mean, sigma))
    time.sleep(delay)


def _random_scroll(driver: uc.Chrome) -> None:
    """Scroll in multiple random increments to simulate reading."""
    total = random.randint(3, 7)
    for _ in range(total):
        scroll_by = random.randint(200, 600)
        driver.execute_script(f"window.scrollBy(0, {scroll_by});")
        time.sleep(random.uniform(0.2, 0.8))


def _human_type(element: object, text: str) -> None:
    """Type with slight delays between keystrokes."""
    for char in text:
        element.send_keys(char)  # type: ignore[attr-defined]
        time.sleep(random.uniform(0.05, 0.2))


# ── Driver factory ────────────────────────────────────────────────────────────

def _build_driver(user_agent: Optional[str] = None) -> uc.Chrome:
    """
    Create a fresh undetected Chrome instance.
    headless=False is intentional for LinkedIn — headless Chrome has distinct
    fingerprints that modern bot-detectors catch.
    """
    options = uc.ChromeOptions()
    ua = user_agent or random.choice(USER_AGENTS)
    options.add_argument(f"--user-agent={ua}")
    options.add_argument("--disable-blink-features=AutomationControlled")
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    options.add_argument("--disable-extensions")
    options.add_argument("--window-size=1366,768")
    options.add_argument("--lang=en-US")
    options.add_argument("--disable-gpu")

    driver = uc.Chrome(options=options, use_subprocess=True)
    driver.set_page_load_timeout(30)
    driver.implicitly_wait(5)
    return driver


# ── LinkedIn-specific extraction ──────────────────────────────────────────────

def _safe_text(driver: uc.Chrome, css_selector: str, default: str = "") -> str:
    """Extract text from a CSS selector without raising on missing elements."""
    try:
        el = driver.find_element(By.CSS_SELECTOR, css_selector)
        return el.text.strip()
    except (NoSuchElementException, StaleElementReferenceException):
        return default


def _extract_job_id_from_url(url: str) -> str:
    m = re.search(r"/jobs/view/(\d+)", url)
    return m.group(1) if m else url.split("?")[0].split("/")[-1]


def _parse_job_card(driver: uc.Chrome, card_element: object, category: str) -> Optional[RawJobPosting]:
    """
    Click a job card and scrape the detail panel.
    Returns None on any extraction failure — caller handles retries.
    """
    try:
        card_element.click()  # type: ignore[attr-defined]
        WebDriverWait(driver, 10).until(
            EC.presence_of_element_located((By.CSS_SELECTOR, ".job-view-layout"))
        )
        _gaussian_sleep(1.5, 0.4)

        url = driver.current_url
        job_id = _extract_job_id_from_url(url)

        title = _safe_text(driver, ".job-details-jobs-unified-top-card__job-title")
        company = _safe_text(driver, ".job-details-jobs-unified-top-card__company-name")
        location = _safe_text(driver, ".job-details-jobs-unified-top-card__bullet")
        description = _safe_text(driver, ".jobs-description__content")
        posted_date = _safe_text(driver, ".job-details-jobs-unified-top-card__posted-date")

        metadata = _safe_text(
            driver,
            ".job-details-jobs-unified-top-card__job-insight",
        )
        employment_type = ""
        seniority_level = ""
        for line in metadata.split("\n"):
            line = line.strip()
            if any(t in line.lower() for t in ["full-time", "part-time", "contract", "internship"]):
                employment_type = line
            if any(s in line.lower() for s in ["entry", "associate", "mid", "senior", "director", "executive"]):
                seniority_level = line

        if not title or not description:
            logger.debug("Skipping card — missing title or description", extra={"url": url})
            return None

        return RawJobPosting(
            job_id=job_id,
            title=title,
            company_name=company,
            location=location,
            description=description,
            posted_date=posted_date,
            job_url=url,
            employment_type=employment_type,
            seniority_level=seniority_level,
            category=category,
        )

    except (TimeoutException, WebDriverException, StaleElementReferenceException) as e:
        logger.warning("Card parse failed", extra={"error": str(e)})
        return None


def _is_bot_detected(driver: uc.Chrome) -> bool:
    """Heuristic check for LinkedIn's CAPTCHA / auth-wall pages."""
    title = driver.title.lower()
    url = driver.current_url.lower()
    return (
        "security verification" in title
        or "captcha" in title
        or "authwall" in url
        or "checkpoint" in url
    )


# ── Main scraping loop ────────────────────────────────────────────────────────

class LinkedInScraper:
    def __init__(self) -> None:
        self.settings = settings
        self.output_path = settings.raw_data_path
        self.checkpoint = _load_checkpoint()
        self.scraped_ids: set[str] = set(self.checkpoint.get("scraped_ids", []))
        self.category_counts: dict[str, int] = self.checkpoint.get("category_counts", {})
        self.request_count = 0
        self.driver: Optional[uc.Chrome] = None

    def _init_driver(self) -> None:
        if self.driver:
            try:
                self.driver.quit()
            except Exception:
                pass
        self.driver = _build_driver()
        logger.info("Driver (re)initialised")

    def _ensure_driver(self) -> uc.Chrome:
        if self.driver is None:
            self._init_driver()
        return self.driver  # type: ignore[return-value]

    def _rotate_session_if_needed(self) -> None:
        """Rotate to a fresh browser session every N requests."""
        if self.request_count > 0 and self.request_count % settings.scraper_session_rotation_interval == 0:
            logger.info("Rotating session", extra={"request_count": self.request_count})
            self._init_driver()
            _gaussian_sleep(5.0, 1.0)  # longer pause after rotation

    def _fetch_with_backoff(self, url: str) -> bool:
        """
        Load a URL with exponential backoff on failure.
        Returns True if page loaded successfully.
        """
        driver = self._ensure_driver()
        for attempt in range(settings.scraper_max_retries):
            try:
                driver.get(url)
                self.request_count += 1
                if _is_bot_detected(driver):
                    wait = 2 ** attempt * 30
                    logger.warning("Bot detection — backing off", extra={"wait_s": wait})
                    time.sleep(wait)
                    self._init_driver()
                    continue
                return True
            except (TimeoutException, WebDriverException) as e:
                wait = 2 ** attempt
                logger.warning(
                    "Page load failed",
                    extra={"attempt": attempt, "wait_s": wait, "error": str(e)},
                )
                time.sleep(wait)
        return False

    def _scrape_category(self, category: str) -> Iterator[RawJobPosting]:
        """Scrape all jobs for one category, yielding each posting."""
        target = TARGET_PER_CATEGORY
        collected = self.category_counts.get(category, 0)
        page = 0

        while collected < target:
            url = LINKEDIN_SEARCH_URL.format(query=category.replace(" ", "+")) + f"&start={page * 25}"
            if not self._fetch_with_backoff(url):
                logger.error("Failed to load search page", extra={"category": category, "page": page})
                break

            _random_scroll(self._ensure_driver())
            _gaussian_sleep(settings.scraper_min_delay, 0.7)

            try:
                cards = WebDriverWait(self._ensure_driver(), 15).until(
                    EC.presence_of_all_elements_located(
                        (By.CSS_SELECTOR, ".job-card-container")
                    )
                )
            except TimeoutException:
                logger.warning("No job cards found", extra={"category": category, "page": page})
                break

            for card in cards:
                if collected >= target:
                    break

                try:
                    job_id_attr = card.get_attribute("data-job-id") or ""
                    if job_id_attr in self.scraped_ids:
                        continue

                    self._rotate_session_if_needed()
                    posting = _parse_job_card(self._ensure_driver(), card, category)
                    if posting is None:
                        continue

                    if posting.job_id in self.scraped_ids:
                        continue

                    self.scraped_ids.add(posting.job_id)
                    self.category_counts[category] = self.category_counts.get(category, 0) + 1
                    collected += 1
                    yield posting

                    _gaussian_sleep(
                        (settings.scraper_min_delay + settings.scraper_max_delay) / 2,
                        0.8,
                    )

                except StaleElementReferenceException:
                    logger.debug("Stale card element — skipping")
                    continue

            page += 1
            if page > 200:  # safety limit per category
                break

    def run(self) -> None:
        """
        Main entry point.
        Resumes from checkpoint if one exists — safe to Ctrl+C and restart.
        """
        logger.info("Scraper starting", extra={"already_scraped": len(self.scraped_ids)})
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            self._init_driver()
            total_written = 0

            with self.output_path.open("a", encoding="utf-8") as fout:
                for category in JOB_CATEGORIES:
                    already = self.category_counts.get(category, 0)
                    if already >= TARGET_PER_CATEGORY:
                        logger.info("Category done — skipping", extra={"category": category})
                        continue

                    logger.info("Scraping category", extra={"category": category, "already": already})

                    for posting in self._scrape_category(category):
                        line = json.dumps(asdict(posting), ensure_ascii=False)
                        fout.write(line + "\n")
                        fout.flush()
                        total_written += 1

                        if total_written % settings.scraper_checkpoint_interval == 0:
                            _save_checkpoint(self.scraped_ids, self.category_counts)
                            logger.info(
                                "Progress checkpoint",
                                extra={"total_written": total_written},
                            )

            _save_checkpoint(self.scraped_ids, self.category_counts)
            logger.info("Scraping complete", extra={"total_written": total_written})

        except KeyboardInterrupt:
            logger.info("Scraping interrupted by user — checkpoint saved")
            _save_checkpoint(self.scraped_ids, self.category_counts)

        except Exception as e:
            logger.error("Unexpected scraper error", extra={"error": str(e)}, exc_info=True)
            _save_checkpoint(self.scraped_ids, self.category_counts)
            raise

        finally:
            if self.driver:
                try:
                    self.driver.quit()
                except Exception:
                    pass


if __name__ == "__main__":
    LinkedInScraper().run()
