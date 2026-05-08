"""
Rule-based labeler using spaCy + regex.

Purpose: auto-label scraped job postings to generate training data for LLM finetuning.
These are "silver labels" — not perfect, but good enough to train on.

Design:
- All regex patterns are compiled once at module load (big perf win)
- Tech ontology loaded from JSON — single source of truth shared with normalizer
- Seniority uses a priority hierarchy: title wins over description
- Confidence scores let downstream consumers decide how much to trust each label
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import spacy

from config import get_settings, setup_logging

logger = setup_logging("labeler")
settings = get_settings()

# ── Load spaCy model (downloaded once via: python -m spacy download en_core_web_lg) ──

try:
    _nlp = spacy.load("en_core_web_lg")
except OSError:
    logger.warning("en_core_web_lg not found — falling back to en_core_web_sm")
    try:
        _nlp = spacy.load("en_core_web_sm")
    except OSError:
        logger.error("No spaCy model found. Run: python -m spacy download en_core_web_lg")
        _nlp = None  # type: ignore[assignment]


# ── Tech ontology loading ─────────────────────────────────────────────────────

def _load_tech_ontology() -> dict[str, dict[str, str]]:
    """
    Returns a flat dict: alias_lower → {"canonical": ..., "category": ...}
    Built once at import time — O(1) lookups everywhere else.
    """
    path = settings.ontology_path / "tech_list.json"
    if not path.exists():
        logger.warning("tech_list.json not found — tech extraction will be empty")
        return {}

    raw: dict[str, dict[str, list[str]]] = json.loads(path.read_text())
    lookup: dict[str, dict[str, str]] = {}

    for category, techs in raw.items():
        for canonical, aliases in techs.items():
            for alias in aliases:
                lookup[alias.lower()] = {"canonical": canonical, "category": category}
            # canonical name itself should also match
            lookup[canonical.lower()] = {"canonical": canonical, "category": category}

    return lookup


_TECH_LOOKUP: dict[str, dict[str, str]] = _load_tech_ontology()

# Build combined regex: one pass over the text for all tech patterns.
# Word-boundary matching prevents "R" from matching inside "JavaScript".
_TECH_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in sorted(_TECH_LOOKUP, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)

# ── Seniority patterns ────────────────────────────────────────────────────────

_SENIORITY_TITLE_RULES: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\b(principal|staff)\b", re.IGNORECASE), "principal"),
    (re.compile(r"\b(lead|manager|head of|director)\b", re.IGNORECASE), "lead"),
    (re.compile(r"\b(senior|sr\.?)\b", re.IGNORECASE), "senior"),
    (re.compile(r"\b(junior|jr\.?|entry.?level|associate)\b", re.IGNORECASE), "junior"),
]

_SENIORITY_DESC_RULES: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\b(8|9|10|\d{2})\+?\s*years?\b", re.IGNORECASE), "principal"),
    (re.compile(r"\b(5|6|7)\+?\s*years?\b", re.IGNORECASE), "senior"),
    (re.compile(r"\b(3|4)\+?\s*years?\b", re.IGNORECASE), "mid"),
    (re.compile(r"\b(0|1|2)\+?\s*years?\b", re.IGNORECASE), "junior"),
    (re.compile(r"\bfresh\s*graduate|new\s*grad|no\s*experience\s*required\b", re.IGNORECASE), "junior"),
]

# ── Remote type patterns ──────────────────────────────────────────────────────

_REMOTE_RULES: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\b(fully\s*remote|100%\s*remote|remote.?first|all.?remote|work\s*from\s*home)\b", re.IGNORECASE), "remote"),
    (re.compile(r"\b(hybrid|2\s*days?|3\s*days?|flexible\s*work|part.?remote)\b", re.IGNORECASE), "hybrid"),
    (re.compile(r"\b(on.?site|in.?office|in.?person|on\s*location|required\s*to\s*be\s*in)\b", re.IGNORECASE), "onsite"),
]

# ── Team size signals ─────────────────────────────────────────────────────────

_TEAM_SIZE_RULES: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\b(startup|seed|series\s*[ab]|small\s*team|founding\s*engineer)\b", re.IGNORECASE), "startup"),
    (re.compile(r"\b(mid.?size|growth.?stage|series\s*[cde]|scaleup)\b", re.IGNORECASE), "mid"),
    (re.compile(r"\b(enterprise|fortune\s*500|global\s*company|10[,\s]000|50[,\s]000|100[,\s]000)\b", re.IGNORECASE), "large"),
]

# ── Misc boolean signals ──────────────────────────────────────────────────────

_CLEARANCE_PATTERN = re.compile(
    r"\b(security\s*clearance|top\s*secret|ts/sci|secret\s*clearance|dod\s*clearance)\b",
    re.IGNORECASE,
)
_VISA_PATTERN = re.compile(
    r"\b(visa\s*sponsorship|will\s*sponsor|h.?1b|work\s*authorization\s*sponsored|sponsorship\s*available)\b",
    re.IGNORECASE,
)
_RESPONSIBILITIES_PATTERN = re.compile(
    r"(?:responsibilities|you\s*will|what\s*you.?ll\s*do|your\s*role)[:\s\-]*\n((?:[-•*]\s*.+\n?){1,15})",
    re.IGNORECASE,
)


# ── Data model ────────────────────────────────────────────────────────────────

@dataclass
class LabeledJob:
    company_name: str
    company_name_normalized: str
    tech_stack: list[str] = field(default_factory=list)
    tech_stack_categories: dict[str, str] = field(default_factory=dict)
    seniority: str = "mid"
    seniority_confidence: str = "low"
    remote_type: str = "unknown"
    team_size_signal: str = "unknown"
    key_responsibilities: list[str] = field(default_factory=list)
    requires_clearance: bool = False
    visa_sponsorship: bool = False


# ── Labeling logic ────────────────────────────────────────────────────────────

def extract_tech_stack(text: str) -> tuple[list[str], dict[str, str]]:
    """
    One regex pass over text — returns (canonical_names, {canonical: category}).
    Deduplicates by canonical name so "k8s" and "Kubernetes" count once.
    """
    seen_canonicals: set[str] = set()
    tech_list: list[str] = []
    categories: dict[str, str] = {}

    for match in _TECH_PATTERN.finditer(text):
        alias = match.group(0).lower()
        entry = _TECH_LOOKUP.get(alias)
        if entry and entry["canonical"] not in seen_canonicals:
            seen_canonicals.add(entry["canonical"])
            tech_list.append(entry["canonical"])
            categories[entry["canonical"]] = entry["category"]

    return tech_list, categories


def classify_seniority(title: str, description: str) -> tuple[str, str]:
    """
    Title-based rules take priority over description-based rules.
    Returns (seniority_level, confidence).
    """
    for pattern, level in _SENIORITY_TITLE_RULES:
        if pattern.search(title):
            return level, "high"

    for pattern, level in _SENIORITY_DESC_RULES:
        if pattern.search(description):
            return level, "medium"

    return "mid", "low"


def classify_remote_type(title: str, location: str, description: str) -> str:
    combined = f"{title} {location} {description}"
    for pattern, remote_type in _REMOTE_RULES:
        if pattern.search(combined):
            return remote_type
    return "unknown"


def extract_team_size_signal(description: str) -> str:
    for pattern, size in _TEAM_SIZE_RULES:
        if pattern.search(description):
            return size
    return "unknown"


def extract_responsibilities(description: str) -> list[str]:
    """
    Pull bullet points from the responsibilities section.
    Limits to 8 items to keep training examples concise.
    """
    match = _RESPONSIBILITIES_PATTERN.search(description)
    if not match:
        return []

    bullets = re.findall(r"[-•*]\s*(.+)", match.group(1))
    cleaned = [b.strip()[:200] for b in bullets if len(b.strip()) > 10]
    return cleaned[:8]


def normalize_company_name_simple(raw: str) -> str:
    """
    Quick rule-based normalization — strips legal suffixes.
    Full fuzzy matching happens in the normalizer pipeline.
    """
    suffixes = [
        r",?\s+(LLC|Inc\.?|Corp\.?|Ltd\.?|Co\.?|& Co\.?|Incorporated|Corporation|Limited|Group|Holdings|Holding|GmbH|S\.A\.|PLC)\.?$"
    ]
    result = raw.strip()
    for suffix in suffixes:
        result = re.sub(suffix, "", result, flags=re.IGNORECASE).strip()
    return result


def extract_company_from_description(description: str) -> Optional[str]:
    """Use spaCy NER to find ORG entities in description text."""
    if _nlp is None:
        return None
    doc = _nlp(description[:2000])  # limit to first 2000 chars for speed
    orgs = [ent.text for ent in doc.ents if ent.label_ == "ORG"]
    return orgs[0] if orgs else None


def label_job(
    title: str,
    company_name: str,
    location: str,
    description: str,
) -> LabeledJob:
    """
    Full labeling pipeline for one job posting.
    Composed from individual extractors — each independently testable.
    """
    tech_stack, tech_categories = extract_tech_stack(description + " " + title)
    seniority, seniority_confidence = classify_seniority(title, description)
    remote_type = classify_remote_type(title, location, description)
    team_size = extract_team_size_signal(description)
    responsibilities = extract_responsibilities(description)

    company_normalized = normalize_company_name_simple(company_name)
    if not company_normalized:
        spacy_company = extract_company_from_description(description)
        company_normalized = spacy_company or company_name

    return LabeledJob(
        company_name=company_name,
        company_name_normalized=company_normalized,
        tech_stack=tech_stack,
        tech_stack_categories=tech_categories,
        seniority=seniority,
        seniority_confidence=seniority_confidence,
        remote_type=remote_type,
        team_size_signal=team_size,
        key_responsibilities=responsibilities,
        requires_clearance=bool(_CLEARANCE_PATTERN.search(description)),
        visa_sponsorship=bool(_VISA_PATTERN.search(description)),
    )
