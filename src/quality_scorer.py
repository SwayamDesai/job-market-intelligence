"""
Quality scoring for enriched job records.

Design: additive scoring with per-dimension breakdown.
Storing the breakdown (not just the final score) enables root-cause analysis
when consumers ask "why is this record flagged low quality?"

Score breakdown (total = 100):
  +20 company_canonical present (non-empty, not "unknown")
  +20 tech_stack has at least one item
  +15 seniority identified with high confidence
  +15 remote_type is not "unknown"
  +15 description length > 200 chars
  +15 not a duplicate
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional


@dataclass
class QualityScore:
    job_id: str
    total_score: float
    quality_tier: str           # "high_quality" | "medium_quality" | "low_quality"
    company_score: int          # 0 or 20
    tech_score: int             # 0 or 20
    seniority_score: int        # 0 or 15
    remote_score: int           # 0 or 15
    description_score: int      # 0 or 15
    dedup_score: int            # 0 or 15
    failure_reasons: list[str]  # human-readable list of what's missing

    def to_dict(self) -> dict:
        return asdict(self)


def score_record(
    job_id: str,
    company_canonical: str,
    tech_stack: list[str],
    seniority: str,
    seniority_confidence: str,
    remote_type: str,
    description_length: int,
    is_duplicate: bool,
    high_threshold: int = 80,
    medium_threshold: int = 60,
) -> QualityScore:
    """
    Score one enriched record. All inputs are simple Python types so this
    function is trivially testable with no mocks.
    """
    total = 0
    failures: list[str] = []

    # ── Company (+20) ─────────────────────────────────────────────────────────
    company_ok = bool(
        company_canonical
        and company_canonical.strip()
        and company_canonical.lower() not in ("", "unknown", "unknown_company")
    )
    company_pts = 20 if company_ok else 0
    if not company_ok:
        failures.append("company_canonical missing or unknown")
    total += company_pts

    # ── Tech stack (+20) ──────────────────────────────────────────────────────
    tech_ok = len(tech_stack) > 0
    tech_pts = 20 if tech_ok else 0
    if not tech_ok:
        failures.append("tech_stack empty")
    total += tech_pts

    # ── Seniority (+15) ───────────────────────────────────────────────────────
    seniority_ok = (
        seniority
        and seniority != "unknown"
        and seniority_confidence == "high"
    )
    seniority_pts = 15 if seniority_ok else 0
    if not seniority_ok:
        failures.append("seniority not identified with high confidence")
    total += seniority_pts

    # ── Remote type (+15) ─────────────────────────────────────────────────────
    remote_ok = remote_type and remote_type != "unknown"
    remote_pts = 15 if remote_ok else 0
    if not remote_ok:
        failures.append("remote_type unknown")
    total += remote_pts

    # ── Description length (+15) ──────────────────────────────────────────────
    desc_ok = description_length > 200
    desc_pts = 15 if desc_ok else 0
    if not desc_ok:
        failures.append(f"description too short ({description_length} chars)")
    total += desc_pts

    # ── Deduplication (+15) ───────────────────────────────────────────────────
    dedup_pts = 15 if not is_duplicate else 0
    if is_duplicate:
        failures.append("record is a duplicate")
    total += dedup_pts

    # ── Tier ──────────────────────────────────────────────────────────────────
    if total >= high_threshold:
        tier = "high_quality"
    elif total >= medium_threshold:
        tier = "medium_quality"
    else:
        tier = "low_quality"

    return QualityScore(
        job_id=job_id,
        total_score=float(total),
        quality_tier=tier,
        company_score=company_pts,
        tech_score=tech_pts,
        seniority_score=seniority_pts,
        remote_score=remote_pts,
        description_score=desc_pts,
        dedup_score=dedup_pts,
        failure_reasons=failures,
    )


def score_batch(records: list[dict]) -> list[QualityScore]:
    """
    Score a batch of enriched records.
    Each dict is expected to have the fields produced by the normalization pipeline.
    """
    results = []
    for rec in records:
        qs = score_record(
            job_id=rec.get("job_id", ""),
            company_canonical=rec.get("company_canonical", ""),
            tech_stack=rec.get("tech_stack_normalized", []),
            seniority=rec.get("seniority", ""),
            seniority_confidence=rec.get("seniority_confidence", ""),
            remote_type=rec.get("remote_type", ""),
            description_length=rec.get("description_length", 0),
            is_duplicate=rec.get("is_duplicate", False),
        )
        results.append(qs)
    return results


def quality_report(scores: list[QualityScore]) -> dict:
    """Aggregate statistics over a batch of scores."""
    if not scores:
        return {}

    totals = [s.total_score for s in scores]
    tiers = [s.quality_tier for s in scores]
    all_failures: list[str] = []
    for s in scores:
        all_failures.extend(s.failure_reasons)

    from collections import Counter
    failure_counts = Counter(all_failures)
    tier_counts = Counter(tiers)

    return {
        "total_records": len(scores),
        "mean_score": round(sum(totals) / len(totals), 2),
        "median_score": round(sorted(totals)[len(totals) // 2], 2),
        "tier_distribution": dict(tier_counts),
        "high_quality_pct": round(tier_counts.get("high_quality", 0) / len(scores) * 100, 1),
        "failure_reasons": dict(failure_counts.most_common(10)),
    }
