"""
End-to-end enrichment pipeline (Step 4).

Reads:  data/processed/enriched_rule_based.jsonl   (from Step 2)
Writes:
  - DuckDB warehouse: data/processed/warehouse.duckdb   (table: enriched_jobs)
  - PostgreSQL KG (if available): kg_companies / kg_relationships / kg_tech_signals / kg_project_signals
  - Stats summary: evaluation/enrich_summary.json

Each record flows through:
  1. Stage 1-3 normalization (company fuzzy → tech canonical → FAISS dedup)
  2. Optional SERP enrichment for company URL/parent (off by default — slow)
  3. Knowledge graph upsert (silently skipped if Postgres not configured)
  4. Quality scoring (0-100 with breakdown)
  5. DuckDB upsert (idempotent — safe to re-run)

Idempotent: running twice produces the same final state.
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from config import get_settings, setup_logging
from duckdb_store import DuckDBStore
from normalizer import NormalizationPipeline
from quality_scorer import quality_report, score_record

logger = setup_logging("enrich_pipeline")
settings = get_settings()


def main(use_serp: bool = False, use_kg: bool = True, batch_size: int = 500, input_file: str | None = None) -> None:
    """
    Run the full enrichment pipeline.

    Args:
        use_serp: enable SERP-based company URL/parent validation (~5s per
            unique company — leave off for fast first pass)
        use_kg: persist to PostgreSQL knowledge graph (no-op if Postgres
            not configured in .env)
        batch_size: rows per DuckDB upsert
        input_file: override default input path (use enriched_llm.jsonl for LLM labels)
    """
    if input_file:
        in_path = Path(input_file)
    else:
        in_path = settings.processed_data_path / "enriched_rule_based.jsonl"
    if not in_path.exists():
        raise SystemExit(
            f"Input not found: {in_path}\n"
            "Run scripts/label_all_raw.py first to generate rule-based labels."
        )

    pipeline = NormalizationPipeline(use_serp=use_serp, use_kg=use_kg)
    store = DuckDBStore()

    t0 = time.monotonic()
    n_input = 0
    n_processed = 0
    n_duplicates = 0
    n_low_quality = 0
    quality_scores: list = []
    tier_counts: Counter = Counter()
    company_confidence_counts: Counter = Counter()
    tech_counts: Counter = Counter()

    batch: list[dict] = []

    with in_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            n_input += 1

            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue

            # ── Stages 1-3: normalize ────────────────────────────────────────
            norm = pipeline.process_record(
                job_id=rec["job_id"],
                title=rec.get("title", ""),
                company_raw=rec.get("company_raw", "") or rec.get("company_name", "") or rec.get("company_canonical", ""),
                location=rec.get("location", ""),
                tech_stack_raw=rec.get("tech_stack", []),
                description="",
                source_url=rec.get("source_url", ""),
            )

            if norm.is_duplicate:
                n_duplicates += 1

            # ── Stage 4: quality score ───────────────────────────────────────
            qs = score_record(
                job_id=rec["job_id"],
                company_canonical=norm.company_normalized.canonical_name,
                tech_stack=norm.tech_stack_normalized,
                seniority=rec.get("seniority", "mid"),
                seniority_confidence=rec.get("seniority_confidence", "low"),
                remote_type=rec.get("remote_type", "unknown"),
                description_length=rec.get("description_length", 0),
                is_duplicate=norm.is_duplicate,
            )
            quality_scores.append(qs)
            tier_counts[qs.quality_tier] += 1
            company_confidence_counts[norm.company_normalized.confidence] += 1
            for tech in norm.tech_stack_normalized:
                tech_counts[tech] += 1
            if qs.quality_tier == "low_quality":
                n_low_quality += 1

            # ── Build warehouse row ──────────────────────────────────────────
            warehouse_row = {
                "job_id": rec["job_id"],
                "scraped_at": rec.get("scraped_at"),
                "title": rec.get("title", ""),
                "company_raw": rec.get("company_raw", ""),
                "company_canonical": norm.company_normalized.canonical_name,
                "company_confidence": norm.company_normalized.confidence,
                "company_domain": norm.company_domain,
                "location": rec.get("location", ""),
                "remote_type": rec.get("remote_type", "unknown"),
                "seniority": rec.get("seniority", "mid"),
                "seniority_confidence": rec.get("seniority_confidence", "low"),
                "tech_stack": rec.get("tech_stack", []),
                "tech_stack_normalized": norm.tech_stack_normalized,
                "tech_categories": norm.tech_categories,
                "key_responsibilities": rec.get("key_responsibilities", []),
                "quality_score": qs.total_score,
                "quality_tier": qs.quality_tier,
                "is_duplicate": norm.is_duplicate,
                "source_url": rec.get("source_url", ""),
                "source_name": rec.get("source_name", ""),
                "description_length": rec.get("description_length", 0),
                "labeler_source": rec.get("labeler_source", "rule_based"),
                "parent_company": norm.parent_company,
                "subsidiary_of": "",
                "serp_validated": norm.serp_validated,
            }
            batch.append(warehouse_row)
            n_processed += 1

            # ── Stage 5: flush to DuckDB in batches ──────────────────────────
            if len(batch) >= batch_size:
                store.upsert_batch(batch)
                batch.clear()
                logger.info("Progress", extra={"processed": n_processed})

    # Final flush
    if batch:
        store.upsert_batch(batch)

    elapsed = time.monotonic() - t0
    rate = n_processed / elapsed if elapsed > 0 else 0.0

    # ── Summary ──────────────────────────────────────────────────────────────
    q_report = quality_report(quality_scores)
    summary = {
        "input_records": n_input,
        "processed_records": n_processed,
        "duplicates": n_duplicates,
        "duplicate_rate_pct": round(100 * n_duplicates / n_input, 2) if n_input else 0,
        "low_quality": n_low_quality,
        "low_quality_rate_pct": round(100 * n_low_quality / n_input, 2) if n_input else 0,
        "elapsed_seconds": round(elapsed, 2),
        "records_per_second": round(rate, 1),
        "quality_summary": q_report,
        "company_confidence": dict(company_confidence_counts),
        "tier_distribution": dict(tier_counts),
        "top_15_techs": dict(tech_counts.most_common(15)),
        "company_normalization_report": pipeline.company_report(),
    }

    if use_kg and pipeline._kg:
        summary["knowledge_graph"] = pipeline._kg.summary_stats()

    summary_path = settings.evaluation_path / "enrich_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, default=str))

    logger.info("Enrichment complete", extra={
        "processed": n_processed,
        "elapsed_s": round(elapsed, 1),
    })

    print("\n" + "=" * 60)
    print("Step 4 — Enrichment Pipeline Summary")
    print("=" * 60)
    print(f"  Input records:        {summary['input_records']:>6,}")
    print(f"  Processed:            {summary['processed_records']:>6,}")
    print(f"  Duplicates:           {summary['duplicates']:>6,}  ({summary['duplicate_rate_pct']}%)")
    print(f"  Low quality:          {summary['low_quality']:>6,}  ({summary['low_quality_rate_pct']}%)")
    print(f"  Elapsed:              {summary['elapsed_seconds']:>6}s  ({summary['records_per_second']} rec/s)")
    print()
    print("  Quality tiers:")
    for tier, cnt in summary["tier_distribution"].items():
        print(f"    {tier:<20} {cnt:>5,}")
    print()
    print("  Company confidence:")
    for conf, cnt in summary["company_confidence"].items():
        print(f"    {conf:<10} {cnt:>5,}")
    print()
    print("  Top 15 techs (canonical):")
    for tech, cnt in summary["top_15_techs"].items():
        print(f"    {tech:<25} {cnt:>5,}")
    print()
    if "knowledge_graph" in summary:
        print(f"  Knowledge graph: {summary['knowledge_graph']}")
    print()
    print(f"  Summary saved: {summary_path}")
    print(f"  DuckDB warehouse: {settings.processed_data_path / 'warehouse.duckdb'}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--serp", action="store_true", help="enable SERP enrichment (slow)")
    parser.add_argument("--no-kg", action="store_true", help="skip knowledge graph persistence")
    parser.add_argument("--batch", type=int, default=500, help="DuckDB upsert batch size")
    parser.add_argument("--input", type=str, default=None, help="input JSONL file (default: enriched_rule_based.jsonl)")
    args = parser.parse_args()

    main(use_serp=args.serp, use_kg=not args.no_kg, batch_size=args.batch, input_file=args.input)
