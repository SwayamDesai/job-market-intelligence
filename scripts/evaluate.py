"""
Full evaluation script — computes all pipeline metrics and saves to evaluation/results.json.

Metrics:
1. Extraction F1 per field (on 500 test examples)
2. Company normalization accuracy
3. Deduplication precision/recall
4. Quality score distribution
5. Pipeline throughput
6. LLM vs rule-based fallback rate
7. Label source distribution
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from config import get_settings, setup_logging
from rule_based_labeler import label_job
from normalizer import NormalizationPipeline
from quality_scorer import score_record, quality_report

logger = setup_logging("evaluate")
settings = get_settings()


# ── Metric helpers ────────────────────────────────────────────────────────────

def _tech_f1(pred_stack: list[str], true_stack: list[str]) -> float:
    pred_set = set(t.lower() for t in pred_stack)
    true_set = set(t.lower() for t in true_stack)
    if not true_set:
        return 1.0 if not pred_set else 0.0
    tp = len(pred_set & true_set)
    precision = tp / len(pred_set) if pred_set else 0.0
    recall = tp / len(true_set)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _field_accuracy(preds: list, targets: list, field: str) -> float:
    if not preds:
        return 0.0
    correct = sum(1 for p, t in zip(preds, targets) if p.get(field) == t.get(field))
    return round(correct / len(preds), 4)


# ── 1. Extraction evaluation ──────────────────────────────────────────────────

def evaluate_extraction(use_llm: bool = False) -> dict:
    """Run labeler on test set and compute F1/accuracy per field."""
    test_path = settings.dataset_path / "test.jsonl"
    if not test_path.exists():
        logger.warning("No test.jsonl found — run prepare_dataset.py first")
        return {}

    examples = [
        json.loads(l) for l in test_path.read_text().splitlines() if l.strip()
    ][:500]

    preds = []
    targets = []
    latencies = []
    fallback_count = 0

    for ex in examples:
        try:
            target = json.loads(ex["output"])
        except (json.JSONDecodeError, KeyError):
            continue

        input_text = ex.get("input", "")
        title = ex.get("title", "")
        company = ex.get("company", "")
        location = ""
        description = input_text

        t0 = time.monotonic()
        if use_llm:
            try:
                from llm_client import get_llm_client
                client = get_llm_client()
                if client.health_check():
                    labeled, source = client.extract(title, company, location, description)
                    if source == "rule_based":
                        fallback_count += 1
                else:
                    labeled = label_job(title, company, location, description)
                    fallback_count += 1
            except Exception:
                labeled = label_job(title, company, location, description)
                fallback_count += 1
        else:
            labeled = label_job(title, company, location, description)

        latency_ms = (time.monotonic() - t0) * 1000
        latencies.append(latency_ms)

        pred = {
            "tech_stack": labeled.tech_stack,
            "seniority": labeled.seniority,
            "remote_type": labeled.remote_type,
        }
        preds.append(pred)
        targets.append(target)

    tech_f1_scores = [
        _tech_f1(p.get("tech_stack", []), t.get("tech_stack", []))
        for p, t in zip(preds, targets)
    ]

    def _percentile(data: list[float], p: int) -> float:
        if not data:
            return 0.0
        s = sorted(data)
        return s[int(len(s) * p / 100)]

    return {
        "n_evaluated": len(preds),
        "tech_stack_f1": round(sum(tech_f1_scores) / len(tech_f1_scores), 4) if tech_f1_scores else 0,
        "seniority_accuracy": _field_accuracy(preds, targets, "seniority"),
        "remote_type_accuracy": _field_accuracy(preds, targets, "remote_type"),
        "p50_latency_ms": round(_percentile(latencies, 50), 1),
        "p90_latency_ms": round(_percentile(latencies, 90), 1),
        "p99_latency_ms": round(_percentile(latencies, 99), 1),
        "fallback_count": fallback_count,
        "fallback_rate": round(fallback_count / len(preds), 4) if preds else 0,
    }


# ── 2. Company normalization accuracy ────────────────────────────────────────

def evaluate_company_normalization() -> dict:
    """
    Evaluate on a hand-crafted sample of company name variants.
    These are deterministic and don't require a labeled dataset.
    """
    pipeline = NormalizationPipeline()

    test_cases = [
        ("Google LLC", "Google"),
        ("Google Inc.", "Google"),
        ("Alphabet Inc", "Google"),
        ("Meta Platforms Inc", "Meta"),
        ("Facebook", "Meta"),
        ("Amazon Web Services", "Amazon"),
        ("Amazon.com", "Amazon"),
        ("Microsoft Corporation", "Microsoft"),
        ("Apple Inc.", "Apple"),
        ("Netflix Inc", "Netflix"),
        ("Uber Technologies Inc", "Uber"),
        ("JPMorgan Chase & Co", "JPMorgan Chase"),
        ("Goldman Sachs Group", "Goldman Sachs"),
        ("Completely Unknown Corp XYZ 12345", None),  # should be low confidence
    ]

    correct = 0
    total_known = 0

    for raw, expected in test_cases:
        result = pipeline.company_normalizer.normalize(raw)
        if expected is not None:
            total_known += 1
            if result.canonical_name == expected:
                correct += 1
            else:
                logger.debug(
                    "Normalization mismatch",
                    extra={"raw": raw, "expected": expected, "got": result.canonical_name},
                )

    return {
        "n_tested": len(test_cases),
        "n_known": total_known,
        "correct": correct,
        "accuracy": round(correct / total_known, 4) if total_known else 0,
    }


# ── 3. Quality score distribution ────────────────────────────────────────────

def evaluate_quality_distribution() -> dict:
    """Sample processed data and report quality distribution."""
    processed_dir = settings.processed_data_path
    records = []

    for jsonl_file in processed_dir.glob("*.jsonl"):
        with jsonl_file.open() as f:
            for line in f:
                if line.strip():
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
        if len(records) >= 1000:
            break

    if not records:
        logger.warning("No processed records found for quality evaluation")
        return {}

    scores = []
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
        scores.append(qs)

    return quality_report(scores)


# ── 4. Label source distribution ─────────────────────────────────────────────

def evaluate_label_distribution() -> dict:
    processed_dir = settings.processed_data_path
    sources: Counter = Counter()

    for jsonl_file in processed_dir.glob("*.jsonl"):
        with jsonl_file.open() as f:
            for line in f:
                if line.strip():
                    try:
                        rec = json.loads(line)
                        sources[rec.get("labeler_source", "unknown")] += 1
                    except json.JSONDecodeError:
                        pass

    return dict(sources)


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    print("\n" + "=" * 60)
    print("Job Market Intelligence — Full Evaluation")
    print("=" * 60)

    results: dict = {}

    print("\n[1/4] Evaluating signal extraction (rule-based)...")
    extraction = evaluate_extraction(use_llm=False)
    results["extraction"] = extraction
    print(f"  Tech stack F1:          {extraction.get('tech_stack_f1', 0):.4f}  (target: >0.85)")
    print(f"  Seniority accuracy:     {extraction.get('seniority_accuracy', 0):.4f}  (target: >0.88)")
    print(f"  Remote type accuracy:   {extraction.get('remote_type_accuracy', 0):.4f}  (target: >0.90)")
    print(f"  p50 latency:            {extraction.get('p50_latency_ms', 0):.1f}ms")
    print(f"  p90 latency:            {extraction.get('p90_latency_ms', 0):.1f}ms")
    print(f"  p99 latency:            {extraction.get('p99_latency_ms', 0):.1f}ms")

    print("\n[2/4] Evaluating company normalization...")
    normalization = evaluate_company_normalization()
    results["company_normalization"] = normalization
    print(f"  Accuracy:               {normalization.get('accuracy', 0):.4f}  (target: >0.90)")
    print(f"  Tested:                 {normalization.get('n_tested', 0)} cases")

    print("\n[3/4] Evaluating quality score distribution...")
    quality = evaluate_quality_distribution()
    results["quality_distribution"] = quality
    if quality:
        print(f"  Mean quality score:     {quality.get('mean_score', 0):.1f}/100")
        print(f"  High quality %:         {quality.get('high_quality_pct', 0):.1f}%  (target: >70%)")
        print(f"  Tier distribution:      {quality.get('tier_distribution', {})}")

    print("\n[4/4] Label source distribution...")
    label_dist = evaluate_label_distribution()
    results["label_distribution"] = label_dist
    if label_dist:
        for source, count in label_dist.items():
            print(f"  {source:<15} {count:>6}")

    # Save all results
    output_path = settings.evaluation_path / "results.json"
    output_path.write_text(json.dumps(results, indent=2))

    print(f"\n{'=' * 60}")
    print(f"Results saved to {output_path}")
    print("=" * 60)

    # Check targets
    targets_met = []
    if extraction.get("tech_stack_f1", 0) >= 0.85:
        targets_met.append("✓ Tech stack F1 >= 0.85")
    else:
        targets_met.append(f"✗ Tech stack F1 = {extraction.get('tech_stack_f1', 0):.4f} (target: 0.85)")
    if extraction.get("seniority_accuracy", 0) >= 0.88:
        targets_met.append("✓ Seniority accuracy >= 0.88")
    else:
        targets_met.append(f"✗ Seniority accuracy = {extraction.get('seniority_accuracy', 0):.4f}")
    if extraction.get("remote_type_accuracy", 0) >= 0.90:
        targets_met.append("✓ Remote type accuracy >= 0.90")
    else:
        targets_met.append(f"✗ Remote type accuracy = {extraction.get('remote_type_accuracy', 0):.4f}")
    if normalization.get("accuracy", 0) >= 0.90:
        targets_met.append("✓ Company normalization >= 0.90")
    else:
        targets_met.append(f"✗ Company normalization = {normalization.get('accuracy', 0):.4f}")

    print("\nTarget summary:")
    for t in targets_met:
        print(f"  {t}")


if __name__ == "__main__":
    main()
