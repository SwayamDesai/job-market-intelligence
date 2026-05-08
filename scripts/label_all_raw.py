"""
Apply the rule-based labeler to every raw scraped record.

Output: data/processed/enriched_rule_based.jsonl

Why this exists separately from prepare_dataset.py:
- prepare_dataset.py creates training splits (a SAMPLE of 10k examples)
- this script labels ALL ~9.5k scraped records
- the resulting JSONL is the "rule-based fallback" warehouse — usable today,
  even before the LLM is finetuned
- once the LLM is ready, we'll re-process with higher quality, but having
  rule-based output means the dashboard never has to wait
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from config import get_settings, setup_logging
from rule_based_labeler import label_job

logger = setup_logging("label_all_raw")
settings = get_settings()


def main() -> None:
    raw_path = settings.raw_data_path
    out_path = settings.processed_data_path / "enriched_rule_based.jsonl"

    if not raw_path.exists():
        raise SystemExit(f"Raw data not found at {raw_path}")

    out_path.parent.mkdir(parents=True, exist_ok=True)

    n_input = 0
    n_output = 0
    n_errors = 0
    t0 = time.monotonic()

    with raw_path.open("r", encoding="utf-8") as fin, \
         out_path.open("w", encoding="utf-8") as fout:

        for line in fin:
            line = line.strip()
            if not line:
                continue
            n_input += 1
            try:
                rec = json.loads(line)

                title = rec.get("title", "")
                company = rec.get("company_name", "")
                location = rec.get("location", "")
                description = rec.get("description", "")

                if not title or not description or len(description) < 50:
                    continue

                labels = label_job(title, company, location, description)

                enriched = {
                    "job_id": rec.get("job_id"),
                    "scraped_at": rec.get("scraped_at"),
                    "title": title,
                    "company_raw": company,
                    "company_canonical": labels.company_name_normalized,
                    "company_confidence": "low",   # set during normalization stage
                    "location": location,
                    "remote_type": labels.remote_type,
                    "seniority": labels.seniority,
                    "seniority_confidence": labels.seniority_confidence,
                    "tech_stack": labels.tech_stack,
                    "tech_stack_normalized": labels.tech_stack,  # rule-based already canonical
                    "tech_categories": labels.tech_stack_categories,
                    "key_responsibilities": labels.key_responsibilities,
                    "requires_clearance": labels.requires_clearance,
                    "visa_sponsorship": labels.visa_sponsorship,
                    "team_size_signal": labels.team_size_signal,
                    "source_url": rec.get("job_url", ""),
                    "source_name": rec.get("source_name", ""),
                    "company_slug": rec.get("company_slug", ""),
                    "department": rec.get("department", ""),
                    "category": rec.get("category", ""),
                    "description_length": len(description),
                    "labeler_source": "rule_based",
                }

                fout.write(json.dumps(enriched, ensure_ascii=False) + "\n")
                n_output += 1

                if n_output % 1000 == 0:
                    logger.info("Progress", extra={"processed": n_output})

            except Exception as e:
                n_errors += 1
                logger.debug("Skipping record", extra={"error": str(e)})
                continue

    elapsed = time.monotonic() - t0
    rate = n_output / elapsed if elapsed > 0 else 0
    summary = {
        "input_records": n_input,
        "output_records": n_output,
        "errors": n_errors,
        "elapsed_seconds": round(elapsed, 2),
        "records_per_second": round(rate, 1),
    }
    logger.info("Rule-based labeling complete", extra=summary)
    print(json.dumps(summary, indent=2))
    print(f"\nOutput: {out_path}")


if __name__ == "__main__":
    main()
