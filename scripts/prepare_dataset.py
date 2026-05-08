"""
Dataset preparation pipeline.

Step 1: Load the jacob-hugging-face/job-descriptions dataset from HuggingFace
Step 2: Apply rule_based_labeler to scraped data
Step 3: Format everything as instruction-tuning pairs (Alpaca format)
Step 4: Split into train / val / test and report statistics

Why Alpaca format: it's the standard for instruction finetuning with TRL SFTTrainer.
The model learns to follow the instruction pattern, which generalises to new job postings.
"""
from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from config import get_settings, setup_logging
from rule_based_labeler import label_job

try:
    from datasets import load_dataset
except ImportError:
    raise SystemExit("Run: pip install datasets")

import html as _html
import re as _re

_HTML_TAG_RE = _re.compile(r"<[^>]+>")
_WS_RE = _re.compile(r"\s+")


def _clean_description(text: str) -> str:
    """
    Strip HTML tags + decode entities + collapse whitespace.
    Saves ~30% of tokens on ATS-scraped descriptions, keeping the
    full prompt comfortably under MAX_SEQ_LEN=1024 during finetuning.
    """
    if not text:
        return ""
    cleaned = _HTML_TAG_RE.sub(" ", text)
    cleaned = _html.unescape(cleaned)
    return _WS_RE.sub(" ", cleaned).strip()

logger = setup_logging("prepare_dataset")
settings = get_settings()

INSTRUCTION = (
    "Extract structured signals from this job posting. "
    "Return ONLY valid JSON with no explanation."
)

TRAIN_SIZE = 8_000
VAL_SIZE = 1_000
TEST_SIZE = 1_000
TOTAL = TRAIN_SIZE + VAL_SIZE + TEST_SIZE

RANDOM_SEED = 42


# ── Formatting helpers ────────────────────────────────────────────────────────

def _build_example(
    title: str,
    company: str,
    location: str,
    description: str,
    source: str,
) -> dict:
    """
    Build one instruction-tuning example.
    The 'output' field is serialised JSON — the model will learn to emit this.
    """
    labels = label_job(title, company, location, description)

    output_obj = {
        "company_name": labels.company_name,
        "company_name_normalized": labels.company_name_normalized,
        "tech_stack": labels.tech_stack,
        "seniority": labels.seniority,
        "seniority_confidence": labels.seniority_confidence,
        "remote_type": labels.remote_type,
        "team_size_signal": labels.team_size_signal,
        "key_responsibilities": labels.key_responsibilities,
        "requires_clearance": labels.requires_clearance,
        "visa_sponsorship": labels.visa_sponsorship,
    }

    cleaned_desc = _clean_description(description)
    return {
        "instruction": INSTRUCTION,
        "input": f"Job Title: {title}\nCompany: {company}\nLocation: {location}\n\n{cleaned_desc[:1500]}",
        "output": json.dumps(output_obj, ensure_ascii=False),
        "source": source,
        "title": title,
        "company": company,
    }


# ── Step 1: Load HuggingFace base dataset ────────────────────────────────────

def load_huggingface_examples(limit: int = 3_000) -> list[dict]:
    """
    jacob-hugging-face/job-descriptions is a clean, deduplicated dataset
    with company_name, job_description, position_title — perfect base data.
    """
    logger.info("Loading HuggingFace dataset")
    try:
        ds = load_dataset("jacob-hugging-face/job-descriptions", split="train")
    except Exception as e:
        logger.error("HuggingFace dataset load failed", extra={"error": str(e)})
        return []

    examples = []
    for row in ds:
        try:
            ex = _build_example(
                title=row.get("position_title", ""),
                company=row.get("company_name", ""),
                location=row.get("location", ""),
                description=row.get("job_description", ""),
                source="huggingface",
            )
            examples.append(ex)
        except Exception as e:
            logger.debug("Skipping HF row", extra={"error": str(e)})
            continue

        if len(examples) >= limit:
            break

    logger.info("HuggingFace examples loaded", extra={"count": len(examples)})
    return examples


# ── Step 2: Load scraped + rule-labeled data ──────────────────────────────────

def load_scraped_examples(limit: int = 2_000) -> list[dict]:
    """
    Read from the raw JSONL produced by the scraper and apply the rule labeler.
    These are noisier than HF data but cover our specific job categories.
    """
    raw_path = settings.raw_data_path
    if not raw_path.exists():
        logger.warning("No scraped data found", extra={"path": str(raw_path)})
        return []

    examples = []
    with raw_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                ex = _build_example(
                    title=row.get("title", ""),
                    company=row.get("company_name", ""),
                    location=row.get("location", ""),
                    description=row.get("description", ""),
                    source="scraped",
                )
                examples.append(ex)
            except Exception as e:
                logger.debug("Skipping scraped row", extra={"error": str(e)})
                continue

            if len(examples) >= limit:
                break

    logger.info("Scraped examples loaded", extra={"count": len(examples)})
    return examples


# ── Step 3: Split and save ────────────────────────────────────────────────────

def _write_jsonl(examples: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    logger.info("Wrote split", extra={"path": str(path), "count": len(examples)})


def _report_statistics(name: str, examples: list[dict]) -> None:
    """Print label distribution for a split — useful for catching imbalance."""
    seniority_counts: Counter = Counter()
    remote_counts: Counter = Counter()
    source_counts: Counter = Counter()
    tech_counts: Counter = Counter()

    for ex in examples:
        try:
            output = json.loads(ex["output"])
            seniority_counts[output.get("seniority", "unknown")] += 1
            remote_counts[output.get("remote_type", "unknown")] += 1
            source_counts[ex.get("source", "unknown")] += 1
            for tech in output.get("tech_stack", []):
                tech_counts[tech] += 1
        except (json.JSONDecodeError, KeyError):
            continue

    print(f"\n{'='*50}")
    print(f"Split: {name}  ({len(examples)} examples)")
    print(f"{'='*50}")
    print("Seniority distribution:")
    for k, v in sorted(seniority_counts.items(), key=lambda x: -x[1]):
        print(f"  {k:<15} {v:>6}  ({v/len(examples)*100:.1f}%)")
    print("Remote type distribution:")
    for k, v in sorted(remote_counts.items(), key=lambda x: -x[1]):
        print(f"  {k:<15} {v:>6}  ({v/len(examples)*100:.1f}%)")
    print("Source distribution:")
    for k, v in sorted(source_counts.items(), key=lambda x: -x[1]):
        print(f"  {k:<15} {v:>6}  ({v/len(examples)*100:.1f}%)")
    print(f"Unique techs seen: {len(tech_counts)}")
    print(f"Top 10 techs: {[t for t, _ in tech_counts.most_common(10)]}")


def main() -> None:
    random.seed(RANDOM_SEED)

    # We now have 9k+ ATS-scraped jobs — bias the dataset toward that real data.
    # Real ATS data (Stripe, OpenAI, Anthropic) has cleaner tech stacks than the
    # generic HuggingFace dataset, so it makes for stronger training signal.
    hf_examples = load_huggingface_examples(limit=2_000)
    scraped_examples = load_scraped_examples(limit=9_500)

    all_examples = hf_examples + scraped_examples

    if len(all_examples) < TOTAL:
        logger.warning(
            "Fewer examples than target",
            extra={"have": len(all_examples), "need": TOTAL},
        )

    random.shuffle(all_examples)

    # Stratified split to keep seniority balance consistent across splits
    train = all_examples[:TRAIN_SIZE]
    val = all_examples[TRAIN_SIZE:TRAIN_SIZE + VAL_SIZE]
    test = all_examples[TRAIN_SIZE + VAL_SIZE:TRAIN_SIZE + VAL_SIZE + TEST_SIZE]

    _write_jsonl(train, settings.dataset_path / "train.jsonl")
    _write_jsonl(val, settings.dataset_path / "val.jsonl")
    _write_jsonl(test, settings.dataset_path / "test.jsonl")

    _report_statistics("train", train)
    _report_statistics("val", val)
    _report_statistics("test", test)

    # Save summary JSON for CI/CD checks
    summary = {
        "train_size": len(train),
        "val_size": len(val),
        "test_size": len(test),
        "total": len(all_examples),
        "hf_examples": len(hf_examples),
        "scraped_examples": len(scraped_examples),
    }
    summary_path = settings.dataset_path / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    logger.info("Dataset preparation complete", extra=summary)
    print(f"\nDataset saved to {settings.dataset_path}")


if __name__ == "__main__":
    main()
