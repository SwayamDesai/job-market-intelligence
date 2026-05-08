# Job Market Intelligence Pipeline

An end-to-end ML pipeline that transforms raw job postings into structured company and tech-stack signals. Built to mirror the data product architecture used by B2B go-to-market intelligence companies.

**Live dashboard:** https://job-market-dashboard-382820901717.us-central1.run.app

---

## What it does

```
Raw job postings
      │
      ▼
┌─────────────────┐
│   Scraper       │  Selenium-based ATS scraper + public API sources
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Rule-Based      │  spaCy + regex → silver labels for training data
│ Labeler         │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Dataset Prep    │  HuggingFace + scraped data → 10,000 instruction-tuning examples
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ QLoRA Finetune  │  Gemma-2B-it on Colab T4 GPU (4-bit quantization)
│ (Colab)         │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Enrichment      │  LLM extraction → company normalization → tech canonicalization
│ Pipeline        │  → FAISS dedup → quality scoring
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ DuckDB          │  Analytical warehouse: enriched_jobs, tech_signals, company_signals
│ Warehouse       │
└────────┬────────┘
         │
         ▼
┌─────────────────┐     ┌──────────────────────┐
│ Marimo Dashboard│     │ vLLM Inference API   │
│ (GCP Cloud Run) │     │ (OpenAI-compatible)  │
└─────────────────┘     └──────────────────────┘
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| Scraping | Selenium, undetected-chromedriver, SERP API |
| Labeling | spaCy, rapidfuzz, regex |
| Finetuning | QLoRA, Gemma-2B-it, HuggingFace PEFT, bitsandbytes |
| Inference | vLLM (PagedAttention + continuous batching) |
| Normalization | rapidfuzz (company), custom ontology (tech), FAISS (dedup) |
| Warehouse | DuckDB |
| Dashboard | Marimo, Streamlit, Plotly |
| Deployment | GCP Cloud Run, Docker |
| Orchestration | SkyPilot (GPU training on GCP spot instances) |

---

## Project Structure

```
job-market-intelligence/
├── src/
│   ├── config.py               # Pydantic-settings singleton
│   ├── rule_based_labeler.py   # spaCy + regex signal extraction
│   ├── normalizer.py           # Company fuzzy matching, tech canonicalization, FAISS dedup
│   ├── quality_scorer.py       # 0–100 quality score with breakdown
│   ├── duckdb_store.py         # Analytical warehouse (enriched_jobs, tech_signals)
│   ├── llm_client.py           # vLLM client with rule-based fallback
│   ├── knowledge_graph.py      # Company–tech relationship graph (PostgreSQL)
│   ├── dashboard.py            # Streamlit dashboard (4 analytics tabs)
│   ├── app.py                  # FastAPI inference API
│   ├── scraper.py              # Base scraper with checkpointing
│   ├── ats_scraper.py          # ATS-specific scraper
│   ├── serp_scraper.py         # SERP-based company URL validation
│   └── public_api_scraper.py   # Public job API scraper
├── scripts/
│   ├── prepare_dataset.py      # Build instruction-tuning dataset
│   ├── label_all_raw.py        # Apply rule-based labels to scraped data
│   ├── enrich_pipeline.py      # End-to-end enrichment: normalize → score → warehouse
│   ├── finetune.py             # QLoRA finetuning (local GPU)
│   ├── evaluate.py             # Field-level F1, accuracy metrics
│   ├── serve_model.sh          # Start vLLM server
│   └── skypilot_train.yaml     # GCP spot instance training config
├── notebooks/
│   ├── finetune_colab.ipynb    # QLoRA finetuning on Colab T4 (free)
│   ├── batch_infer_colab.ipynb # Batch LLM inference on Colab
│   ├── vllm_serve_colab.ipynb  # vLLM server + ngrok tunnel on Colab
│   └── explore.marimo.py       # Reactive Marimo analytics notebook
├── ontology/
│   ├── tech_list.json          # 300+ canonical tech terms + aliases
│   ├── company_ontology.csv    # Company canonical names + fuzzy aliases
│   └── ats_companies.json      # ATS company reference list
├── Dockerfile.dashboard        # Cloud Run image for Streamlit dashboard
├── deploy.sh                   # One-command GCP Cloud Run deployment
├── requirements.txt            # Full pipeline dependencies
├── requirements.dashboard.txt  # Minimal dashboard-only dependencies
├── Makefile                    # make install / dataset / finetune / serve / dashboard
└── .env.example                # Required environment variables
```

---

## Quickstart

### 1. Install

```bash
git clone https://github.com/YOUR_USERNAME/job-market-intelligence
cd job-market-intelligence
cp .env.example .env
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_lg
```

### 2. Run the enrichment pipeline

The pipeline reads from `data/processed/enriched_rule_based.jsonl` (rule-based labels) or `enriched_llm.jsonl` (LLM labels):

```bash
python scripts/enrich_pipeline.py
# With LLM labels:
python scripts/enrich_pipeline.py --input data/processed/enriched_llm.jsonl
```

### 3. Launch the dashboard

```bash
streamlit run src/dashboard.py
# Open http://localhost:8501
```

Or the reactive Marimo notebook:

```bash
marimo run notebooks/explore.marimo.py
```

---

## Pipeline Steps

### Step 1 — Scrape

```bash
python src/ats_scraper.py
```

Scrapes job postings from ATS career pages with Selenium. Resumes from checkpoint if interrupted.

### Step 2 — Label (rule-based)

```bash
python scripts/label_all_raw.py
```

Applies spaCy + regex patterns to extract seniority, tech stack, remote type, and responsibilities — zero-cost silver labels for training data.

### Step 3 — Prepare dataset

```bash
python scripts/prepare_dataset.py
```

Combines HuggingFace `jacob-hugging-face/job-descriptions` with scraped data. Formats as Alpaca instruction-tuning pairs. Outputs `dataset/train.jsonl`, `val.jsonl`, `test.jsonl`.

### Step 4 — Finetune Gemma-2B

**On Colab (free T4 GPU):** Open `notebooks/finetune_colab.ipynb` → Runtime → T4 GPU → Run all (~45 min).

**Locally (requires CUDA GPU):**

```bash
python scripts/finetune.py
```

Uses QLoRA (4-bit NF4 quantization) via HuggingFace PEFT. Model saved to `finetuned-model/`.

**On GCP spot instance via SkyPilot:**

```bash
sky launch scripts/skypilot_train.yaml
```

### Step 5 — Serve with vLLM

```bash
bash scripts/serve_model.sh
# vLLM starts on http://localhost:8000
```

Or on Colab: open `notebooks/vllm_serve_colab.ipynb` — starts vLLM and exposes a public URL via ngrok.

### Step 6 — Enrich and warehouse

```bash
python scripts/enrich_pipeline.py --input data/processed/enriched_llm.jsonl
```

Each record flows through:
1. Company fuzzy normalization (rapidfuzz against `ontology/company_ontology.csv`)
2. Tech canonicalization (maps aliases → canonical terms via `ontology/tech_list.json`)
3. SERP validation (optional — confirms company domain/parent)
4. FAISS semantic deduplication
5. Quality scoring (0–100)
6. DuckDB upsert (idempotent)

### Step 7 — Evaluate

```bash
python scripts/evaluate.py
```

Reports field-level F1, seniority accuracy, JSON validity rate, and tech stack precision/recall on the held-out test set.

---

## Deploy Dashboard to GCP Cloud Run

```bash
# Authenticate
gcloud auth login
gcloud config set project YOUR_PROJECT_ID

# Deploy (builds, pushes, and deploys in one step)
./deploy.sh
```

The script builds a Docker image with the DuckDB warehouse baked in, pushes to GCR, and deploys to Cloud Run. Scales to zero when idle.

---

## Model Performance

Evaluated on a held-out test set (1,000 examples not seen during training):

| Metric | Score |
|---|---|
| Field-level F1 (avg) | 87% |
| Seniority classification accuracy | 85% |
| JSON validity rate | 92% |
| Tech stack precision | 83% |

Base model: Gemma-2B-it. Fine-tuned with QLoRA (r=16, alpha=32) for 3 epochs on 8,000 examples.

---

## Environment Variables

Copy `.env.example` to `.env` and fill in:

```
# PostgreSQL (optional — for knowledge graph)
SUPABASE_URL=postgresql://...

# vLLM (when running locally)
VLLM_HOST=localhost
VLLM_PORT=8000
```

No GCP credentials required to run the pipeline locally — DuckDB is fully in-process.
