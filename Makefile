.PHONY: help install scrape dataset finetune serve load dashboard evaluate docker-build docker-run clean

PYTHON      := .venv/bin/python
PIP         := .venv/bin/pip
SRC_DIR     := src
SCRIPTS_DIR := scripts

help:
	@echo ""
	@echo "Job Market Intelligence Pipeline"
	@echo "================================="
	@echo ""
	@echo "  make install       Install all Python dependencies + spaCy model"
	@echo "  make scrape        Run the LinkedIn scraper (builds data/raw/jobs_raw.jsonl)"
	@echo "  make dataset       Prepare train/val/test splits from HuggingFace + scraped data"
	@echo "  make finetune      QLoRA finetune google/gemma-2b-it (requires GPU)"
	@echo "  make serve         Start vLLM inference server (requires GPU + finetuned model)"
	@echo "  make load          Start FastAPI server (pipeline loads to BigQuery via /pipeline/run)"
	@echo "  make dashboard     Launch Streamlit analytics dashboard"
	@echo "  make evaluate      Run full evaluation and print metrics report"
	@echo "  make docker-build  Build production Docker image"
	@echo "  make docker-run    Run the Docker container locally"
	@echo "  make clean         Remove generated data and checkpoint files"
	@echo ""

install:
	$(PIP) install -r requirements.txt
	$(PIP) install "https://github.com/explosion/spacy-models/releases/download/en_core_web_lg-3.7.1/en_core_web_lg-3.7.1-py3-none-any.whl"
	@echo "Done — dependencies installed"

scrape:
	@echo "Step 1a: ATS scrapers (Greenhouse + Lever + Ashby + Workable)..."
	PYTHONPATH=$(SRC_DIR) $(PYTHON) $(SRC_DIR)/ats_scraper.py
	@echo ""
	@echo "Step 1b: Public API scrapers (RemoteOK + HN + HuggingFace)..."
	PYTHONPATH=$(SRC_DIR) $(PYTHON) $(SRC_DIR)/public_api_scraper.py
	@echo ""
	@echo "Done. Output: data/raw/jobs_raw.jsonl"

scrape-linkedin:
	@echo "LinkedIn Selenium scraper (slower, requires headed browser)..."
	PYTHONPATH=$(SRC_DIR) $(PYTHON) $(SRC_DIR)/scraper.py

dataset:
	@echo "Preparing dataset from HuggingFace + scraped data..."
	PYTHONPATH=$(SRC_DIR) $(PYTHON) $(SCRIPTS_DIR)/prepare_dataset.py

finetune:
	@echo "Starting QLoRA finetuning (requires CUDA GPU)..."
	@echo "Tip: run notebooks/finetune_colab.ipynb in Google Colab for free T4 GPU"
	PYTHONPATH=$(SRC_DIR) $(PYTHON) $(SCRIPTS_DIR)/finetune.py

serve:
	@echo "Starting vLLM server on port 8000..."
	bash $(SCRIPTS_DIR)/serve_model.sh

load:
	@echo "Starting FastAPI pipeline server on port 8080..."
	@echo "POST /pipeline/run to trigger a BigQuery load"
	PYTHONPATH=$(SRC_DIR) uvicorn src.app:app --host 0.0.0.0 --port 8080

dashboard:
	@echo "Launching Streamlit dashboard on port 8501..."
	PYTHONPATH=$(SRC_DIR) streamlit run $(SRC_DIR)/dashboard.py --server.port 8501 --server.headless true

explore:
	@echo "Launching Marimo reactive notebook..."
	PYTHONPATH=$(SRC_DIR) marimo edit notebooks/explore.marimo.py

kg-stats:
	@echo "Printing knowledge graph stats..."
	PYTHONPATH=$(SRC_DIR) $(PYTHON) -c "from src.knowledge_graph import KnowledgeGraph; import json; print(json.dumps(KnowledgeGraph().summary_stats(), indent=2))"

sky-train:
	@echo "Launching QLoRA finetuning on GCP via Skypilot..."
	sky launch scripts/skypilot_train.yaml

evaluate:
	@echo "Running full evaluation suite..."
	PYTHONPATH=$(SRC_DIR) $(PYTHON) $(SCRIPTS_DIR)/evaluate.py

docker-build:
	docker build -f docker/Dockerfile -t job-market-intel:latest .
	@echo "Docker image built: job-market-intel:latest"

docker-run:
	docker run --rm -p 8080:8080 --env-file .env -v $(PWD)/data:/app/data -v $(PWD)/logs:/app/logs job-market-intel:latest

clean:
	@echo "Cleaning generated files (scraped data is preserved)..."
	rm -rf checkpoints/* evaluation/* logs/*
	find . -name "*.pyc" -delete
	find . -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true
	@echo "Clean done"
