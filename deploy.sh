#!/bin/bash
set -e

export PATH="/opt/homebrew/share/google-cloud-sdk/bin:$PATH"

PROJECT_ID=$(gcloud config get-value project 2>/dev/null)
if [ -z "$PROJECT_ID" ]; then
  echo "ERROR: No GCP project set. Run: gcloud config set project YOUR_PROJECT_ID"
  exit 1
fi

REGION="us-central1"
IMAGE="gcr.io/$PROJECT_ID/job-market-dashboard"
SERVICE="job-market-dashboard"

echo "→ Project:  $PROJECT_ID"
echo "→ Region:   $REGION"
echo "→ Image:    $IMAGE"
echo ""

echo "[1/5] Enabling required GCP APIs..."
gcloud services enable run.googleapis.com containerregistry.googleapis.com --quiet

echo "[2/5] Configuring Docker auth for GCR..."
gcloud auth configure-docker --quiet

echo "[3/5] Tagging image..."
docker tag job-market-dashboard "$IMAGE"

echo "[4/5] Pushing image to GCR..."
docker push "$IMAGE"

echo "[5/5] Deploying to Cloud Run..."
gcloud run deploy "$SERVICE" \
  --image "$IMAGE" \
  --platform managed \
  --region "$REGION" \
  --allow-unauthenticated \
  --memory 512Mi \
  --port 8080 \
  --quiet

echo ""
echo "✓ Deployed! Your live URL:"
gcloud run services describe "$SERVICE" \
  --region "$REGION" \
  --format "value(status.url)"
