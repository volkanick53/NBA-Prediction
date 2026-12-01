#!/usr/bin/env bash
# =============================================================================
# Deploys the website (api/) as a public Cloud Run service.
#   * scales to zero when idle (free tier); at most MAX_INSTANCES instances
#   * own service account with READ-ONLY BigQuery access
#   * image built by Cloud Build from Dockerfile.web
# Safe to re-run (updates the service). Run from the repository root:
#   bash deploy/gcp_deploy_web.sh
# =============================================================================
set -euo pipefail

PROJECT=nba-analytics-503718
REGION=europe-west1
SERVICE=nba-site
SA_NAME=nba-site
SA=${SA_NAME}@${PROJECT}.iam.gserviceaccount.com
REPO=cloud-run-source-deploy
IMAGE=${REGION}-docker.pkg.dev/${PROJECT}/${REPO}/${SERVICE}:$(date +%Y%m%d-%H%M%S)
MAX_INSTANCES=3

gcloud config set project "$PROJECT" >/dev/null

echo "== 1/4 Service account (read-only BigQuery)"
gcloud iam service-accounts describe "$SA" >/dev/null 2>&1 || \
  gcloud iam service-accounts create "$SA_NAME" --display-name="NBA website (read-only)"
for ROLE in roles/bigquery.dataViewer roles/bigquery.jobUser; do
  # a freshly created service account can take a minute to become visible to IAM
  for TRY in 1 2 3 4 5 6; do
    if gcloud projects add-iam-policy-binding "$PROJECT" --member="serviceAccount:$SA" \
         --role="$ROLE" --condition=None >/dev/null 2>&1; then break; fi
    [ "$TRY" = 6 ] && { echo "IAM binding $ROLE failed"; exit 1; }
    sleep 15
  done
done

echo "== 2/4 Artifact Registry repository"
gcloud artifacts repositories describe "$REPO" --location "$REGION" >/dev/null 2>&1 || \
  gcloud artifacts repositories create "$REPO" --repository-format=docker --location "$REGION"

echo "== 3/4 Build image (Cloud Build, Dockerfile.web)"
gcloud builds submit --region "$REGION" --config deploy/cloudbuild-web.yaml \
  --substitutions "_IMAGE=$IMAGE" .

echo "== 4/4 Deploy Cloud Run service (public, scale to zero)"
gcloud run deploy "$SERVICE" --image "$IMAGE" --region "$REGION" \
  --service-account "$SA" --allow-unauthenticated \
  --min-instances 0 --max-instances "$MAX_INSTANCES" \
  --cpu 1 --memory 1Gi --concurrency 40 --timeout 60

echo
echo "Live at: $(gcloud run services describe "$SERVICE" --region "$REGION" --format='value(status.url)')"
