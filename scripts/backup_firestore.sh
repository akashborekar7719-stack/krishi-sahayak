#!/usr/bin/env bash
set -euo pipefail

# JalMitra (AG-02) — Safe Scheduled Firestore Export Helper
# Requires gcloud CLI authenticated with backup permissions.

PROJECT_ID="${GCP_PROJECT_ID:-}"
BUCKET_URI="${BACKUP_BUCKET_URI:-}"
TIMESTAMP="$(date -u +%Y%m%dT%H%M%SZ)"

if [ -z "$PROJECT_ID" ] || [ -z "$BUCKET_URI" ]; then
  echo "Usage: GCP_PROJECT_ID=<id> BACKUP_BUCKET_URI=gs://<bucket> $0" >&2
  exit 1
fi

DEST="${BUCKET_URI%/}/jalmitra-backup-${TIMESTAMP}"
echo "Exporting Firestore database from project '${PROJECT_ID}' to '${DEST}'..."
gcloud firestore export "$DEST" \
  --project="$PROJECT_ID" \
  --collection-ids=plots,logs,scenarios,alerts
echo "Backup initiated cleanly: ${DEST}"
