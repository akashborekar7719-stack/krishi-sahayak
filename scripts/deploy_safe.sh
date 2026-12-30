#!/usr/bin/env bash
set -euo pipefail

# JalMitra (AG-02) — Verified Safe Deployment Gate
cd "$(dirname "$0")/.."

echo "1/4 Verifying ML weights & engine metric gates..."
python3 engine/verify_engine.py

echo "2/4 Checking required static & security artifacts..."
for f in index.html manifest.webmanifest sw.js firestore.rules server/ml_weights.json src/ml_weights.json; do
  test -f "$f" || { echo "Missing required artifact: $f" >&2; exit 1; }
done

echo "3/4 Running Node integration test suite..."
node --test tests/integration.test.mjs

echo "4/4 Pre-deploy checks passed."
if [ "${DEPLOY_EXECUTE:-0}" = "1" ]; then
  echo "Deploy hook enabled — invoke your target host CLI here."
else
  echo "Dry-run complete (set DEPLOY_EXECUTE=1 to execute live publish)."
fi
