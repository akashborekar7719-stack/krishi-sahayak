#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if [ ! -f "server/ml_weights.json" ] || [ ! -f "src/ml_weights.json" ]; then
  echo "Training JalMitra ML models..."
  python3 engine/train_models.py
fi

if [ ! -d "node_modules/express" ]; then
  echo "Installing dependencies..."
  npm install --no-audit --no-fund
fi

echo "Starting JalMitra (AG-02) server on http://localhost:${PORT:-3000} ..."
exec node server/index.js
