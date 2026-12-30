# JalMitra (AG-02) — Precision Irrigation & Water-Use Optimization

Built for **TechFiesta 2027 (PICT, Pune)** as a production-grade, farmer-friendly, installable PWA with integrated **online (server-side) and offline (on-device) AI/ML intelligence** for **Tomato** and **Onion** growers.

## Key Features

- **Crops**: Strictly Tomato & Onion, with 1-tap **Tomato ↔ Onion** rotation that resets growth stage to `initial` and clears old fertility targets.
- **Tri-Language UI**: English (`en`), हिंदी (`hi`), मराठी (`mr`) with real localized calendar dates (`29 Dec`, `30 Dec`, …) and native Devanagari font stacks.
- **Single-Segment SMS Previews**: EN ≤160 chars (GSM-7 verified), HI/MR native Devanagari ≤70 chars (UCS-2).
- **Visual Design**: Soft 3D tactile claymorphism (`#144929` forest green), Bright/Night modes following OS preference, compact single-row desktop header (≥960px), 6 illustrated pastel JPG tiles, responsive 320px–4K with safe-area insets, zero idle infinite animations.
- **Screens**:
  - Hero Decision Card (30s safety-capped pump pulse + FAO-56 technical drawer)
  - Control Row (crop switch, growth stage, soil type, plot area, 1-tap rotation)
  - Closed-Loop Auto-Pilot & Smart Soil Alerts Center (4 live test fault triggers: Flatline, Spike, Out-of-Range, Stale + Restore Healthy)
  - 5 Active-Only Tabs: **Overview**, **7-Day Schedule**, **Anomaly Guard**, **What-If Simulator**, **SMS & Low-Data**

## AI / ML Layer (Zero Extra Dependencies)

Pure-Python training pipeline (`engine/train_models.py`) exports deterministic seeded Pune/Maharashtra models (80/20 split) to both `server/ml_weights.json` and `src/ml_weights.json`:

1. **Soil Moisture Forecast (+24h & +48h)** — Ridge Regression with 90% confidence band and hours-to-RAW (`R² = 0.9928`)
2. **Sensor Anomaly Classifier (5-class)** — Softmax Logistic Regression for `healthy`, `flatline`, `spike`, `out_of_range`, `stale` (`Macro-F1 = 0.9976`)
3. **Crop Disease & Heat Stress Classifiers** — Calibrated Logistic Regression with Gaussian fungal temperature feature (`Early Blight F1 = 0.9456`, `Purple Blotch F1 = 0.9283`, `Heat Stress F1 = 0.9787`)
4. **Adaptive FAO-56 Residual Dose Tuner** — Bounded Ridge model clamped to `±18%` and hard-capped at `10.0 mm/day` net (`R² = 0.9493`)

## Quick Start

```bash
# Train models (optional — weights already exported)
npm run train

# Verify engine & ML metric gates
npm run verify:engine

# Run Express 5 integration tests
npm test

# Start server
npm start
# or ./start.sh  (Linux/macOS)  |  start.bat  (Windows)
```

Optional server-side env vars:
- `PORT` (default `3000`)
- `LIVE_WEATHER=1` (enable live upstream weather fetch behind the 3-state circuit breaker)
- `REDIS_URL` (optional RESP2 Redis L2 cache)
- `AI_API_KEY` (optional server-side LLM hook for Copilot with deterministic local fallback)

## Security & Ops Artifacts

- Express 5 backend (`server/index.js`): cached Brotli/gzip compression, strict CSP (no `'unsafe-inline'` scripts), rate limiting (`429`), L1 LRU + optional RESP2 Redis cache, 3-state circuit breaker, idempotent async job queue, W3C `traceparent`, JSON (`/api/metrics`) & Prometheus (`/metrics`) telemetry, graceful shutdown.
- Owner-only `firestore.rules` (tomato/onion create restriction, immutable logs/scenarios, one-way alert resolve, default deny).
- Ops scripts: `start.sh`, `start.bat`, `scripts/backup_firestore.sh`, `scripts/deploy_safe.sh`.
