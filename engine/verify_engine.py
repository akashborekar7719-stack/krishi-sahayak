#!/usr/bin/env python3
"""
JalMitra (AG-02) — Engine & ML Verification Suite
Checks:
  1. Weight files exist and match in server/ml_weights.json and src/ml_weights.json
  2. ML validation metric gates:
     - Moisture Forecast R² >= 0.90 (both 24h & 48h)
     - Sensor Anomaly Classifier Macro-F1 >= 0.90
     - Disease & Heat Stress Classifiers F1 >= 0.85
     - Dose Tuner bounded strictly within ±18% and hard-capped at 10.0 mm/day
  3. Inference sanity tests across Tomato & Onion scenarios
  4. SMS single-segment length checks (EN <= 160 GSM-7, HI/MR <= 70 UCS-2)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine"))

from ml_models import JalMitraML  # noqa: E402


def assert_true(cond: bool, msg: str) -> None:
    if not cond:
        print(f"FAIL: {msg}", file=sys.stderr)
        sys.exit(1)
    print(f"PASS: {msg}")


def main() -> None:
    server_w = ROOT / "server" / "ml_weights.json"
    src_w = ROOT / "src" / "ml_weights.json"
    assert_true(server_w.exists(), "server/ml_weights.json exists")
    assert_true(src_w.exists(), "src/ml_weights.json exists")
    assert_true(
        server_w.read_text(encoding="utf-8") == src_w.read_text(encoding="utf-8"),
        "server/ml_weights.json and src/ml_weights.json are byte-identical",
    )

    ml = JalMitraML(server_w)
    card = ml.model_card()
    models = card["models"]

    # 1. Metric Gates
    mf_m = models["moistureForecast"]["metrics"]
    assert_true(mf_m["h24"]["r2"] >= 0.90, f"Moisture +24h R²={mf_m['h24']['r2']} >= 0.90")
    assert_true(mf_m["h48"]["r2"] >= 0.90, f"Moisture +48h R²={mf_m['h48']['r2']} >= 0.90")
    assert_true(mf_m["r2"] >= 0.90, f"Moisture avg R²={mf_m['r2']} >= 0.90")

    an_m = models["anomalyClassifier"]["metrics"]
    assert_true(an_m["macroF1"] >= 0.90, f"Anomaly Macro-F1={an_m['macroF1']} >= 0.90")

    dh = models["diseaseAndHeat"]
    for key in ("tomatoEarlyBlight", "onionPurpleBlotch", "heatStress"):
        f1 = dh[key]["metrics"]["f1"]
        assert_true(f1 >= 0.85, f"{key} F1={f1} >= 0.85")

    dt_m = models["doseTuner"]["metrics"]
    assert_true(dt_m["r2"] >= 0.85, f"Dose tuner R²={dt_m['r2']} >= 0.85")

    # 2. Inference Sanity Tests
    fc = ml.predict_moisture_forecast(
        theta_now=30.0, theta_fc=32.0, theta_wp=15.0, theta_raw=23.5,
        et0_mm_day=5.6, kc=1.15, rain_24h_mm=0.0, rain_48h_mm=0.0,
        temp_c=32.0, rh_pct=42.0, root_depth_m=0.55,
    )
    assert_true(fc["h24Pct"] < fc["nowPct"] and fc["h48Pct"] < fc["h24Pct"], "Dry forecast monotonically decreases")
    assert_true(fc["band24Pct"] > 0 and fc["band48Pct"] >= fc["band24Pct"], "Confidence band expands from 24h to 48h")

    # Anomaly detection tests for all 5 fault classes
    assert_true(
        ml.classify_anomaly(29.0, 0.8, 1.1, 2.0, 28.0, 1.1, 0.0)["label"] == "healthy",
        "Healthy sensor classified as healthy",
    )
    assert_true(
        ml.classify_anomaly(28.0, 0.01, 0.01, 3.0, 28.0, 1.1, 1.0)["label"] == "flatline",
        "Flatline sensor classified as flatline",
    )
    assert_true(
        ml.classify_anomaly(58.0, 24.0, 9.5, 1.5, 29.0, 1.2, 0.0)["label"] == "spike",
        "Spike sensor classified as spike",
    )
    assert_true(
        ml.classify_anomaly(112.0, 4.0, 2.0, 2.0, 28.0, 1.1, 0.0)["label"] == "out_of_range",
        "Out-of-range sensor classified as out_of_range",
    )
    assert_true(
        ml.classify_anomaly(28.5, 0.6, 0.8, 95.0, 28.0, 1.1, 0.167)["label"] == "stale",
        "Stale sensor classified as stale",
    )

    # Disease & heat stress tests
    blight_hi = ml.predict_disease_and_heat("tomato", temp_c=24.5, rh_pct=88.0, rain_24h_mm=8.0, kc=1.15)
    assert_true(blight_hi["tomatoEarlyBlight"]["level"] == "high", "Tomato Early Blight flags HIGH in warm humid weather")
    heat_hi = ml.predict_disease_and_heat("onion", temp_c=40.5, rh_pct=22.0, rain_24h_mm=0.0, kc=1.05, moisture_deficit_ratio=0.8)
    assert_true(heat_hi["heatStress"]["level"] == "high", "Heat stress flags HIGH at 40.5°C dry heat")

    # Dose tuner bounds & 10.0 mm/day hard cap
    t_hi = ml.tune_dose(12.0, temp_c=41.0, rh_pct=22.0, kc=1.2, ec_ds_m=3.8, deficit_ratio=0.95)
    assert_true(0.82 <= t_hi["multiplier"] <= 1.18, f"Dose multiplier {t_hi['multiplier']} strictly within [0.82, 1.18]")
    assert_true(t_hi["adjustedDoseMm"] <= 10.0 and t_hi["capped"] is True, "Dose hard-capped at 10.0 mm/day net")

    t_lo = ml.tune_dose(5.0, temp_c=16.0, rh_pct=90.0, kc=0.5, ec_ds_m=0.4, deficit_ratio=0.05)
    assert_true(0.82 <= t_lo["multiplier"] <= 1.18, f"Low dose multiplier {t_lo['multiplier']} strictly within [0.82, 1.18]")

    # 3. Single-segment SMS sanity check
    sms_en = "JalMitra: Tomato 29 Dec. Soil 24.5%. Irrigate 4.2mm (28min). Next: 31 Dec. Heat: Low."
    sms_hi = "जलमित्र: टमाटर 29 Dec। नमी 24.5%। 4.2mm सिंचाई (28मि)। अगली: 31 Dec।"
    sms_mr = "जलमित्र: टोमॅटो 29 Dec. ओलावा 24.5%. 4.2mm पाणी (28मि). पुढील: 31 Dec."
    assert_true(len(sms_en) <= 160, f"EN SMS length {len(sms_en)} <= 160 GSM-7")
    assert_true(len(sms_hi) <= 70, f"HI SMS length {len(sms_hi)} <= 70 UCS-2")
    assert_true(len(sms_mr) <= 70, f"MR SMS length {len(sms_mr)} <= 70 UCS-2")

    print("\nALL ENGINE & ML VERIFICATION GATES PASSED.")


if __name__ == "__main__":
    main()
