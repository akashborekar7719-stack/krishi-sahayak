"""
JalMitra (AG-02) — Pure-Python ML Inference Wrapper
Loads trained weights from server/ml_weights.json (or src/ml_weights.json)
with zero external dependencies.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WEIGHTS_PATH = ROOT / "server" / "ml_weights.json"


def _sigmoid(z: float) -> float:
    if z >= 0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _softmax(logits: list[float]) -> list[float]:
    m = max(logits)
    exps = [math.exp(v - m) for v in logits]
    s = sum(exps)
    return [e / s for e in exps]


def _std_vec(raw: list[float], means: list[float], stds: list[float]) -> list[float]:
    return [(x - m) / (s if abs(s) > 1e-12 else 1.0) for x, m, s in zip(raw, means, stds)]


def calc_vpd_kpa(temp_c: float, rh_pct: float) -> float:
    es = 0.6108 * math.exp((17.27 * temp_c) / (temp_c + 237.3))
    ea = es * max(0.05, min(1.0, rh_pct / 100.0))
    return max(0.05, es - ea)


def _risk_level(prob: float) -> str:
    if prob >= 0.70:
        return "high"
    if prob >= 0.40:
        return "moderate"
    return "low"


class JalMitraML:
    def __init__(self, weights_path: Path | str = DEFAULT_WEIGHTS_PATH) -> None:
        self.weights_path = Path(weights_path)
        self.bundle: dict[str, Any] = json.loads(self.weights_path.read_text(encoding="utf-8"))

    def model_card(self) -> dict[str, Any]:
        models = self.bundle["models"]
        return {
            "product": self.bundle["product"],
            "modelVersion": self.bundle["modelVersion"],
            "trainedAt": self.bundle["trainedAt"],
            "trainingRegion": self.bundle["trainingRegion"],
            "splitStrategy": self.bundle["splitStrategy"],
            "seed": self.bundle["seed"],
            "models": {
                k: {
                    "name": v.get("name"),
                    "type": v.get("type"),
                    "nSamples": v.get("nSamples"),
                    "nTrain": v.get("nTrain"),
                    "nTest": v.get("nTest"),
                    "metrics": v.get("metrics"),
                }
                for k, v in models.items()
                if k != "diseaseAndHeat"
            } | {
                "diseaseAndHeat": {
                    dk: {
                        "name": dv["name"],
                        "type": dv["type"],
                        "nSamples": dv["nSamples"],
                        "nTrain": dv["nTrain"],
                        "nTest": dv["nTest"],
                        "metrics": dv["metrics"],
                    }
                    for dk, dv in models["diseaseAndHeat"].items()
                }
            },
        }

    def predict_moisture_forecast(
        self,
        theta_now: float,
        theta_fc: float,
        theta_wp: float,
        theta_raw: float,
        et0_mm_day: float,
        kc: float,
        rain_24h_mm: float = 0.0,
        rain_48h_mm: float = 0.0,
        temp_c: float = 28.0,
        rh_pct: float = 55.0,
        root_depth_m: float = 0.50,
    ) -> dict[str, Any]:
        m = self.bundle["models"]["moistureForecast"]
        etc = et0_mm_day * kc
        root_mm = max(150.0, root_depth_m * 1000.0)
        raw = [
            theta_now,
            theta_fc,
            theta_wp,
            etc,
            (0.78 * rain_24h_mm / root_mm) * 100.0,
            (0.78 * rain_48h_mm / root_mm) * 100.0,
            (etc / root_mm) * 100.0,
            (etc * 2.0 / root_mm) * 100.0,
            temp_c,
            rh_pct,
        ]
        xs = _std_vec(raw, m["mean"], m["std"])
        p24 = m["intercept24h"] + sum(w * x for w, x in zip(m["weights24h"], xs))
        p48 = m["intercept48h"] + sum(w * x for w, x in zip(m["weights48h"], xs))
        p24 = max(theta_wp - 2.0, min(theta_fc + 3.5, p24))
        p48 = max(theta_wp - 2.0, min(theta_fc + 3.5, p48))

        mult = m.get("bandMultiplier90", 1.645)
        band24 = round(mult * m["metrics"]["h24"]["rmse"], 2)
        band48 = round(mult * m["metrics"]["h48"]["rmse"], 2)

        # Estimate hours until moisture crosses RAW threshold
        if theta_now <= theta_raw:
            hours_to_raw = 0.0
        elif p24 <= theta_raw:
            drop = max(0.01, theta_now - p24)
            hours_to_raw = 24.0 * (theta_now - theta_raw) / drop
        elif p48 <= theta_raw:
            drop = max(0.01, p24 - p48)
            hours_to_raw = 24.0 + 24.0 * (p24 - theta_raw) / drop
        else:
            slope_per_hr = (p48 - p24) / 24.0
            if slope_per_hr < -0.005:
                hours_to_raw = min(168.0, 48.0 + (p48 - theta_raw) / abs(slope_per_hr))
            else:
                hours_to_raw = 168.0

        return {
            "nowPct": round(theta_now, 2),
            "h24Pct": round(p24, 2),
            "h48Pct": round(p48, 2),
            "band24Pct": band24,
            "band48Pct": band48,
            "rawThresholdPct": round(theta_raw, 2),
            "hoursToRaw": round(max(0.0, hours_to_raw), 1),
        }

    def classify_anomaly(
        self,
        moisture_pct: float,
        abs_delta_pct: float,
        rolling_std_6: float,
        age_minutes: float,
        temp_c: float = 28.0,
        ec_ds_m: float = 1.2,
        flatline_run_norm: float = 0.0,
    ) -> dict[str, Any]:
        m = self.bundle["models"]["anomalyClassifier"]
        oob = 1.0 if (
            moisture_pct < 0.0 or moisture_pct > 100.0
            or temp_c < -5.0 or temp_c > 55.0
            or ec_ds_m < 0.0 or ec_ds_m > 8.0
        ) else 0.0
        raw = [
            moisture_pct,
            min(50.0, abs(abs_delta_pct)),
            max(0.0, rolling_std_6),
            math.log1p(max(0.0, age_minutes)),
            oob,
            temp_c,
            ec_ds_m,
            max(0.0, min(1.0, flatline_run_norm)),
        ]
        xs = _std_vec(raw, m["mean"], m["std"])
        logits = [
            m["biases"][c] + sum(m["weights"][c][j] * xs[j] for j in range(len(xs)))
            for c in range(len(m["classes"]))
        ]
        probs = _softmax(logits)
        best_idx = max(range(len(probs)), key=lambda idx: probs[idx])
        contributions = {
            fname: round(m["weights"][best_idx][j] * xs[j], 3)
            for j, fname in enumerate(m["featureNames"])
        }
        return {
            "label": m["classes"][best_idx],
            "confidence": round(probs[best_idx], 4),
            "probabilities": {cls: round(p, 4) for cls, p in zip(m["classes"], probs)},
            "featureContributions": contributions,
        }

    def predict_disease_and_heat(
        self,
        crop: str,
        temp_c: float,
        rh_pct: float,
        rain_24h_mm: float = 0.0,
        kc: float = 0.9,
        moisture_deficit_ratio: float = 0.35,
        wind_ms: float = 2.2,
    ) -> dict[str, Any]:
        models = self.bundle["models"]["diseaseAndHeat"]
        leaf_wet = max(0.0, min(18.0, 0.14 * max(0.0, rh_pct - 55.0) + 0.32 * rain_24h_mm))
        vpd = calc_vpd_kpa(temp_c, rh_pct)

        def eval_fungal(key: str) -> dict[str, Any]:
            fm = models[key]
            t_gauss = math.exp(-((temp_c - fm["optimalTempC"]) / fm["tempSigmaC"]) ** 2)
            xs = _std_vec([t_gauss, rh_pct, leaf_wet, rain_24h_mm, kc, temp_c], fm["mean"], fm["std"])
            prob = _sigmoid(fm["intercept"] + sum(w * x for w, x in zip(fm["weights"], xs)))
            return {"probability": round(prob, 4), "level": _risk_level(prob)}

        hm = models["heatStress"]
        xs_h = _std_vec(
            [temp_c, max(0.0, temp_c - 32.0), rh_pct, vpd, moisture_deficit_ratio, wind_ms],
            hm["mean"],
            hm["std"],
        )
        p_heat = _sigmoid(hm["intercept"] + sum(w * x for w, x in zip(hm["weights"], xs_h)))

        blight = eval_fungal("tomatoEarlyBlight")
        blotch = eval_fungal("onionPurpleBlotch")
        active_key = "onionPurpleBlotch" if crop == "onion" else "tomatoEarlyBlight"
        return {
            "activeCrop": crop,
            "primaryDisease": active_key,
            "tomatoEarlyBlight": blight,
            "onionPurpleBlotch": blotch,
            "heatStress": {"probability": round(p_heat, 4), "level": _risk_level(p_heat)},
            "vpdKpa": round(vpd, 2),
        }

    def tune_dose(
        self,
        base_dose_mm: float,
        temp_c: float,
        rh_pct: float,
        kc: float,
        ec_ds_m: float = 1.2,
        deficit_ratio: float = 0.4,
        wind_ms: float = 2.2,
    ) -> dict[str, Any]:
        m = self.bundle["models"]["doseTuner"]
        vpd = calc_vpd_kpa(temp_c, rh_pct)
        raw = [temp_c, rh_pct, kc, ec_ds_m, deficit_ratio, vpd, wind_ms]
        xs = _std_vec(raw, m["mean"], m["std"])
        delta = m["intercept"] + sum(w * x for w, x in zip(m["weights"], xs))
        max_d = float(m.get("maxDelta", 0.18))
        max_net = float(m.get("maxNetMmDay", 10.0))
        clamped_delta = max(-max_d, min(max_d, delta))
        adjusted_mm = max(0.0, min(max_net, base_dose_mm * (1.0 + clamped_delta)))
        return {
            "baseDoseMm": round(base_dose_mm, 2),
            "multiplier": round(1.0 + clamped_delta, 4),
            "adjustmentPct": round(clamped_delta * 100.0, 2),
            "adjustedDoseMm": round(adjusted_mm, 2),
            "capped": adjusted_mm >= max_net,
        }
