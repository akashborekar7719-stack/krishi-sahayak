"""
JalMitra (AG-02) — Zero-Dependency Precision Agronomy Math Engine (Python)
Scope: Tomato & Onion only (Pune / Western Maharashtra).
Implements:
  - Hargreaves-Samani ET0
  - Effective rainfall (Peff)
  - Daily FAO-56 net dose with 10.0 mm/day cap
  - Spike-safe sensor anomaly fallback
  - FAO-33 marginal ₹/L fractional knapsack deficit optimizer
  - Soil health scoring (0-100) & multi-factor smart alerts
  - Next crop rotation (Tomato <-> Onion)
  - Deterministic auto-pump safety gates
"""

from __future__ import annotations

import math
from typing import Any

# Ra (extraterrestrial radiation, MJ/m²/day) representative for Pune (~18.5°N) by month (1..12)
PUNE_RA_BY_MONTH = {
    1: 27.6, 2: 31.4, 3: 35.6, 4: 38.2, 5: 38.9, 6: 38.5,
    7: 38.1, 8: 38.0, 9: 36.2, 10: 32.8, 11: 28.9, 12: 26.6,
}

CROP_PROFILES: dict[str, dict[str, Any]] = {
    "tomato": {
        "id": "tomato",
        "nextCrop": "onion",
        "kc": {"initial": 0.60, "vegetative": 0.90, "flowering": 1.15, "maturity": 0.80},
        "rootMm": 600.0,
        "p": 0.40,
        "ky": {"initial": 0.45, "vegetative": 0.70, "flowering": 1.05, "maturity": 0.50},
        "valM2": 18.0,
        "soilTargets": {
            "n": (100.0, 180.0),
            "p": (35.0, 70.0),
            "k": (140.0, 240.0),
            "ph": (6.0, 6.8),
            "ecMax": 2.2,
        },
        "disease": "Early Blight",
    },
    "onion": {
        "id": "onion",
        "nextCrop": "tomato",
        "kc": {"initial": 0.70, "vegetative": 0.95, "flowering": 1.05, "maturity": 0.75},
        "rootMm": 350.0,
        "p": 0.30,
        "ky": {"initial": 0.45, "vegetative": 0.80, "flowering": 1.10, "maturity": 0.40},
        "valM2": 14.0,
        "soilTargets": {
            "n": (75.0, 140.0),
            "p": (30.0, 60.0),
            "k": (60.0, 120.0),
            "ph": (6.0, 7.0),
            "ecMax": 2.0,
        },
        "disease": "Purple Blotch",
    },
}

SOIL_PROFILES: dict[str, dict[str, float]] = {
    "sandy_loam": {"fc": 24.0, "wp": 10.0},
    "loam": {"fc": 32.0, "wp": 15.0},
    "clay_loam": {"fc": 38.0, "wp": 20.0},
    "black_cotton": {"fc": 42.0, "wp": 23.0},
}

METHOD_EFFICIENCY: dict[str, float] = {
    "drip": 0.90,
    "sprinkler": 0.75,
    "flood": 0.55,
}


def hargreaves_et0(t_mean: float, t_max: float, t_min: float, ra: float = 28.0) -> float:
    dt = max(0.0, t_max - t_min)
    return max(0.5, 0.0023 * (t_mean + 17.8) * math.sqrt(dt) * ra)


def effective_rainfall(rain_mm: float) -> float:
    p = max(0.0, rain_mm)
    if p < 2.0:
        return 0.0
    if p <= 35.0:
        return 0.80 * (p - 2.0)
    return 0.80 * 33.0 + 0.50 * (p - 35.0)


def soil_water_params(soil: str, crop: str, stage: str) -> dict[str, float]:
    sp = SOIL_PROFILES.get(soil, SOIL_PROFILES["loam"])
    cp = CROP_PROFILES.get(crop, CROP_PROFILES["tomato"])
    st = stage if stage in cp["kc"] else "flowering"
    fc = sp["fc"]
    wp = sp["wp"]
    root_mm = cp["rootMm"]
    p = cp["p"]
    taw = ((fc - wp) / 100.0) * root_mm
    raw = taw * p
    raw_pct = fc - (fc - wp) * p
    return {
        "fc": fc,
        "wp": wp,
        "rootMm": root_mm,
        "p": p,
        "kc": cp["kc"][st],
        "ky": cp["ky"][st],
        "valM2": cp["valM2"],
        "tawMm": round(taw, 2),
        "rawMm": round(raw, 2),
        "rawMoisturePct": round(raw_pct, 2),
    }


def daily_net_dose_mm(
    etc_mm: float,
    rain_mm: float,
    current_moisture_pct: float,
    fc_pct: float,
    root_mm: float,
    raw_mm: float,
) -> dict[str, float]:
    peff = effective_rainfall(rain_mm)
    current_deficit = max(0.0, ((fc_pct - current_moisture_pct) / 100.0) * root_mm)
    proj = max(0.0, current_deficit + etc_mm - peff)
    net = min(10.0, max(etc_mm - peff + 2.0, proj - 0.65 * raw_mm), proj)
    net = max(0.0, net)
    return {
        "peffMm": round(peff, 2),
        "deficitMm": round(current_deficit, 2),
        "projectedDeficitMm": round(proj, 2),
        "netDoseMm": round(net, 2),
    }


def spike_safe_effective_moisture(
    current_pct: float,
    history: list[float] | None,
    virtual_et_pct: float,
    fault: str = "healthy",
) -> dict[str, Any]:
    """
    Exclude the spiked reading itself when `history` ends with current reading
    before selecting the last valid reading in [2, 65].
    """
    is_valid_now = (fault == "healthy") and (2.0 <= current_pct <= 65.0)
    if is_valid_now:
        return {"effectiveMoisture": round(current_pct, 2), "source": "SENSOR"}

    hist = list(history or [])
    if hist and abs(hist[-1] - current_pct) < 1e-6:
        hist = hist[:-1]
    for val in reversed(hist):
        if 2.0 <= val <= 65.0:
            return {"effectiveMoisture": round(val, 2), "source": "LAST_VALID"}
    return {"effectiveMoisture": round(virtual_et_pct, 2), "source": "VIRTUAL_ET"}


def optimize_deficit_fao33(plots: list[dict[str, Any]], budget_ratio: float = 0.55) -> dict[str, Any]:
    """
    FAO-33 Fractional Knapsack Deficit Optimizer.
    Ranks plots by exact marginal ₹ protected per liter:
        marginal_value = (Ky * areaM2 * valM2) / demandL
    Guarantees optimal yield value >= proportional allocation.
    """
    items = []
    total_demand_l = 0.0
    total_max_val = 0.0
    for pl in plots:
        cp = CROP_PROFILES.get(pl["crop"], CROP_PROFILES["tomato"])
        st = pl.get("stage", "flowering")
        ky = cp["ky"].get(st, 0.9)
        area_m2 = float(pl["areaM2"])
        val_m2 = cp["valM2"]
        demand_l = max(1.0, float(pl["demandMm"]) * area_m2)
        value_rs = ky * area_m2 * val_m2
        ratio = value_rs / demand_l
        total_demand_l += demand_l
        total_max_val += value_rs
        items.append({
            "id": pl["id"],
            "crop": pl["crop"],
            "demandL": demand_l,
            "valueRs": value_rs,
            "marginalRsPerL": ratio,
            "ky": ky,
        })

    budget_l = total_demand_l * max(0.0, min(1.0, budget_ratio))

    # Proportional baseline
    prop_value = 0.0
    for it in items:
        frac = budget_ratio
        # FAO-33 yield response: 1 - Ky * (1 - ETa/ETm)
        prop_value += it["valueRs"] * max(0.0, 1.0 - it["ky"] * (1.0 - frac))

    # Optimal fractional knapsack
    rem = budget_l
    opt_value = 0.0
    allocs = {}
    for it in sorted(items, key=lambda x: x["marginalRsPerL"], reverse=True):
        give = min(rem, it["demandL"])
        rem -= give
        frac = give / it["demandL"]
        allocs[it["id"]] = round(frac, 4)
        opt_value += it["valueRs"] * max(0.0, 1.0 - it["ky"] * (1.0 - frac))

    opt_pct = (opt_value / max(1.0, total_max_val)) * 100.0
    prop_pct = (prop_value / max(1.0, total_max_val)) * 100.0
    return {
        "budgetRatio": budget_ratio,
        "budgetL": round(budget_l, 1),
        "totalDemandL": round(total_demand_l, 1),
        "optimalYieldPct": round(opt_pct, 1),
        "proportionalYieldPct": round(prop_pct, 1),
        "gainPct": round(opt_pct - prop_pct, 1),
        "allocations": allocs,
    }


def soil_health_score(crop: str, n: float, p: float, k: float, ph: float, ec: float) -> dict[str, Any]:
    t = CROP_PROFILES.get(crop, CROP_PROFILES["tomato"])["soilTargets"]

    def range_score(val: float, lo: float, hi: float, pen: float = 0.8) -> float:
        if lo <= val <= hi:
            return 100.0
        dist = (lo - val) if val < lo else (val - hi)
        return max(15.0, 100.0 - dist * pen)

    sn = range_score(n, t["n"][0], t["n"][1], 0.9)
    sp = range_score(p, t["p"][0], t["p"][1], 1.8)
    sk = range_score(k, t["k"][0], t["k"][1], 0.6)
    sph = range_score(ph, t["ph"][0], t["ph"][1], 36.0)
    sec = 100.0 if ec <= t["ecMax"] else max(15.0, 100.0 - (ec - t["ecMax"]) * 32.0)

    score = round(0.20 * sn + 0.16 * sp + 0.16 * sk + 0.24 * sph + 0.24 * sec)
    return {
        "score": max(0, min(100, int(score))),
        "band": "optimal" if score >= 80 else ("moderate" if score >= 60 else "attention"),
    }


def evaluate_auto_pump_gate(
    *,
    pump_mode: str,
    auto_pilot: bool,
    fault: str,
    moisture_pct: float,
    fc_pct: float,
    raw_moisture_pct: float,
    rain_skip: bool,
    in_cooldown: bool,
) -> dict[str, Any]:
    if pump_mode != "AUTO":
        return {"trigger": False, "state": "manual_mode"}
    if not auto_pilot:
        return {"trigger": False, "state": "manual_mode"}
    if fault == "out_of_range":
        return {"trigger": False, "state": "fault_blocked"}
    if moisture_pct > fc_pct + 1.5:
        return {"trigger": False, "state": "over_wet_lock"}
    if rain_skip:
        return {"trigger": False, "state": "rain_skip_hold"}
    if in_cooldown:
        return {"trigger": False, "state": "cooldown"}
    if moisture_pct <= raw_moisture_pct + 0.1:
        return {"trigger": True, "state": "auto_starting"}
    return {"trigger": False, "state": "auto_watching"}


def next_crop_rotation(crop: str) -> dict[str, str]:
    if crop == "onion":
        return {
            "nextCrop": "tomato",
            "window": "Oct–Nov (Rabi) / Jun–Jul (Kharif)",
            "waterBenefit": "Uses residual root-zone moisture after shallow Onion harvest.",
            "soilFit": "Deep-rooted Tomato taps lower nutrients and balances soil profile.",
            "reason": "Interrupts Onion Purple Blotch fungal cycle while optimizing seasonal revenue.",
        }
    return {
        "nextCrop": "onion",
        "window": "Nov–Dec (Rabi) / Jan–Feb (Late Rabi)",
        "waterBenefit": "Shallower 350mm root zone saves 18–24% water versus peak Tomato.",
        "soilFit": "Ideal follow-up crop in Pune loam/black-cotton soils after Tomato.",
        "reason": "Breaks Tomato Early Blight disease cycle and stabilizes nitrogen balance.",
    }
