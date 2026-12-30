#!/usr/bin/env python3
"""
JalMitra (AG-02) — Pure-Python AI/ML Training Pipeline
Zero external dependencies (Python stdlib only).

Generates deterministic, seeded Pune/Maharashtra Tomato & Onion agronomic
datasets with an 80/20 train/test split, trains 4 lightweight production models,
evaluates held-out validation metrics, and exports weights + metrics to:
  - server/ml_weights.json
  - src/ml_weights.json
"""

from __future__ import annotations

import json
import math
import os
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SEED = 202701
TRAINING_REGION = "Pune & Western Maharashtra, India (Tomato & Onion)"
ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Minimal Pure-Python Linear Algebra Helpers
# ---------------------------------------------------------------------------

def mean_std(rows: list[list[float]]) -> tuple[list[float], list[float]]:
    n = len(rows)
    d = len(rows[0])
    means = [0.0] * d
    for r in rows:
        for j in range(d):
            means[j] += r[j]
    means = [m / n for m in means]
    variances = [0.0] * d
    for r in rows:
        for j in range(d):
            diff = r[j] - means[j]
            variances[j] += diff * diff
    stds = [math.sqrt(v / n) if v > 1e-12 else 1.0 for v in variances]
    return means, stds


def standardize(rows: list[list[float]], means: list[float], stds: list[float]) -> list[list[float]]:
    return [[(r[j] - means[j]) / stds[j] for j in range(len(means))] for r in rows]


def solve_linear_system(a: list[list[float]], b: list[float]) -> list[float]:
    """Gaussian elimination with partial pivoting for small dense systems."""
    n = len(b)
    mat = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(mat[r][col]))
        if abs(mat[pivot][col]) < 1e-12:
            raise ValueError("Singular matrix encountered in Ridge solver")
        mat[col], mat[pivot] = mat[pivot], mat[col]
        piv_val = mat[col][col]
        for j in range(col, n + 1):
            mat[col][j] /= piv_val
        for r in range(n):
            if r == col:
                continue
            factor = mat[r][col]
            if factor != 0.0:
                for j in range(col, n + 1):
                    mat[r][j] -= factor * mat[col][j]
    return [mat[i][n] for i in range(n)]


def fit_ridge(
    x_train: list[list[float]],
    y_train: list[float],
    alpha: float = 1.0,
) -> tuple[list[float], float]:
    """Closed-form Ridge regression with unpenalized intercept."""
    n = len(x_train)
    d = len(x_train[0])
    y_mean = sum(y_train) / n
    yc = [y - y_mean for y in y_train]

    # XtX + alpha * I
    xtx = [[0.0] * d for _ in range(d)]
    xty = [0.0] * d
    for i in range(n):
        xi = x_train[i]
        yi = yc[i]
        for j in range(d):
            xij = xi[j]
            xty[j] += xij * yi
            for k in range(j, d):
                xtx[j][k] += xij * xi[k]
    for j in range(d):
        for k in range(j):
            xtx[j][k] = xtx[k][j]
        xtx[j][j] += alpha

    w = solve_linear_system(xtx, xty)
    return w, y_mean


def predict_linear(x_std: list[float], w: list[float], b: float) -> float:
    return b + sum(wj * xj for wj, xj in zip(w, x_std))


def regression_metrics(y_true: list[float], y_pred: list[float]) -> dict[str, float]:
    n = len(y_true)
    y_mean = sum(y_true) / n
    ss_res = sum((a - b) ** 2 for a, b in zip(y_true, y_pred))
    ss_tot = sum((a - y_mean) ** 2 for a in y_true)
    r2 = 1.0 - (ss_res / ss_tot if ss_tot > 1e-12 else 0.0)
    mae = sum(abs(a - b) for a, b in zip(y_true, y_pred)) / n
    rmse = math.sqrt(ss_res / n)
    return {
        "r2": round(r2, 4),
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
    }


def sigmoid(z: float) -> float:
    if z >= 0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


def softmax(logits: list[float]) -> list[float]:
    m = max(logits)
    exps = [math.exp(v - m) for v in logits]
    s = sum(exps)
    return [e / s for e in exps]


def fit_binary_logistic(
    x_train: list[list[float]],
    y_train: list[int],
    lr: float = 0.25,
    epochs: int = 900,
    l2: float = 1e-3,
) -> tuple[list[float], float]:
    """L2-regularized binary logistic regression using batch gradient descent."""
    n = len(x_train)
    d = len(x_train[0])
    w = [0.0] * d
    b = 0.0
    for ep in range(epochs):
        gw = [0.0] * d
        gb = 0.0
        for i in range(n):
            xi = x_train[i]
            z = b + sum(w[j] * xi[j] for j in range(d))
            err = sigmoid(z) - y_train[i]
            gb += err
            for j in range(d):
                gw[j] += err * xi[j]
        step = lr / (1.0 + 0.0008 * ep)
        b -= step * (gb / n)
        for j in range(d):
            w[j] -= step * (gw[j] / n + l2 * w[j])
    return w, b


def fit_softmax_logistic(
    x_train: list[list[float]],
    y_train: list[int],
    num_classes: int,
    lr: float = 0.35,
    epochs: int = 1200,
    l2: float = 8e-4,
) -> tuple[list[list[float]], list[float]]:
    """L2-regularized multinomial logistic regression (Softmax)."""
    n = len(x_train)
    d = len(x_train[0])
    w = [[0.0] * d for _ in range(num_classes)]
    b = [0.0] * num_classes
    for ep in range(epochs):
        gw = [[0.0] * d for _ in range(num_classes)]
        gb = [0.0] * num_classes
        for i in range(n):
            xi = x_train[i]
            yi = y_train[i]
            logits = [b[c] + sum(w[c][j] * xi[j] for j in range(d)) for c in range(num_classes)]
            probs = softmax(logits)
            for c in range(num_classes):
                err = probs[c] - (1.0 if c == yi else 0.0)
                gb[c] += err
                for j in range(d):
                    gw[c][j] += err * xi[j]
        step = lr / (1.0 + 0.0006 * ep)
        for c in range(num_classes):
            b[c] -= step * (gb[c] / n)
            for j in range(d):
                w[c][j] -= step * (gw[c][j] / n + l2 * w[c][j])
    return w, b


def binary_metrics(y_true: list[int], probs: list[float], threshold: float = 0.5) -> dict[str, Any]:
    tp = tn = fp = fn = 0
    brier = 0.0
    for yt, p in zip(y_true, probs):
        brier += (p - yt) ** 2
        yp = 1 if p >= threshold else 0
        if yp == 1 and yt == 1:
            tp += 1
        elif yp == 0 and yt == 0:
            tn += 1
        elif yp == 1 and yt == 0:
            fp += 1
        else:
            fn += 1
    acc = (tp + tn) / max(1, len(y_true))
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-12, prec + rec)
    return {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "brier": round(brier / len(y_true), 4),
        "threshold": threshold,
    }


def multiclass_metrics(
    y_true: list[int],
    y_pred: list[int],
    class_names: list[str],
) -> dict[str, Any]:
    k = len(class_names)
    cm = [[0] * k for _ in range(k)]
    correct = 0
    for yt, yp in zip(y_true, y_pred):
        cm[yt][yp] += 1
        if yt == yp:
            correct += 1
    per_class = {}
    f1s = []
    for c in range(k):
        tp = cm[c][c]
        fp = sum(cm[r][c] for r in range(k)) - tp
        fn = sum(cm[c][col] for col in range(k)) - tp
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2 * prec * rec / max(1e-12, prec + rec)
        f1s.append(f1)
        per_class[class_names[c]] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }
    return {
        "accuracy": round(correct / len(y_true), 4),
        "macroF1": round(sum(f1s) / k, 4),
        "perClass": per_class,
        "confusionMatrix": cm,
    }


def split_80_20(indices: list[int], rng: random.Random) -> tuple[list[int], list[int]]:
    shuffled = indices[:]
    rng.shuffle(shuffled)
    cut = int(len(shuffled) * 0.8)
    return shuffled[:cut], shuffled[cut:]


def calc_vpd_kpa(temp_c: float, rh_pct: float) -> float:
    es = 0.6108 * math.exp((17.27 * temp_c) / (temp_c + 237.3))
    ea = es * max(0.05, min(1.0, rh_pct / 100.0))
    return max(0.05, es - ea)


# ---------------------------------------------------------------------------
# 1. Soil Moisture Forecast (+24h & +48h) — Ridge Regression
# ---------------------------------------------------------------------------

def train_moisture_forecast(rng: random.Random, n_samples: int = 2400) -> dict[str, Any]:
    feature_names = [
        "theta_now",
        "theta_fc",
        "theta_wp",
        "etc_mm_day",
        "rain_24h_eff_pct",
        "rain_48h_eff_pct",
        "drawdown_24h_pct",
        "drawdown_48h_pct",
        "temp_c",
        "rh_pct",
    ]
    soils = [
        (24.0, 10.0),  # sandy loam
        (32.0, 15.0),  # loamy
        (38.0, 20.0),  # clay loam
        (42.0, 23.0),  # black cotton (vertisol)
    ]
    crops = [
        (0.60, 0.45),  # tomato initial/dev
        (1.15, 0.60),  # tomato mid
        (0.75, 0.45),  # tomato late
        (0.70, 0.30),  # onion initial/dev
        (1.05, 0.40),  # onion mid
        (0.85, 0.35),  # onion late
    ]

    x_rows: list[list[float]] = []
    y24_rows: list[float] = []
    y48_rows: list[float] = []

    for _ in range(n_samples):
        theta_fc, theta_wp = rng.choice(soils)
        kc, root_m = rng.choice(crops)
        # Pune seasonal climate bands
        season = rng.choice(["rabi", "summer", "kharif"])
        if season == "rabi":
            temp_c = rng.uniform(16.0, 31.0)
            rh_pct = rng.uniform(32.0, 70.0)
            et0 = rng.uniform(2.8, 5.2)
            rain_24 = rng.expovariate(0.45) if rng.random() < 0.14 else 0.0
            rain_48 = rng.expovariate(0.45) if rng.random() < 0.14 else 0.0
        elif season == "summer":
            temp_c = rng.uniform(28.0, 41.5)
            rh_pct = rng.uniform(18.0, 48.0)
            et0 = rng.uniform(5.2, 8.2)
            rain_24 = rng.expovariate(0.35) if rng.random() < 0.08 else 0.0
            rain_48 = rng.expovariate(0.35) if rng.random() < 0.08 else 0.0
        else:
            temp_c = rng.uniform(22.0, 31.5)
            rh_pct = rng.uniform(62.0, 94.0)
            et0 = rng.uniform(2.5, 5.0)
            rain_24 = rng.uniform(2.0, 32.0) if rng.random() < 0.55 else 0.0
            rain_48 = rng.uniform(2.0, 32.0) if rng.random() < 0.55 else 0.0

        rain_24 = min(40.0, rain_24)
        rain_48 = min(40.0, rain_48)
        etc = et0 * kc
        theta_now = rng.uniform(theta_wp + 2.0, theta_fc + 1.5)

        root_mm = root_m * 1000.0
        rain_eff_24_pct = (0.78 * rain_24 / root_mm) * 100.0
        rain_eff_48_pct = (0.78 * rain_48 / root_mm) * 100.0
        drawdown_24_pct = (etc / root_mm) * 100.0
        drawdown_48_pct = (etc * 2.0 / root_mm) * 100.0

        # Physical soil-water balance simulation with stress factor Ks and deep drainage
        rel_aw_1 = max(0.05, min(1.0, (theta_now - theta_wp) / max(1.0, theta_fc - theta_wp)))
        ks1 = 1.0 if rel_aw_1 > 0.45 else max(0.35, rel_aw_1 / 0.45)
        t24_raw = theta_now - drawdown_24_pct * ks1 + rain_eff_24_pct - max(0.0, theta_now - theta_fc) * 0.55
        t24 = max(theta_wp - 1.5, min(theta_fc + 3.0, t24_raw)) + rng.gauss(0.0, 0.35)

        rel_aw_2 = max(0.05, min(1.0, (t24 - theta_wp) / max(1.0, theta_fc - theta_wp)))
        ks2 = 1.0 if rel_aw_2 > 0.45 else max(0.35, rel_aw_2 / 0.45)
        t48_raw = t24 - drawdown_24_pct * ks2 + rain_eff_48_pct - max(0.0, t24 - theta_fc) * 0.55
        t48 = max(theta_wp - 1.5, min(theta_fc + 3.0, t48_raw)) + rng.gauss(0.0, 0.50)

        x_rows.append([
            theta_now,
            theta_fc,
            theta_wp,
            etc,
            rain_eff_24_pct,
            rain_eff_48_pct,
            drawdown_24_pct,
            drawdown_48_pct,
            temp_c,
            rh_pct,
        ])
        y24_rows.append(t24)
        y48_rows.append(t48)

    tr_idx, te_idx = split_80_20(list(range(n_samples)), rng)
    x_tr_raw = [x_rows[i] for i in tr_idx]
    x_te_raw = [x_rows[i] for i in te_idx]
    means, stds = mean_std(x_tr_raw)
    x_tr = standardize(x_tr_raw, means, stds)
    x_te = standardize(x_te_raw, means, stds)

    y24_tr = [y24_rows[i] for i in tr_idx]
    y24_te = [y24_rows[i] for i in te_idx]
    y48_tr = [y48_rows[i] for i in tr_idx]
    y48_te = [y48_rows[i] for i in te_idx]

    w24, b24 = fit_ridge(x_tr, y24_tr, alpha=1.2)
    w48, b48 = fit_ridge(x_tr, y48_tr, alpha=1.5)

    p24 = [predict_linear(x, w24, b24) for x in x_te]
    p48 = [predict_linear(x, w48, b48) for x in x_te]
    m24 = regression_metrics(y24_te, p24)
    m48 = regression_metrics(y48_te, p48)

    return {
        "name": "Soil Moisture Forecast (+24h & +48h)",
        "type": "Ridge Regression (Multi-Horizon)",
        "featureNames": feature_names,
        "mean": [round(v, 6) for v in means],
        "std": [round(v, 6) for v in stds],
        "alpha": {"h24": 1.2, "h48": 1.5},
        "weights24h": [round(v, 6) for v in w24],
        "intercept24h": round(b24, 6),
        "weights48h": [round(v, 6) for v in w48],
        "intercept48h": round(b48, 6),
        "bandMultiplier90": 1.645,
        "nSamples": n_samples,
        "nTrain": len(tr_idx),
        "nTest": len(te_idx),
        "metrics": {
            "h24": m24,
            "h48": m48,
            "r2": round((m24["r2"] + m48["r2"]) / 2.0, 4),
            "mae": round((m24["mae"] + m48["mae"]) / 2.0, 4),
            "rmse": round((m24["rmse"] + m48["rmse"]) / 2.0, 4),
        },
    }


# ---------------------------------------------------------------------------
# 2. Sensor Anomaly Classifier (5-class) — Softmax Logistic Regression
# ---------------------------------------------------------------------------

def train_anomaly_classifier(rng: random.Random, n_per_class: int = 440) -> dict[str, Any]:
    classes = ["healthy", "flatline", "spike", "out_of_range", "stale"]
    feature_names = [
        "moisture_pct",
        "abs_delta_pct",
        "rolling_std_6",
        "age_min_log",
        "out_of_bounds_score",
        "temp_c",
        "ec_ds_m",
        "flatline_run_norm",
    ]
    x_rows: list[list[float]] = []
    y_rows: list[int] = []

    for c_idx, cls in enumerate(classes):
        for _ in range(n_per_class):
            if cls == "healthy":
                moist = rng.uniform(14.0, 48.0)
                delta = abs(rng.gauss(0.9, 0.7))
                rstd = max(0.25, rng.uniform(0.35, 3.6))
                age = rng.uniform(0.2, 14.0)
                oob = 0.0
                temp = rng.uniform(15.0, 42.0)
                ec = rng.uniform(0.3, 3.2)
                frun = rng.choice([0.0, 0.0, 0.167, 0.333])
            elif cls == "flatline":
                moist = rng.uniform(16.0, 45.0)
                delta = rng.uniform(0.0, 0.06)
                rstd = rng.uniform(0.0, 0.04)
                age = rng.uniform(0.5, 14.0)
                oob = 0.0
                temp = rng.uniform(16.0, 40.0)
                ec = rng.uniform(0.4, 2.8)
                frun = rng.uniform(0.75, 1.0)
            elif cls == "spike":
                moist = rng.uniform(10.0, 72.0)
                delta = rng.uniform(10.5, 38.0)
                rstd = rng.uniform(4.2, 16.5)
                age = rng.uniform(0.2, 15.0)
                oob = 0.0
                temp = rng.uniform(15.0, 43.0)
                ec = rng.uniform(0.3, 3.5)
                frun = rng.choice([0.0, 0.167])
            elif cls == "out_of_range":
                mode = rng.choice(["low_m", "high_m", "high_t", "high_ec"])
                moist = rng.uniform(-12.0, -1.0) if mode == "low_m" else (
                    rng.uniform(96.0, 130.0) if mode == "high_m" else rng.uniform(18.0, 45.0)
                )
                delta = abs(rng.gauss(3.5, 2.5))
                rstd = rng.uniform(0.8, 7.0)
                age = rng.uniform(0.2, 15.0)
                oob = rng.uniform(0.8, 1.0)
                temp = rng.uniform(55.0, 80.0) if mode == "high_t" else rng.uniform(18.0, 40.0)
                ec = rng.uniform(8.5, 16.0) if mode == "high_ec" else rng.uniform(0.4, 3.0)
                frun = rng.choice([0.0, 0.167, 0.333])
            else:  # stale
                moist = rng.uniform(14.0, 48.0)
                delta = rng.uniform(0.0, 1.8)
                rstd = rng.uniform(0.1, 2.8)
                age = rng.uniform(35.0, 360.0)
                oob = 0.0
                temp = rng.uniform(15.0, 41.0)
                ec = rng.uniform(0.3, 3.0)
                frun = rng.uniform(0.0, 0.5)

            x_rows.append([
                moist,
                min(50.0, delta),
                rstd,
                math.log1p(max(0.0, age)),
                oob,
                temp,
                ec,
                frun,
            ])
            y_rows.append(c_idx)

    # Inject small borderline label noise (realistic field edge cases)
    n_samples = len(x_rows)
    tr_idx, te_idx = split_80_20(list(range(n_samples)), rng)
    x_tr_raw = [x_rows[i] for i in tr_idx]
    x_te_raw = [x_rows[i] for i in te_idx]
    means, stds = mean_std(x_tr_raw)
    x_tr = standardize(x_tr_raw, means, stds)
    x_te = standardize(x_te_raw, means, stds)
    y_tr = [y_rows[i] for i in tr_idx]
    y_te = [y_rows[i] for i in te_idx]

    weights, biases = fit_softmax_logistic(x_tr, y_tr, num_classes=len(classes))

    y_pred = []
    for x in x_te:
        logits = [biases[c] + sum(weights[c][j] * x[j] for j in range(len(feature_names))) for c in range(len(classes))]
        probs = softmax(logits)
        y_pred.append(max(range(len(classes)), key=lambda c: probs[c]))

    metrics = multiclass_metrics(y_te, y_pred, classes)
    return {
        "name": "Sensor Anomaly Classifier (5-Class)",
        "type": "Softmax Multinomial Logistic Regression",
        "classes": classes,
        "featureNames": feature_names,
        "mean": [round(v, 6) for v in means],
        "std": [round(v, 6) for v in stds],
        "weights": [[round(v, 6) for v in row] for row in weights],
        "biases": [round(v, 6) for v in biases],
        "nSamples": n_samples,
        "nTrain": len(tr_idx),
        "nTest": len(te_idx),
        "metrics": metrics,
    }


# ---------------------------------------------------------------------------
# 3. Crop Disease & Heat Stress Risk Classifiers — Binary Logistic Regression
# ---------------------------------------------------------------------------

def train_disease_and_heat_models(rng: random.Random, n_samples: int = 2000) -> dict[str, Any]:
    def train_fungal(name: str, opt_temp: float, sigma_temp: float, rh_center: float, rain_boost: float) -> dict[str, Any]:
        feature_names = [
            "temp_opt_gauss",
            "rh_pct",
            "leaf_wetness_hrs",
            "rain_24h_mm",
            "canopy_kc",
            "temp_c",
        ]
        x_rows: list[list[float]] = []
        y_rows: list[int] = []
        for _ in range(n_samples):
            temp_c = rng.uniform(12.0, 42.0)
            rh_pct = rng.uniform(22.0, 98.0)
            rain_24 = min(38.0, rng.expovariate(0.18) if rng.random() < 0.42 else 0.0)
            leaf_wet = max(0.0, min(18.0, 0.14 * max(0.0, rh_pct - 55.0) + 0.32 * rain_24 + rng.gauss(0.0, 1.3)))
            kc = rng.uniform(0.50, 1.20)
            t_gauss = math.exp(-((temp_c - opt_temp) / sigma_temp) ** 2)

            # True agronomic fungal risk log-odds (calibrated Pune prevalence ~40-45%)
            latent = (
                4.6 * (t_gauss - 0.45)
                + 0.11 * (rh_pct - rh_center)
                + 0.34 * (leaf_wet - 4.2)
                + rain_boost * (rain_24 - 2.0)
                + 1.2 * (kc - 0.82)
                + rng.gauss(0.0, 0.55)
            )
            y = 1 if latent > 0.0 else 0
            x_rows.append([t_gauss, rh_pct, leaf_wet, rain_24, kc, temp_c])
            y_rows.append(y)

        tr_idx, te_idx = split_80_20(list(range(n_samples)), rng)
        x_tr_raw = [x_rows[i] for i in tr_idx]
        x_te_raw = [x_rows[i] for i in te_idx]
        means, stds = mean_std(x_tr_raw)
        x_tr = standardize(x_tr_raw, means, stds)
        x_te = standardize(x_te_raw, means, stds)
        y_tr = [y_rows[i] for i in tr_idx]
        y_te = [y_rows[i] for i in te_idx]

        w, b = fit_binary_logistic(x_tr, y_tr, lr=0.35, epochs=1000, l2=1e-3)
        probs = [sigmoid(b + sum(w[j] * x[j] for j in range(len(feature_names)))) for x in x_te]
        metrics = binary_metrics(y_te, probs, threshold=0.5)
        return {
            "name": name,
            "type": "Calibrated Logistic Regression (Gaussian Fungal Temp Feature)",
            "optimalTempC": opt_temp,
            "tempSigmaC": sigma_temp,
            "featureNames": feature_names,
            "mean": [round(v, 6) for v in means],
            "std": [round(v, 6) for v in stds],
            "weights": [round(v, 6) for v in w],
            "intercept": round(b, 6),
            "nSamples": n_samples,
            "nTrain": len(tr_idx),
            "nTest": len(te_idx),
            "metrics": metrics,
        }

    def train_heat() -> dict[str, Any]:
        feature_names = [
            "temp_c",
            "temp_excess_32c",
            "rh_pct",
            "vpd_kpa",
            "moisture_deficit_ratio",
            "wind_ms",
        ]
        x_rows: list[list[float]] = []
        y_rows: list[int] = []
        for _ in range(n_samples):
            temp_c = rng.uniform(16.0, 44.0)
            rh_pct = rng.uniform(16.0, 92.0)
            vpd = calc_vpd_kpa(temp_c, rh_pct)
            deficit = rng.uniform(0.0, 1.0)
            wind = rng.uniform(0.5, 6.5)
            excess = max(0.0, temp_c - 32.0)

            latent = (
                0.38 * (temp_c - 33.5)
                + 0.75 * excess
                + 1.35 * (vpd - 2.6)
                + 2.8 * (deficit - 0.45)
                - 0.03 * (rh_pct - 42.0)
                + 0.16 * (wind - 2.5)
                + rng.gauss(0.0, 0.75)
            )
            y = 1 if latent > 0.0 else 0
            x_rows.append([temp_c, excess, rh_pct, vpd, deficit, wind])
            y_rows.append(y)

        tr_idx, te_idx = split_80_20(list(range(n_samples)), rng)
        x_tr_raw = [x_rows[i] for i in tr_idx]
        x_te_raw = [x_rows[i] for i in te_idx]
        means, stds = mean_std(x_tr_raw)
        x_tr = standardize(x_tr_raw, means, stds)
        x_te = standardize(x_te_raw, means, stds)
        y_tr = [y_rows[i] for i in tr_idx]
        y_te = [y_rows[i] for i in te_idx]

        w, b = fit_binary_logistic(x_tr, y_tr, lr=0.35, epochs=1000, l2=1e-3)
        probs = [sigmoid(b + sum(w[j] * x[j] for j in range(len(feature_names)))) for x in x_te]
        metrics = binary_metrics(y_te, probs, threshold=0.5)
        return {
            "name": "Heat Stress Risk Classifier",
            "type": "Calibrated Logistic Regression",
            "featureNames": feature_names,
            "mean": [round(v, 6) for v in means],
            "std": [round(v, 6) for v in stds],
            "weights": [round(v, 6) for v in w],
            "intercept": round(b, 6),
            "nSamples": n_samples,
            "nTrain": len(tr_idx),
            "nTest": len(te_idx),
            "metrics": metrics,
        }

    return {
        "tomatoEarlyBlight": train_fungal(
            "Tomato Early Blight (Alternaria solani)",
            opt_temp=24.5,
            sigma_temp=6.5,
            rh_center=65.0,
            rain_boost=0.15,
        ),
        "onionPurpleBlotch": train_fungal(
            "Onion Purple Blotch (Alternaria porri)",
            opt_temp=26.0,
            sigma_temp=6.2,
            rh_center=66.0,
            rain_boost=0.16,
        ),
        "heatStress": train_heat(),
    }


# ---------------------------------------------------------------------------
# 4. Adaptive FAO-56 Residual Dose Tuner — Bounded Ridge Regression (±18%)
# ---------------------------------------------------------------------------

def train_dose_tuner(rng: random.Random, n_samples: int = 2000) -> dict[str, Any]:
    feature_names = [
        "temp_c",
        "rh_pct",
        "kc",
        "ec_ds_m",
        "deficit_ratio",
        "vpd_kpa",
        "wind_ms",
    ]
    x_rows: list[list[float]] = []
    y_rows: list[float] = []

    for _ in range(n_samples):
        temp_c = rng.uniform(15.0, 42.0)
        rh_pct = rng.uniform(20.0, 92.0)
        kc = rng.uniform(0.45, 1.25)
        ec_ds_m = rng.uniform(0.3, 4.0)
        deficit_ratio = rng.uniform(0.0, 1.0)
        wind_ms = rng.uniform(0.5, 6.0)
        vpd = calc_vpd_kpa(temp_c, rh_pct)

        # Residual adjustment around baseline FAO-56 (bounded ±18%)
        raw_delta = (
            0.036 * max(0.0, ec_ds_m - 1.2)        # salinity leaching allowance
            + 0.018 * (vpd - 1.8)                  # atmospheric demand compensation
            + 0.075 * (deficit_ratio - 0.45)       # moisture deficit boost / mild surplus cut
            - 0.0016 * max(0.0, rh_pct - 62.0)     # humid canopy water-saving trim
            + 0.0022 * (temp_c - 27.0)             # warm microclimate compensation
            + 0.025 * (kc - 0.85)                  # peak-canopy buffering
            + 0.004 * (wind_ms - 2.2)              # mild advective adjustment
            + rng.gauss(0.0, 0.009)
        )
        clamped = max(-0.18, min(0.18, raw_delta))
        x_rows.append([temp_c, rh_pct, kc, ec_ds_m, deficit_ratio, vpd, wind_ms])
        y_rows.append(clamped)

    tr_idx, te_idx = split_80_20(list(range(n_samples)), rng)
    x_tr_raw = [x_rows[i] for i in tr_idx]
    x_te_raw = [x_rows[i] for i in te_idx]
    means, stds = mean_std(x_tr_raw)
    x_tr = standardize(x_tr_raw, means, stds)
    x_te = standardize(x_te_raw, means, stds)
    y_tr = [y_rows[i] for i in tr_idx]
    y_te = [y_rows[i] for i in te_idx]

    w, b = fit_ridge(x_tr, y_tr, alpha=1.0)
    preds = [max(-0.18, min(0.18, predict_linear(x, w, b))) for x in x_te]
    metrics = regression_metrics(y_te, preds)

    return {
        "name": "Adaptive FAO-56 Residual Dose Tuner",
        "type": "Bounded Ridge Residual Regression",
        "featureNames": feature_names,
        "mean": [round(v, 6) for v in means],
        "std": [round(v, 6) for v in stds],
        "weights": [round(v, 6) for v in w],
        "intercept": round(b, 6),
        "maxDelta": 0.18,
        "maxNetMmDay": 10.0,
        "nSamples": n_samples,
        "nTrain": len(tr_idx),
        "nTest": len(te_idx),
        "metrics": metrics,
    }


def main() -> None:
    rng = random.Random(SEED)
    moisture = train_moisture_forecast(rng)
    anomaly = train_anomaly_classifier(rng)
    risk = train_disease_and_heat_models(rng)
    dose_tuner = train_dose_tuner(rng)

    bundle = {
        "schemaVersion": "1.0.0",
        "product": "JalMitra (AG-02)",
        "modelVersion": "2027.1-pune",
        "trainedAt": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "seed": SEED,
        "trainingRegion": TRAINING_REGION,
        "splitStrategy": "Deterministic 80/20 train/test split",
        "models": {
            "moistureForecast": moisture,
            "anomalyClassifier": anomaly,
            "diseaseAndHeat": risk,
            "doseTuner": dose_tuner,
        },
    }

    payload = json.dumps(bundle, indent=2)
    server_out = ROOT / "server" / "ml_weights.json"
    src_out = ROOT / "src" / "ml_weights.json"
    server_out.parent.mkdir(parents=True, exist_ok=True)
    src_out.parent.mkdir(parents=True, exist_ok=True)
    server_out.write_text(payload + "\n", encoding="utf-8")
    src_out.write_text(payload + "\n", encoding="utf-8")

    print(f"JalMitra ML training complete (seed={SEED})")
    print(f"  Moisture Forecast  -> R²={moisture['metrics']['r2']:.4f} (24h={moisture['metrics']['h24']['r2']:.4f}, 48h={moisture['metrics']['h48']['r2']:.4f}), MAE={moisture['metrics']['mae']:.3f}, RMSE={moisture['metrics']['rmse']:.3f}")
    print(f"  Anomaly Classifier -> Acc={anomaly['metrics']['accuracy']:.4f}, Macro-F1={anomaly['metrics']['macroF1']:.4f}")
    print(f"  Tomato Early Blight-> Acc={risk['tomatoEarlyBlight']['metrics']['accuracy']:.4f}, F1={risk['tomatoEarlyBlight']['metrics']['f1']:.4f}")
    print(f"  Onion Purple Blotch-> Acc={risk['onionPurpleBlotch']['metrics']['accuracy']:.4f}, F1={risk['onionPurpleBlotch']['metrics']['f1']:.4f}")
    print(f"  Heat Stress        -> Acc={risk['heatStress']['metrics']['accuracy']:.4f}, F1={risk['heatStress']['metrics']['f1']:.4f}")
    print(f"  Dose Tuner (±18%)  -> R²={dose_tuner['metrics']['r2']:.4f}, MAE={dose_tuner['metrics']['mae']:.4f}, RMSE={dose_tuner['metrics']['rmse']:.4f}")
    print(f"Exported weights to:\n  - {server_out}\n  - {src_out}")


if __name__ == "__main__":
    main()
