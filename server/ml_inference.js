/**
 * JalMitra (AG-02) — Server-Side ML Inference & Grounded AI Copilot
 * Uses trained weights from server/ml_weights.json (zero extra dependencies).
 * Supports optional external LLM hook via server-side AI_API_KEY env var
 * with strict deterministic local fallback in EN / HI / MR.
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const WEIGHTS_PATH = path.join(__dirname, "ml_weights.json");

let cachedBundle = null;

export function loadWeights(forceReload = false) {
  if (!cachedBundle || forceReload) {
    cachedBundle = JSON.parse(fs.readFileSync(WEIGHTS_PATH, "utf8"));
  }
  return cachedBundle;
}

function sigmoid(z) {
  if (z >= 0) {
    const ez = Math.exp(-z);
    return 1 / (1 + ez);
  }
  const ez = Math.exp(z);
  return ez / (1 + ez);
}

function softmax(logits) {
  const m = Math.max(...logits);
  const exps = logits.map((v) => Math.exp(v - m));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / sum);
}

function stdVec(raw, means, stds) {
  return raw.map((x, i) => (x - means[i]) / (Math.abs(stds[i]) > 1e-12 ? stds[i] : 1));
}

function dot(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i += 1) s += a[i] * b[i];
  return s;
}

export function calcVpdKpa(tempC, rhPct) {
  const es = 0.6108 * Math.exp((17.27 * tempC) / (tempC + 237.3));
  const ea = es * Math.max(0.05, Math.min(1, rhPct / 100));
  return Math.max(0.05, es - ea);
}

function riskLevel(prob) {
  if (prob >= 0.7) return "high";
  if (prob >= 0.4) return "moderate";
  return "low";
}

function round(val, digits = 2) {
  const f = 10 ** digits;
  return Math.round(val * f) / f;
}

export const CROP_PROFILES = {
  tomato: {
    id: "tomato",
    nextCrop: "onion",
    stages: {
      initial: { kc: 0.6, rootDepthM: 0.3, depletionP: 0.4 },
      development: { kc: 0.85, rootDepthM: 0.45, depletionP: 0.4 },
      mid: { kc: 1.15, rootDepthM: 0.6, depletionP: 0.4 },
      late: { kc: 0.8, rootDepthM: 0.55, depletionP: 0.45 },
    },
    optimalPh: [6.0, 6.8],
    maxEc: 2.5,
  },
  onion: {
    id: "onion",
    nextCrop: "tomato",
    stages: {
      initial: { kc: 0.7, rootDepthM: 0.25, depletionP: 0.3 },
      development: { kc: 0.88, rootDepthM: 0.32, depletionP: 0.3 },
      mid: { kc: 1.05, rootDepthM: 0.4, depletionP: 0.3 },
      late: { kc: 0.85, rootDepthM: 0.35, depletionP: 0.35 },
    },
    optimalPh: [6.0, 7.0],
    maxEc: 1.8,
  },
};

export const SOIL_PROFILES = {
  sandy_loam: { fc: 24, wp: 10 },
  loamy: { fc: 32, wp: 15 },
  clay_loam: { fc: 38, wp: 20 },
  black_cotton: { fc: 42, wp: 23 },
};

export function computeSoilScore({ nKgHa = 180, pKgHa = 48, kKgHa = 210, ph = 6.5, ecDsM = 1.1, crop = "tomato" } = {}) {
  const cp = CROP_PROFILES[crop === "onion" ? "onion" : "tomato"];
  const phScore = ph >= cp.optimalPh[0] && ph <= cp.optimalPh[1]
    ? 100
    : Math.max(25, 100 - Math.min(Math.abs(ph - cp.optimalPh[0]), Math.abs(ph - cp.optimalPh[1])) * 38);
  const ecScore = ecDsM <= 1.2
    ? 100
    : ecDsM <= cp.maxEc
      ? 100 - ((ecDsM - 1.2) / Math.max(0.1, cp.maxEc - 1.2)) * 28
      : Math.max(20, 72 - (ecDsM - cp.maxEc) * 28);
  const nScore = nKgHa >= 140 && nKgHa <= 260 ? 100 : Math.max(35, 100 - Math.abs(nKgHa - 190) * 0.42);
  const pScore = pKgHa >= 35 && pKgHa <= 75 ? 100 : Math.max(40, 100 - Math.abs(pKgHa - 52) * 1.1);
  const kScore = kKgHa >= 160 && kKgHa <= 300 ? 100 : Math.max(40, 100 - Math.abs(kKgHa - 225) * 0.35);

  const score = Math.round(0.24 * phScore + 0.24 * ecScore + 0.2 * nScore + 0.16 * pScore + 0.16 * kScore);
  return {
    score: Math.max(0, Math.min(100, score)),
    ph: round(ph, 2),
    ecDsM: round(ecDsM, 2),
    nKgHa: round(nKgHa, 0),
    pKgHa: round(pKgHa, 0),
    kKgHa: round(kKgHa, 0),
    band: score >= 80 ? "optimal" : score >= 60 ? "moderate" : "attention",
  };
}

export function computeFao56Summary(input = {}) {
  const cropKey = input.crop === "onion" ? "onion" : "tomato";
  const stageKey = CROP_PROFILES[cropKey].stages[input.stage] ? input.stage : "mid";
  const soilKey = SOIL_PROFILES[input.soil] ? input.soil : "loamy";
  const cp = CROP_PROFILES[cropKey].stages[stageKey];
  const sp = SOIL_PROFILES[soilKey];

  const tempC = Number.isFinite(Number(input.tempC)) ? Number(input.tempC) : 29;
  const rhPct = Number.isFinite(Number(input.rhPct)) ? Number(input.rhPct) : 52;
  const windMs = Number.isFinite(Number(input.windMs)) ? Number(input.windMs) : 2.1;
  const et0MmDay = Number.isFinite(Number(input.et0MmDay))
    ? Math.max(1.2, Math.min(10, Number(input.et0MmDay)))
    : round(Math.max(2.0, 0.19 * tempC - 0.03 * rhPct + 0.35 * windMs + 0.7), 2);
  const rain24hMm = Math.max(0, Number(input.rain24hMm ?? 0));
  const rain48hMm = Math.max(0, Number(input.rain48hMm ?? 0));
  const efficiency = Math.max(0.55, Math.min(0.95, Number(input.efficiency ?? 0.9)));

  const fc = Number.isFinite(Number(input.thetaFc)) ? Number(input.thetaFc) : sp.fc;
  const wp = Number.isFinite(Number(input.thetaWp)) ? Number(input.thetaWp) : sp.wp;
  const tawMm = (fc - wp) * 10 * cp.rootDepthM;
  const rawMm = tawMm * cp.depletionP;
  const thetaRaw = fc - (fc - wp) * cp.depletionP;
  const thetaNow = Number.isFinite(Number(input.moisturePct)) ? Number(input.moisturePct) : thetaRaw + 1.8;
  const rootMm = cp.rootDepthM * 1000;
  const currentDeficitMm = Math.max(0, ((fc - thetaNow) / 100) * rootMm);
  const deficitRatio = Math.max(0, Math.min(1, currentDeficitMm / Math.max(1, tawMm)));

  const etcMmDay = et0MmDay * cp.kc;
  const effRainMm = rain24hMm * 0.78;
  const baseNetMm = Math.max(0, Math.min(10.0, etcMmDay - effRainMm + Math.max(0, currentDeficitMm - rawMm) * 0.5));
  const grossMm = baseNetMm / efficiency;

  return {
    crop: cropKey,
    stage: stageKey,
    soil: soilKey,
    kc: cp.kc,
    rootDepthM: cp.rootDepthM,
    depletionP: cp.depletionP,
    thetaFc: fc,
    thetaWp: wp,
    thetaRaw: round(thetaRaw, 2),
    thetaNow: round(thetaNow, 2),
    tawMm: round(tawMm, 1),
    rawMm: round(rawMm, 1),
    deficitMm: round(currentDeficitMm, 1),
    deficitRatio: round(deficitRatio, 3),
    et0MmDay: round(et0MmDay, 2),
    etcMmDay: round(etcMmDay, 2),
    effRainMm: round(effRainMm, 2),
    baseNetMm: round(baseNetMm, 2),
    grossMm: round(grossMm, 2),
    efficiency,
    tempC,
    rhPct,
    windMs,
    rain24hMm,
    rain48hMm,
  };
}

export function getModelCard() {
  const b = loadWeights();
  const ms = b.models;
  return {
    product: b.product,
    modelVersion: b.modelVersion,
    trainedAt: b.trainedAt,
    trainingRegion: b.trainingRegion,
    splitStrategy: b.splitStrategy,
    seed: b.seed,
    models: {
      moistureForecast: {
        name: ms.moistureForecast.name,
        type: ms.moistureForecast.type,
        nSamples: ms.moistureForecast.nSamples,
        nTrain: ms.moistureForecast.nTrain,
        nTest: ms.moistureForecast.nTest,
        metrics: ms.moistureForecast.metrics,
      },
      anomalyClassifier: {
        name: ms.anomalyClassifier.name,
        type: ms.anomalyClassifier.type,
        nSamples: ms.anomalyClassifier.nSamples,
        nTrain: ms.anomalyClassifier.nTrain,
        nTest: ms.anomalyClassifier.nTest,
        metrics: ms.anomalyClassifier.metrics,
      },
      diseaseAndHeat: {
        tomatoEarlyBlight: {
          name: ms.diseaseAndHeat.tomatoEarlyBlight.name,
          type: ms.diseaseAndHeat.tomatoEarlyBlight.type,
          nSamples: ms.diseaseAndHeat.tomatoEarlyBlight.nSamples,
          nTrain: ms.diseaseAndHeat.tomatoEarlyBlight.nTrain,
          nTest: ms.diseaseAndHeat.tomatoEarlyBlight.nTest,
          metrics: ms.diseaseAndHeat.tomatoEarlyBlight.metrics,
        },
        onionPurpleBlotch: {
          name: ms.diseaseAndHeat.onionPurpleBlotch.name,
          type: ms.diseaseAndHeat.onionPurpleBlotch.type,
          nSamples: ms.diseaseAndHeat.onionPurpleBlotch.nSamples,
          nTrain: ms.diseaseAndHeat.onionPurpleBlotch.nTrain,
          nTest: ms.diseaseAndHeat.onionPurpleBlotch.nTest,
          metrics: ms.diseaseAndHeat.onionPurpleBlotch.metrics,
        },
        heatStress: {
          name: ms.diseaseAndHeat.heatStress.name,
          type: ms.diseaseAndHeat.heatStress.type,
          nSamples: ms.diseaseAndHeat.heatStress.nSamples,
          nTrain: ms.diseaseAndHeat.heatStress.nTrain,
          nTest: ms.diseaseAndHeat.heatStress.nTest,
          metrics: ms.diseaseAndHeat.heatStress.metrics,
        },
      },
      doseTuner: {
        name: ms.doseTuner.name,
        type: ms.doseTuner.type,
        nSamples: ms.doseTuner.nSamples,
        nTrain: ms.doseTuner.nTrain,
        nTest: ms.doseTuner.nTest,
        maxDelta: ms.doseTuner.maxDelta,
        maxNetMmDay: ms.doseTuner.maxNetMmDay,
        metrics: ms.doseTuner.metrics,
      },
    },
  };
}

export function runPredictions(input = {}) {
  const b = loadWeights();
  const ms = b.models;
  const fao = computeFao56Summary(input);
  const ecDsM = Number.isFinite(Number(input.ecDsM)) ? Number(input.ecDsM) : 1.1;

  // 1. Moisture forecast (+24h / +48h)
  const mf = ms.moistureForecast;
  const rootMm = Math.max(150, fao.rootDepthM * 1000);
  const mfRaw = [
    fao.thetaNow,
    fao.thetaFc,
    fao.thetaWp,
    fao.etcMmDay,
    ((0.78 * fao.rain24hMm) / rootMm) * 100,
    ((0.78 * fao.rain48hMm) / rootMm) * 100,
    (fao.etcMmDay / rootMm) * 100,
    ((fao.etcMmDay * 2) / rootMm) * 100,
    fao.tempC,
    fao.rhPct,
  ];
  const mfXs = stdVec(mfRaw, mf.mean, mf.std);
  const h24 = Math.max(fao.thetaWp - 2, Math.min(fao.thetaFc + 3.5, mf.intercept24h + dot(mf.weights24h, mfXs)));
  const h48 = Math.max(fao.thetaWp - 2, Math.min(fao.thetaFc + 3.5, mf.intercept48h + dot(mf.weights48h, mfXs)));
  const bandMult = mf.bandMultiplier90 || 1.645;
  const band24Pct = round(bandMult * mf.metrics.h24.rmse, 2);
  const band48Pct = round(bandMult * mf.metrics.h48.rmse, 2);

  let hoursToRaw = 168;
  if (fao.thetaNow <= fao.thetaRaw) {
    hoursToRaw = 0;
  } else if (h24 <= fao.thetaRaw) {
    hoursToRaw = (24 * (fao.thetaNow - fao.thetaRaw)) / Math.max(0.01, fao.thetaNow - h24);
  } else if (h48 <= fao.thetaRaw) {
    hoursToRaw = 24 + (24 * (h24 - fao.thetaRaw)) / Math.max(0.01, h24 - h48);
  } else {
    const slope = (h48 - h24) / 24;
    if (slope < -0.005) hoursToRaw = Math.min(168, 48 + (h48 - fao.thetaRaw) / Math.abs(slope));
  }

  // 2. Anomaly classifier (5-class)
  const ac = ms.anomalyClassifier;
  const sensor = input.sensor || {};
  const mPct = Number.isFinite(Number(sensor.moisturePct)) ? Number(sensor.moisturePct) : fao.thetaNow;
  const absDelta = Math.min(50, Math.abs(Number(sensor.absDeltaPct ?? 0.9)));
  const rStd = Math.max(0, Number(sensor.rollingStd6 ?? 1.1));
  const ageMin = Math.max(0, Number(sensor.ageMinutes ?? 2));
  const flatRun = Math.max(0, Math.min(1, Number(sensor.flatlineRunNorm ?? 0)));
  const sTemp = Number.isFinite(Number(sensor.tempC)) ? Number(sensor.tempC) : fao.tempC;
  const sEc = Number.isFinite(Number(sensor.ecDsM)) ? Number(sensor.ecDsM) : ecDsM;
  const oob = mPct < 0 || mPct > 100 || sTemp < -5 || sTemp > 55 || sEc < 0 || sEc > 8 ? 1 : 0;

  const acXs = stdVec([mPct, absDelta, rStd, Math.log1p(ageMin), oob, sTemp, sEc, flatRun], ac.mean, ac.std);
  const logits = ac.classes.map((_, c) => ac.biases[c] + dot(ac.weights[c], acXs));
  const probs = softmax(logits);
  let bestIdx = 0;
  for (let i = 1; i < probs.length; i += 1) {
    if (probs[i] > probs[bestIdx]) bestIdx = i;
  }
  const featureContributions = {};
  ac.featureNames.forEach((fname, j) => {
    featureContributions[fname] = round(ac.weights[bestIdx][j] * acXs[j], 3);
  });

  // 3. Disease & heat stress
  const dh = ms.diseaseAndHeat;
  const leafWet = Math.max(0, Math.min(18, 0.14 * Math.max(0, fao.rhPct - 55) + 0.32 * fao.rain24hMm));
  const vpd = calcVpdKpa(fao.tempC, fao.rhPct);
  const evalFungal = (key) => {
    const fm = dh[key];
    const tGauss = Math.exp(-(((fao.tempC - fm.optimalTempC) / fm.tempSigmaC) ** 2));
    const xs = stdVec([tGauss, fao.rhPct, leafWet, fao.rain24hMm, fao.kc, fao.tempC], fm.mean, fm.std);
    const p = sigmoid(fm.intercept + dot(fm.weights, xs));
    return { probability: round(p, 4), level: riskLevel(p) };
  };
  const hm = dh.heatStress;
  const hXs = stdVec(
    [fao.tempC, Math.max(0, fao.tempC - 32), fao.rhPct, vpd, fao.deficitRatio, fao.windMs],
    hm.mean,
    hm.std,
  );
  const pHeat = sigmoid(hm.intercept + dot(hm.weights, hXs));

  // 4. Adaptive FAO-56 residual dose tuner (±18%, hard cap 10.0 mm/day)
  const dt = ms.doseTuner;
  const dtXs = stdVec([fao.tempC, fao.rhPct, fao.kc, ecDsM, fao.deficitRatio, vpd, fao.windMs], dt.mean, dt.std);
  const rawDelta = dt.intercept + dot(dt.weights, dtXs);
  const maxD = Number(dt.maxDelta ?? 0.18);
  const maxNet = Number(dt.maxNetMmDay ?? 10.0);
  const delta = Math.max(-maxD, Math.min(maxD, rawDelta));
  const adjustedDoseMm = Math.max(0, Math.min(maxNet, fao.baseNetMm * (1 + delta)));

  const soilScore = computeSoilScore({
    nKgHa: input.nKgHa ?? 180,
    pKgHa: input.pKgHa ?? 48,
    kKgHa: input.kKgHa ?? 210,
    ph: input.ph ?? 6.5,
    ecDsM,
    crop: fao.crop,
  });

  return {
    modelVersion: b.modelVersion,
    inferenceSource: "server",
    timestamp: new Date().toISOString(),
    fao56: fao,
    soilScore,
    moistureForecast: {
      nowPct: round(fao.thetaNow, 2),
      h24Pct: round(h24, 2),
      h48Pct: round(h48, 2),
      band24Pct,
      band48Pct,
      rawThresholdPct: fao.thetaRaw,
      hoursToRaw: round(Math.max(0, hoursToRaw), 1),
    },
    anomaly: {
      label: ac.classes[bestIdx],
      confidence: round(probs[bestIdx], 4),
      probabilities: Object.fromEntries(ac.classes.map((c, i) => [c, round(probs[i], 4)])),
      featureContributions,
    },
    diseaseAndHeat: {
      activeCrop: fao.crop,
      primaryDisease: fao.crop === "onion" ? "onionPurpleBlotch" : "tomatoEarlyBlight",
      tomatoEarlyBlight: evalFungal("tomatoEarlyBlight"),
      onionPurpleBlotch: evalFungal("onionPurpleBlotch"),
      heatStress: { probability: round(pHeat, 4), level: riskLevel(pHeat) },
      vpdKpa: round(vpd, 2),
    },
    doseTuner: {
      baseDoseMm: fao.baseNetMm,
      multiplier: round(1 + delta, 4),
      adjustmentPct: round(delta * 100, 2),
      adjustedDoseMm: round(adjustedDoseMm, 2),
      capped: adjustedDoseMm >= maxNet,
      grossAdjustedMm: round(adjustedDoseMm / fao.efficiency, 2),
    },
  };
}

function buildLocalAdvice({ question = "", lang = "en", prediction }) {
  const q = String(question || "").toLowerCase();
  const safeLang = lang === "hi" || lang === "mr" ? lang : "en";
  const fao = prediction.fao56;
  const mf = prediction.moistureForecast;
  const dt = prediction.doseTuner;
  const dh = prediction.diseaseAndHeat;
  const soil = prediction.soilScore;
  const anom = prediction.anomaly;
  const cropName = {
    en: fao.crop === "onion" ? "Onion" : "Tomato",
    hi: fao.crop === "onion" ? "प्याज" : "टमाटर",
    mr: fao.crop === "onion" ? "कांदा" : "टोमॅटो",
  }[safeLang];
  const nextCropName = {
    en: fao.crop === "onion" ? "Tomato" : "Onion",
    hi: fao.crop === "onion" ? "टमाटर" : "प्याज",
    mr: fao.crop === "onion" ? "टोमॅटो" : "कांदा",
  }[safeLang];
  const primaryDiseaseKey = dh.primaryDisease;
  const primaryRisk = dh[primaryDiseaseKey];
  const diseaseName = {
    en: primaryDiseaseKey === "onionPurpleBlotch" ? "Onion Purple Blotch" : "Tomato Early Blight",
    hi: primaryDiseaseKey === "onionPurpleBlotch" ? "प्याज का पर्पल ब्लॉच" : "टमाटर का अर्ली ब्लाइट",
    mr: primaryDiseaseKey === "onionPurpleBlotch" ? "कांद्यावरील जांभळा करपा" : "टोमॅटोवरील लवकर येणारा करपा",
  }[safeLang];
  const sign = dt.adjustmentPct >= 0 ? "+" : "";
  const isWaterlogged = fao.thetaNow > fao.thetaFc + 1.5;
  const isRainSkip = fao.rain24hMm >= 3.5;
  const isFault = anom.label !== "healthy";

  // Hard pump safety lock guard — never override safety interlocks
  if (isFault) {
    if (safeLang === "hi") {
      return `${cropName} प्लॉट पर सेंसर दोष (${anom.label}, ${Math.round(anom.confidence * 100)}%) के कारण पंप सुरक्षा लॉक सक्रिय है। सिंचाई न चलाएं; पहले प्रोब की जांच करें।`;
    }
    if (safeLang === "mr") {
      return `${cropName} प्लॉटवर सेन्सर दोष (${anom.label}, ${Math.round(anom.confidence * 100)}%) मुळे पंप सुरक्षा लॉक सुरू आहे. सिंचन चालू करू नका; आधी सेन्सर तपासा.`;
    }
    return `Pump safety lock is active on your ${cropName} plot due to a '${anom.label}' sensor fault (${Math.round(anom.confidence * 100)}% confidence). Do not irrigate until the probe is checked (30s pulse cap stays locked).`;
  }
  if (isWaterlogged) {
    if (safeLang === "hi") {
      return `${cropName} मिट्टी की नमी ${mf.nowPct}% है, जो FC+1.5% (${(fao.thetaFc + 1.5).toFixed(1)}%) से ऊपर है — जलभराव सुरक्षा रोक सक्रिय है। आज सिंचाई न करें।`;
    }
    if (safeLang === "mr") {
      return `${cropName} मातीतील ओलावा ${mf.nowPct}% असून तो FC+1.5% (${(fao.thetaFc + 1.5).toFixed(1)}%) पेक्षा जास्त आहे — पाणी साचण्याची सुरक्षा थांब सुरू आहे. आज पाणी देऊ नका.`;
    }
    return `Soil moisture is ${mf.nowPct}%, above the waterlogging limit FC+1.5% (${(fao.thetaFc + 1.5).toFixed(1)}%) for ${cropName}. Safety hold is active — skip irrigation today.`;
  }
  if (isRainSkip) {
    if (safeLang === "hi") {
      return `अगले 24 घंटों में ${fao.rain24hMm} mm बारिश अनुमानित है, इसलिए ${cropName} के लिए रेन-स्किप होल्ड सक्रिय है। आज पंप बंद रखें; +24h अनुमान ${mf.h24Pct}% है।`;
    }
    if (safeLang === "mr") {
      return `पुढील 24 तासांत ${fao.rain24hMm} mm पावसाचा अंदाज असल्याने ${cropName} साठी रेन-स्किप होल्ड सुरू आहे. आज पंप बंद ठेवा; +24h अंदाज ${mf.h24Pct}% आहे.`;
    }
    return `Rain-skip hold is active for ${cropName} with ${fao.rain24hMm} mm rain forecast in 24h. Keep the pump off today; projected moisture is ${mf.h24Pct}% (+24h).`;
  }

  const isDisease = /disease|blight|blotch|fung|leaf|spot|करपा|रोग|फफूंद|ब्लाइट|रोग|बुरशी/.test(q);
  const isSoil = /soil|npk|ph|ec|salin|fert|मिट्टी|खत|खाद|पीएच|माती|क्षार/.test(q);
  const isRotation = /rotat|next crop|switch|cycle|फसल चक्र|बदल|पीक फेरपालट|पुढील पीक/.test(q);
  const isSensor = /sensor|fault|anomaly|flat|spike|stale|सेंसर|खराब|दोष|त्रुटी/.test(q);

  if (isDisease) {
    if (safeLang === "hi") {
      return `${cropName} के लिए ${diseaseName} जोखिम ${Math.round(primaryRisk.probability * 100)}% (${primaryRisk.level}) है और हीट स्ट्रेस ${Math.round(dh.heatStress.probability * 100)}% है। अभी तापमान ${fao.tempC}°C और नमी ${fao.rhPct}% है। ड्रिप सिंचाई सुबह ही चलाएं ताकि पत्तियां सूखी रहें, और जोखिम बढ़ने पर हवा का बहाव बनाए रखें।`;
    }
    if (safeLang === "mr") {
      return `${cropName} पिकासाठी ${diseaseName} धोका ${Math.round(primaryRisk.probability * 100)}% (${primaryRisk.level}) असून उष्णतेचा ताण ${Math.round(dh.heatStress.probability * 100)}% आहे. तापमान ${fao.tempC}°C व आर्द्रता ${fao.rhPct}% आहे. पाने कोरडी राहण्यासाठी ठिबक सिंचन सकाळी द्या व रोग वाढल्यास वेळेवर प्रतिबंधक फवारणीचा सल्ला घ्या.`;
    }
    return `For ${cropName}, ${diseaseName} risk is ${Math.round(primaryRisk.probability * 100)}% (${primaryRisk.level}) and Heat Stress is ${Math.round(dh.heatStress.probability * 100)}% at ${fao.tempC}°C and ${fao.rhPct}% RH. Run drip irrigation early in the morning to keep foliage dry, and avoid overhead wetting during humid spells.`;
  }

  if (isSoil) {
    if (safeLang === "hi") {
      return `${cropName} प्लॉट का मिट्टी स्वास्थ्य स्कोर ${soil.score}/100 (${soil.band}) है। pH: ${soil.ph}, EC: ${soil.ecDsM} dS/m, N-P-K: ${soil.nKgHa}-${soil.pKgHa}-${soil.kKgHa} kg/ha। AI डोज समायोजन ${sign}${dt.adjustmentPct}% है (EC संतुलन सहित)।`;
    }
    if (safeLang === "mr") {
      return `${cropName} प्लॉटचा माती आरोग्य स्कोर ${soil.score}/100 (${soil.band}) आहे. pH: ${soil.ph}, EC: ${soil.ecDsM} dS/m, N-P-K: ${soil.nKgHa}-${soil.pKgHa}-${soil.kKgHa} kg/ha. AI डोस समायोजन ${sign}${dt.adjustmentPct}% आहे (क्षारता संतुलनासह).`;
    }
    return `Your ${cropName} soil health score is ${soil.score}/100 (${soil.band}): pH ${soil.ph}, EC ${soil.ecDsM} dS/m, and NPK ${soil.nKgHa}-${soil.pKgHa}-${soil.kKgHa} kg/ha. The adaptive dose tuner applied ${sign}${dt.adjustmentPct}% to balance salinity leaching and atmospheric demand.`;
  }

  if (isRotation) {
    if (safeLang === "hi") {
      return `वर्तमान ${cropName} फसल के बाद ${nextCropName} की फसल अदला-बदली (रोटेशन) मिट्टी के पोषक तत्वों को संतुलित करती है और फफूंद रोग चक्र को तोड़ती है। 1-टैप स्विच करने पर चरण स्वतः 'initial' पर रीसेट होता है और पुराने उर्वरक लक्ष्य साफ हो जाते हैं।`;
    }
    if (safeLang === "mr") {
      return `सध्याच्या ${cropName} पिकापुढे ${nextCropName} पिकाची फेरपालट केल्याने जमिनीतील अन्नद्रव्ये संतुलित राहतात व बुरशीजन्य रोग साखळी तुटते. १-टॅप बदलामुळे अवस्था आपोआप 'initial' वर रीसेट होते आणि जुनी खत उद्दिष्टे पुसली जातात.`;
    }
    return `Rotating from ${cropName} to ${nextCropName} breaks soil-borne fungal disease cycles and balances root-zone nutrient uptake between deep-feeding Tomato and shallow-rooted Onion. Using 1-tap switch resets stage to 'initial' and clears old fertility targets.`;
  }

  if (isSensor) {
    if (safeLang === "hi") {
      return `सेंसर जांच परिणाम: ${anom.label} (${Math.round(anom.confidence * 100)}% विश्वास)। यदि दोष दिखे तो ऑटो-पायलट सुरक्षित रूप से रुक जाता है ताकि पानी की बर्बादी न हो।`;
    }
    if (safeLang === "mr") {
      return `सेन्सर तपासणी निकाल: ${anom.label} (${Math.round(anom.confidence * 100)}% खात्री). दोष आढळल्यास पाण्याचा अपव्यय टाळण्यासाठी ऑटो-पायलट सुरक्षितपणे थांबतो.`;
    }
    return `Sensor anomaly check reports '${anom.label}' at ${Math.round(anom.confidence * 100)}% confidence. Auto-Pilot automatically pauses automated runs if a fault is detected to prevent over-watering or dry runs.`;
  }

  // Default: watering / irrigation advisory grounded in FAO-56 + ML forecast
  if (safeLang === "hi") {
    return `${cropName} (चरण: ${fao.stage}, Kc=${fao.kc}) के लिए आज अनुशंसित शुद्ध पानी ${dt.adjustedDoseMm} mm/दिन है (बेस FAO-56: ${dt.baseDoseMm} mm, AI समायोजन: ${sign}${dt.adjustmentPct}%)। मिट्टी की नमी अभी ${mf.nowPct}% है → +24h: ${mf.h24Pct}% → +48h: ${mf.h48Pct}%। RAW सीमा तक ~${mf.hoursToRaw} घंटे।`;
  }
  if (safeLang === "mr") {
    return `${cropName} (अवस्था: ${fao.stage}, Kc=${fao.kc}) साठी आज शिफारस केलेले निव्वळ पाणी ${dt.adjustedDoseMm} mm/दिवस आहे (मूळ FAO-56: ${dt.baseDoseMm} mm, AI समायोजन: ${sign}${dt.adjustmentPct}%). ओलावा आता ${mf.nowPct}% → +24h: ${mf.h24Pct}% → +48h: ${mf.h48Pct}%. RAW सीमेपर्यंत ~${mf.hoursToRaw} तास.`;
  }
  return `For ${cropName} (${fao.stage} stage, Kc=${fao.kc}, ETc=${fao.etcMmDay} mm/day), today's recommended net irrigation is ${dt.adjustedDoseMm} mm/day (baseline FAO-56: ${dt.baseDoseMm} mm, ML tuner: ${sign}${dt.adjustmentPct}%). Soil moisture is projected ${mf.nowPct}% → ${mf.h24Pct}% (+24h) → ${mf.h48Pct}% (+48h), reaching RAW (${mf.rawThresholdPct}%) in ~${mf.hoursToRaw}h.`;
}

export async function adviseFarmer(payload = {}) {
  const lang = payload.lang === "hi" || payload.lang === "mr" ? payload.lang : "en";
  const question = String(payload.question || "").trim();
  const prediction = runPredictions(payload.telemetry || payload);
  const localReply = buildLocalAdvice({ question, lang, prediction });

  const apiKey = process.env.AI_API_KEY;
  if (!apiKey) {
    return {
      reply: localReply,
      source: "local-grounded",
      lang,
      prediction,
    };
  }

  // Optional external LLM hook (server-side only; zero secret exposure to client)
  const apiUrl = process.env.AI_API_URL || "https://api.openai.com/v1/chat/completions";
  const model = process.env.AI_MODEL || "gpt-4o-mini";
  const langLabel = lang === "hi" ? "Hindi (Devanagari)" : lang === "mr" ? "Marathi (Devanagari)" : "English";
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 6000);
  try {
    const resp = await fetch(apiUrl, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${apiKey}`,
      },
      body: JSON.stringify({
        model,
        temperature: 0.25,
        max_tokens: 220,
        messages: [
          {
            role: "system",
            content:
              `You are JalMitra AI, a concise, farmer-friendly agronomy assistant for Pune/Maharashtra farms growing ONLY Tomato and Onion. ` +
              `Always reply in the requested language (${langLabel}; \`en\`, \`hi\` Devanagari, or \`mr\` Devanagari). ` +
              `Ground every recommendation strictly in the provided live plot JSON (crop, stage, moisture %, RAW/FC, rain forecast, ET0/ETc, NPK/pH/EC soil score, and ML forecast/disease/anomaly predictions). ` +
              `Never override pump safety locks (out-of-range sensor fault, waterlogging above FC+1.5%, rain-skip hold, or 30s pulse safety cap). ` +
              `Keep answers under 3 short sentences, practical, and free of cloud/database brand names.`,
          },
          {
            role: "user",
            content: JSON.stringify({ question, telemetry: prediction }),
          },
        ],
      }),
      signal: controller.signal,
    });
    clearTimeout(timer);
    if (!resp.ok) throw new Error(`LLM status ${resp.status}`);
    const data = await resp.json();
    const reply = data?.choices?.[0]?.message?.content?.trim();
    if (!reply) throw new Error("Empty LLM reply");
    return {
      reply,
      source: "enhanced-ai",
      lang,
      prediction,
    };
  } catch {
    clearTimeout(timer);
    return {
      reply: localReply,
      source: "local-grounded",
      lang,
      prediction,
    };
  }
}
