/**
 * JalMitra (AG-02) — Offline-Capable Browser ML Inference Engine
 * Bundles trained weights from src/ml_weights.json so all 4 models,
 * FAO-56 math, soil health score, and local tri-language AI Copilot
 * work seamlessly with zero internet connectivity.
 */

let cachedBundle = null;

export async function loadLocalWeights() {
  if (cachedBundle) return cachedBundle;
  const resp = await fetch("./src/ml_weights.json", { cache: "force-cache" });
  if (!resp.ok) throw new Error("Unable to load on-device model weights");
  cachedBundle = await resp.json();
  return cachedBundle;
}

export function getLoadedWeights() {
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

function r(v, digits = 2) {
  const f = 10 ** digits;
  return Math.round(v * f) / f;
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
    ph: r(ph, 2),
    ecDsM: r(ecDsM, 2),
    nKgHa: r(nKgHa, 0),
    pKgHa: r(pKgHa, 0),
    kKgHa: r(kKgHa, 0),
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
    : r(Math.max(2.0, 0.19 * tempC - 0.03 * rhPct + 0.35 * windMs + 0.7), 2);
  const rain24hMm = Math.max(0, Number(input.rain24hMm ?? 0));
  const rain48hMm = Math.max(0, Number(input.rain48hMm ?? 0));
  const efficiency = Math.max(0.55, Math.min(0.95, Number(input.efficiency ?? 0.9)));

  const fc = sp.fc;
  const wp = sp.wp;
  const tawMm = (fc - wp) * 10 * cp.rootDepthM;
  const rawMm = tawMm * cp.depletionP;
  const thetaRaw = fc - (fc - wp) * cp.depletionP;
  const thetaNow = Number.isFinite(Number(input.moisturePct)) ? Number(input.moisturePct) : thetaRaw + 1.8;
  const rootMm = cp.rootDepthM * 1000;
  const deficitMm = Math.max(0, ((fc - thetaNow) / 100) * rootMm);
  const deficitRatio = Math.max(0, Math.min(1, deficitMm / Math.max(1, tawMm)));

  const etcMmDay = et0MmDay * cp.kc;
  const effRainMm = rain24hMm * 0.78;
  const baseNetMm = Math.max(0, Math.min(10.0, etcMmDay - effRainMm + Math.max(0, deficitMm - rawMm) * 0.5));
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
    thetaRaw: r(thetaRaw, 2),
    thetaNow: r(thetaNow, 2),
    tawMm: r(tawMm, 1),
    rawMm: r(rawMm, 1),
    deficitMm: r(deficitMm, 1),
    deficitRatio: r(deficitRatio, 3),
    et0MmDay: r(et0MmDay, 2),
    etcMmDay: r(etcMmDay, 2),
    effRainMm: r(effRainMm, 2),
    baseNetMm: r(baseNetMm, 2),
    grossMm: r(grossMm, 2),
    efficiency,
    tempC,
    rhPct,
    windMs,
    rain24hMm,
    rain48hMm,
  };
}

export function buildModelCard(bundle) {
  const b = bundle || cachedBundle;
  if (!b) return null;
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

export function predictLocal(input = {}, bundle = cachedBundle) {
  if (!bundle) return null;
  const ms = bundle.models;
  const fao = computeFao56Summary(input);
  const ecDsM = Number.isFinite(Number(input.ecDsM)) ? Number(input.ecDsM) : 1.1;

  // 1. Moisture forecast (+24h & +48h)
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
  const mult = mf.bandMultiplier90 || 1.645;
  const band24Pct = r(mult * mf.metrics.h24.rmse, 2);
  const band48Pct = r(mult * mf.metrics.h48.rmse, 2);

  let hoursToRaw = 168;
  if (fao.thetaNow <= fao.thetaRaw) hoursToRaw = 0;
  else if (h24 <= fao.thetaRaw) hoursToRaw = (24 * (fao.thetaNow - fao.thetaRaw)) / Math.max(0.01, fao.thetaNow - h24);
  else if (h48 <= fao.thetaRaw) hoursToRaw = 24 + (24 * (h24 - fao.thetaRaw)) / Math.max(0.01, h24 - h48);
  else {
    const slope = (h48 - h24) / 24;
    if (slope < -0.005) hoursToRaw = Math.min(168, 48 + (h48 - fao.thetaRaw) / Math.abs(slope));
  }

  // 2. Anomaly classifier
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
  for (let i = 1; i < probs.length; i += 1) if (probs[i] > probs[bestIdx]) bestIdx = i;
  const featureContributions = {};
  ac.featureNames.forEach((fname, j) => {
    featureContributions[fname] = r(ac.weights[bestIdx][j] * acXs[j], 3);
  });

  // 3. Disease & heat
  const dh = ms.diseaseAndHeat;
  const leafWet = Math.max(0, Math.min(18, 0.14 * Math.max(0, fao.rhPct - 55) + 0.32 * fao.rain24hMm));
  const vpd = calcVpdKpa(fao.tempC, fao.rhPct);
  const evalFungal = (key) => {
    const fm = dh[key];
    const tGauss = Math.exp(-(((fao.tempC - fm.optimalTempC) / fm.tempSigmaC) ** 2));
    const xs = stdVec([tGauss, fao.rhPct, leafWet, fao.rain24hMm, fao.kc, fao.tempC], fm.mean, fm.std);
    const p = sigmoid(fm.intercept + dot(fm.weights, xs));
    return { probability: r(p, 4), level: riskLevel(p) };
  };
  const hm = dh.heatStress;
  const hXs = stdVec([fao.tempC, Math.max(0, fao.tempC - 32), fao.rhPct, vpd, fao.deficitRatio, fao.windMs], hm.mean, hm.std);
  const pHeat = sigmoid(hm.intercept + dot(hm.weights, hXs));

  // 4. Adaptive dose tuner
  const dt = ms.doseTuner;
  const dtXs = stdVec([fao.tempC, fao.rhPct, fao.kc, ecDsM, fao.deficitRatio, vpd, fao.windMs], dt.mean, dt.std);
  const maxD = Number(dt.maxDelta ?? 0.18);
  const maxNet = Number(dt.maxNetMmDay ?? 10.0);
  const delta = Math.max(-maxD, Math.min(maxD, dt.intercept + dot(dt.weights, dtXs)));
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
    modelVersion: bundle.modelVersion,
    inferenceSource: "on-device",
    timestamp: new Date().toISOString(),
    fao56: fao,
    soilScore,
    moistureForecast: {
      nowPct: r(fao.thetaNow, 2),
      h24Pct: r(h24, 2),
      h48Pct: r(h48, 2),
      band24Pct,
      band48Pct,
      rawThresholdPct: fao.thetaRaw,
      hoursToRaw: r(Math.max(0, hoursToRaw), 1),
    },
    anomaly: {
      label: ac.classes[bestIdx],
      confidence: r(probs[bestIdx], 4),
      probabilities: Object.fromEntries(ac.classes.map((c, i) => [c, r(probs[i], 4)])),
      featureContributions,
    },
    diseaseAndHeat: {
      activeCrop: fao.crop,
      primaryDisease: fao.crop === "onion" ? "onionPurpleBlotch" : "tomatoEarlyBlight",
      tomatoEarlyBlight: evalFungal("tomatoEarlyBlight"),
      onionPurpleBlotch: evalFungal("onionPurpleBlotch"),
      heatStress: { probability: r(pHeat, 4), level: riskLevel(pHeat) },
      vpdKpa: r(vpd, 2),
    },
    doseTuner: {
      baseDoseMm: fao.baseNetMm,
      multiplier: r(1 + delta, 4),
      adjustmentPct: r(delta * 100, 2),
      adjustedDoseMm: r(adjustedDoseMm, 2),
      capped: adjustedDoseMm >= maxNet,
      grossAdjustedMm: r(adjustedDoseMm / fao.efficiency, 2),
    },
  };
}

export function buildLocalAdvice(question, lang, prediction) {
  const q = String(question || "").toLowerCase();
  const safeLang = lang === "hi" || lang === "mr" ? lang : "en";
  const fao = prediction.fao56;
  const mf = prediction.moistureForecast;
  const dt = prediction.doseTuner;
  const dh = prediction.diseaseAndHeat;
  const soil = prediction.soilScore;
  const sign = dt.adjustmentPct >= 0 ? "+" : "";
  const anom = prediction.anomaly || { label: "healthy", confidence: 1 };
  const cropName = {
    en: fao.crop === "onion" ? "Onion" : "Tomato",
    hi: fao.crop === "onion" ? "प्याज" : "टमाटर",
    mr: fao.crop === "onion" ? "कांदा" : "टोमॅटो",
  }[safeLang];

  // Hard pump safety locks — never override
  if (anom.label !== "healthy") {
    if (safeLang === "hi") return `${cropName} प्लॉट पर सेंसर दोष (${anom.label}, ${Math.round(anom.confidence * 100)}%) के कारण सुरक्षा लॉक सक्रिय है। सिंचाई न चलाएं; पहले प्रोब जांचें।`;
    if (safeLang === "mr") return `${cropName} प्लॉटवर सेन्सर दोष (${anom.label}, ${Math.round(anom.confidence * 100)}%) मुळे सुरक्षा लॉक सुरू आहे. सिंचन थांबवा; आधी सेन्सर तपासा.`;
    return `Pump safety lock is active on ${cropName} due to a '${anom.label}' fault (${Math.round(anom.confidence * 100)}% confidence). Check the probe before irrigating (30s pulse cap stays locked).`;
  }
  if (fao.thetaNow > fao.thetaFc + 1.5) {
    if (safeLang === "hi") return `${cropName} नमी ${mf.nowPct}% (FC+1.5% सीमा से ऊपर) है। जलभराव रोक सक्रिय है — आज पानी न दें।`;
    if (safeLang === "mr") return `${cropName} ओलावा ${mf.nowPct}% (FC+1.5% मर्यादेवर) आहे. सुरक्षा थांब सुरू आहे — आज पाणी देऊ नका.`;
    return `Soil moisture is ${mf.nowPct}%, above FC+1.5% (${(fao.thetaFc + 1.5).toFixed(1)}%). Waterlogging safety hold is active — skip irrigation today.`;
  }
  if (fao.rain24hMm >= 3.5) {
    if (safeLang === "hi") return `${fao.rain24hMm} mm बारिश के अनुमान से ${cropName} के लिए रेन-स्किप होल्ड सक्रिय है। आज पंप बंद रखें।`;
    if (safeLang === "mr") return `${fao.rain24hMm} mm पावसाच्या अंदाजामुळे ${cropName} साठी रेन-स्किप होल्ड सुरू आहे. आज पंप बंद ठेवा.`;
    return `Rain-skip hold is active for ${cropName} (${fao.rain24hMm} mm rain forecast). Keep the pump off today.`;
  }
  const nextCropName = {
    en: fao.crop === "onion" ? "Tomato" : "Onion",
    hi: fao.crop === "onion" ? "टमाटर" : "प्याज",
    mr: fao.crop === "onion" ? "टोमॅटो" : "कांदा",
  }[safeLang];
  const pKey = dh.primaryDisease;
  const pRisk = dh[pKey];
  const diseaseName = {
    en: pKey === "onionPurpleBlotch" ? "Onion Purple Blotch" : "Tomato Early Blight",
    hi: pKey === "onionPurpleBlotch" ? "प्याज पर्पल ब्लॉच" : "टमाटर अर्ली ब्लाइट",
    mr: pKey === "onionPurpleBlotch" ? "कांदा जांभळा करपा" : "टोमॅटो लवकर येणारा करपा",
  }[safeLang];

  if (/disease|blight|blotch|fung|leaf|spot|करपा|रोग|फफूंद|बुरशी/.test(q)) {
    if (safeLang === "hi") return `${cropName} के लिए ${diseaseName} जोखिम ${Math.round(pRisk.probability * 100)}% (${pRisk.level}) है और हीट स्ट्रेस ${Math.round(dh.heatStress.probability * 100)}% है। सुबह ड्रिप सिंचाई करें ताकि पत्तियां सूखी रहें।`;
    if (safeLang === "mr") return `${cropName} पिकासाठी ${diseaseName} धोका ${Math.round(pRisk.probability * 100)}% (${pRisk.level}) व उष्णता ताण ${Math.round(dh.heatStress.probability * 100)}% आहे. पाने कोरडी राहण्यासाठी सकाळी ठिबक द्या.`;
    return `${cropName} ${diseaseName} risk is ${Math.round(pRisk.probability * 100)}% (${pRisk.level}), with Heat Stress at ${Math.round(dh.heatStress.probability * 100)}% (${fao.tempC}°C, ${fao.rhPct}% RH). Run drip irrigation early morning to keep leaves dry.`;
  }
  if (/soil|npk|ph|ec|salin|fert|मिट्टी|खत|खाद|माती|क्षार/.test(q)) {
    if (safeLang === "hi") return `${cropName} मिट्टी स्कोर ${soil.score}/100 (${soil.band}): pH ${soil.ph}, EC ${soil.ecDsM} dS/m, NPK ${soil.nKgHa}-${soil.pKgHa}-${soil.kKgHa} kg/ha। AI डोज समायोजन ${sign}${dt.adjustmentPct}% है।`;
    if (safeLang === "mr") return `${cropName} माती आरोग्य स्कोर ${soil.score}/100 (${soil.band}): pH ${soil.ph}, EC ${soil.ecDsM} dS/m, NPK ${soil.nKgHa}-${soil.pKgHa}-${soil.kKgHa} kg/ha. AI डोस समायोजन ${sign}${dt.adjustmentPct}% आहे.`;
    return `${cropName} soil health score is ${soil.score}/100 (${soil.band}): pH ${soil.ph}, EC ${soil.ecDsM} dS/m, NPK ${soil.nKgHa}-${soil.pKgHa}-${soil.kKgHa} kg/ha. ML dose tuner applied ${sign}${dt.adjustmentPct}%.`;
  }
  if (/rotat|next|switch|cycle|रोटेशन|बदल|फेरपालट/.test(q)) {
    if (safeLang === "hi") return `${cropName} के बाद ${nextCropName} रोटेशन मिट्टी के फफूंद रोग चक्र तोड़ता है। 1-टैप स्विच चरण को 'initial' पर रीसेट करके पुराने लक्ष्य साफ करता है।`;
    if (safeLang === "mr") return `${cropName} नंतर ${nextCropName} फेरपालट केल्याने बुरशीजन्य रोग साखळी तुटते. १-टॅप बदलामुळे अवस्था 'initial' वर येते व जुनी उद्दिष्टे साफ होतात.`;
    return `Rotating ${cropName} → ${nextCropName} breaks soil-borne fungal cycles and balances shallow vs deep nutrient uptake. 1-tap switch resets stage to 'initial' and clears old fertility targets.`;
  }
  if (safeLang === "hi") return `${cropName} (Kc=${fao.kc}) के लिए आज शुद्ध पानी ${dt.adjustedDoseMm} mm/दिन (AI ${sign}${dt.adjustmentPct}%)। नमी: ${mf.nowPct}% → ${mf.h24Pct}% (+24h) → ${mf.h48Pct}% (+48h)। RAW तक ~${mf.hoursToRaw} घंटे।`;
  if (safeLang === "mr") return `${cropName} (Kc=${fao.kc}) साठी आज निव्वळ पाणी ${dt.adjustedDoseMm} mm/दिवस (AI ${sign}${dt.adjustmentPct}%). ओलावा: ${mf.nowPct}% → ${mf.h24Pct}% (+24h) → ${mf.h48Pct}% (+48h). RAW पर्यंत ~${mf.hoursToRaw} तास.`;
  return `${cropName} (${fao.stage}, Kc=${fao.kc}): irrigate ${dt.adjustedDoseMm} mm/day net (baseline ${dt.baseDoseMm} mm, ML ${sign}${dt.adjustmentPct}%). Moisture forecast: ${mf.nowPct}% → ${mf.h24Pct}% (+24h) → ${mf.h48Pct}% (+48h); ~${mf.hoursToRaw}h to RAW.`;
}
