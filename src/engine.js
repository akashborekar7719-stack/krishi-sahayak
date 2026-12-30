/**
 * JalMitra (AG-02) — Precision Agronomy Math Engine (Browser ES Module)
 * Mirrors engine/irrigation_engine.py exactly.
 * Strictly 2 crops: Tomato & Onion.
 */

export const PUNE_RA_BY_MONTH = {
  1: 27.6, 2: 31.4, 3: 35.6, 4: 38.2, 5: 38.9, 6: 38.5,
  7: 38.1, 8: 38.0, 9: 36.2, 10: 32.8, 11: 28.9, 12: 26.6,
};

export const CROP_PROFILES = {
  tomato: {
    id: "tomato",
    nextCrop: "onion",
    kc: { initial: 0.60, vegetative: 0.90, flowering: 1.15, maturity: 0.80 },
    rootMm: 600,
    p: 0.40,
    ky: { initial: 0.45, vegetative: 0.70, flowering: 1.05, maturity: 0.50 },
    valM2: 18,
    soilTargets: { n: [100, 180], p: [35, 70], k: [140, 240], ph: [6.0, 6.8], ecMax: 2.2 },
    diseaseKey: "tomatoEarlyBlight",
  },
  onion: {
    id: "onion",
    nextCrop: "tomato",
    kc: { initial: 0.70, vegetative: 0.95, flowering: 1.05, maturity: 0.75 },
    rootMm: 350,
    p: 0.30,
    ky: { initial: 0.45, vegetative: 0.80, flowering: 1.10, maturity: 0.40 },
    valM2: 14,
    soilTargets: { n: [75, 140], p: [30, 60], k: [60, 120], ph: [6.0, 7.0], ecMax: 2.0 },
    diseaseKey: "onionPurpleBlotch",
  },
};

export const SOIL_PROFILES = {
  sandy_loam: { fc: 24, wp: 10 },
  loam: { fc: 32, wp: 15 },
  clay_loam: { fc: 38, wp: 20 },
  black_cotton: { fc: 42, wp: 23 },
};

export const METHOD_EFFICIENCY = {
  drip: 0.90,
  sprinkler: 0.75,
  flood: 0.55,
};

function r(v, digits = 2) {
  const f = 10 ** digits;
  return Math.round(v * f) / f;
}

export function hargreavesEt0(tMean, tMax, tMin, ra = 28.0) {
  const dt = Math.max(0, tMax - tMin);
  return Math.max(0.5, 0.0023 * (tMean + 17.8) * Math.sqrt(dt) * ra);
}

export function effectiveRainfall(rainMm) {
  const p = Math.max(0, Number(rainMm) || 0);
  if (p < 2) return 0;
  if (p <= 35) return 0.8 * (p - 2);
  return 0.8 * 33 + 0.5 * (p - 35);
}

export function soilWaterParams(soil = "loam", crop = "tomato", stage = "flowering") {
  const sp = SOIL_PROFILES[soil] || SOIL_PROFILES.loam;
  const cp = CROP_PROFILES[crop === "onion" ? "onion" : "tomato"];
  const st = cp.kc[stage] ? stage : "flowering";
  const tawMm = ((sp.fc - sp.wp) / 100) * cp.rootMm;
  const rawMm = tawMm * cp.p;
  const rawMoisturePct = sp.fc - (sp.fc - sp.wp) * cp.p;
  return {
    fc: sp.fc,
    wp: sp.wp,
    rootMm: cp.rootMm,
    p: cp.p,
    kc: cp.kc[st],
    ky: cp.ky[st],
    valM2: cp.valM2,
    tawMm: r(tawMm),
    rawMm: r(rawMm),
    rawMoisturePct: r(rawMoisturePct),
  };
}

export function dailyNetDoseMm({ etcMm, rainMm, currentMoisturePct, fcPct, rootMm, rawMm }) {
  const peffMm = effectiveRainfall(rainMm);
  const deficitMm = Math.max(0, ((fcPct - currentMoisturePct) / 100) * rootMm);
  const projectedDeficitMm = Math.max(0, deficitMm + etcMm - peffMm);
  const netDoseMm = Math.max(
    0,
    Math.min(10.0, Math.max(etcMm - peffMm + 2.0, projectedDeficitMm - 0.65 * rawMm), projectedDeficitMm),
  );
  return {
    peffMm: r(peffMm),
    deficitMm: r(deficitMm),
    projectedDeficitMm: r(projectedDeficitMm),
    netDoseMm: r(netDoseMm),
  };
}

export function spikeSafeEffectiveMoisture(currentPct, history = [], virtualEtPct = 26, fault = "healthy") {
  if (fault === "healthy" && currentPct >= 2 && currentPct <= 65) {
    return { effectiveMoisture: r(currentPct), source: "SENSOR" };
  }
  const h = Array.isArray(history) ? [...history] : [];
  if (h.length > 0 && Math.abs(h[h.length - 1] - currentPct) < 1e-6) h.pop();
  for (let i = h.length - 1; i >= 0; i -= 1) {
    const val = Number(h[i]);
    if (Number.isFinite(val) && val >= 2 && val <= 65) {
      return { effectiveMoisture: r(val), source: "LAST_VALID" };
    }
  }
  return { effectiveMoisture: r(virtualEtPct), source: "VIRTUAL_ET" };
}

/**
 * FAO-33 Fractional Knapsack Deficit Optimizer
 * Ranks by marginal ₹ protected per liter: (Ky * areaM2 * valM2) / demandL
 */
export function optimizeDeficitFao33(plots, budgetRatio = 0.55) {
  const items = [];
  let totalDemandL = 0;
  let totalMaxVal = 0;

  for (const pl of plots) {
    const cp = CROP_PROFILES[pl.crop === "onion" ? "onion" : "tomato"];
    const ky = cp.ky[pl.stage] ?? 0.9;
    const areaM2 = Number(pl.areaM2 || 4000);
    const valM2 = cp.valM2;
    const demandL = Math.max(1, Number(pl.demandMm || 4) * areaM2);
    const valueRs = ky * areaM2 * valM2;
    totalDemandL += demandL;
    totalMaxVal += valueRs;
    items.push({
      id: pl.id,
      name: pl.name || pl.id,
      crop: pl.crop,
      demandL,
      valueRs,
      ky,
      marginalRsPerL: valueRs / demandL,
    });
  }

  const clampedBudget = Math.max(0, Math.min(1, Number(budgetRatio)));
  const budgetL = totalDemandL * clampedBudget;
  let propValue = 0;
  for (const it of items) {
    propValue += it.valueRs * Math.max(0, 1 - it.ky * (1 - clampedBudget));
  }

  let rem = budgetL;
  let optValue = 0;
  const allocations = [];
  const sorted = [...items].sort((a, b) => b.marginalRsPerL - a.marginalRsPerL);
  for (const it of sorted) {
    const give = Math.min(rem, it.demandL);
    rem -= give;
    const frac = give / it.demandL;
    optValue += it.valueRs * Math.max(0, 1 - it.ky * (1 - frac));
    allocations.push({
      id: it.id,
      name: it.name,
      crop: it.crop,
      allocPct: Math.round(frac * 100),
      allocL: Math.round(give),
      demandL: Math.round(it.demandL),
      marginalRsPerL: r(it.marginalRsPerL, 2),
    });
  }

  const optPct = (optValue / Math.max(1, totalMaxVal)) * 100;
  const propPct = (propValue / Math.max(1, totalMaxVal)) * 100;
  return {
    budgetRatio: clampedBudget,
    budgetL: Math.round(budgetL),
    totalDemandL: Math.round(totalDemandL),
    optimalYieldPct: r(optPct, 1),
    proportionalYieldPct: r(propPct, 1),
    gainPct: r(optPct - propPct, 1),
    allocations,
  };
}

export function computeSoilHealth(crop, { n = 135, p = 48, k = 175, ph = 6.5, ec = 1.1 } = {}) {
  const t = CROP_PROFILES[crop === "onion" ? "onion" : "tomato"].soilTargets;
  const scoreRange = (val, lo, hi, pen) => {
    if (val >= lo && val <= hi) return 100;
    const d = val < lo ? lo - val : val - hi;
    return Math.max(15, 100 - d * pen);
  };
  const sn = scoreRange(n, t.n[0], t.n[1], 0.9);
  const sp = scoreRange(p, t.p[0], t.p[1], 1.8);
  const sk = scoreRange(k, t.k[0], t.k[1], 0.6);
  const sph = scoreRange(ph, t.ph[0], t.ph[1], 36);
  const sec = ec <= t.ecMax ? 100 : Math.max(15, 100 - (ec - t.ecMax) * 32);
  const score = Math.round(0.20 * sn + 0.16 * sp + 0.16 * sk + 0.24 * sph + 0.24 * sec);
  return {
    score: Math.max(0, Math.min(100, score)),
    band: score >= 80 ? "optimal" : score >= 60 ? "moderate" : "attention",
    targets: t,
    n, p, k, ph, ec,
  };
}

export function evaluateAutoPumpGate({
  pumpMode,
  autoPilot,
  fault,
  moisturePct,
  fcPct,
  rawMoisturePct,
  rainSkip,
  inCooldown,
}) {
  if (pumpMode !== "AUTO" || !autoPilot) return { trigger: false, state: "manual_mode" };
  if (fault === "out_of_range") return { trigger: false, state: "fault_blocked" };
  if (moisturePct > fcPct + 1.5) return { trigger: false, state: "over_wet_lock" };
  if (rainSkip) return { trigger: false, state: "rain_skip_hold" };
  if (inCooldown) return { trigger: false, state: "cooldown" };
  if (moisturePct <= rawMoisturePct + 0.1) return { trigger: true, state: "auto_starting" };
  return { trigger: false, state: "auto_watching" };
}

export function nextCropRotationInfo(crop, lang = "en") {
  const isOnion = crop === "onion";
  const nextCrop = isOnion ? "tomato" : "onion";
  const copy = {
    en: isOnion
      ? {
          window: "Oct–Nov (Rabi) or Jun–Jul (Kharif)",
          waterBenefit: "Utilizes residual deep moisture after shallow Onion bulbs finish.",
          soilFit: "Deep-rooted Tomato balances nutrient drawdown in Pune loam soils.",
          reason: "Breaks Onion Purple Blotch fungal cycle and stabilizes annual returns.",
        }
      : {
          window: "Nov–Dec (Rabi) or Jan–Feb (Late Rabi)",
          waterBenefit: "Shallower 350mm root zone saves 18–24% irrigation water.",
          soilFit: "Excellent rotation fit for Pune loam & black-cotton plots.",
          reason: "Interrupts Tomato Early Blight cycle and balances N-P-K uptake.",
        },
    hi: isOnion
      ? {
          window: "अक्टू–नव (रबी) या जून–जुल (खरीफ)",
          waterBenefit: "प्याज के बाद गहरी बची नमी का बेहतर उपयोग करता है।",
          soilFit: "गहरी जड़ों वाला टमाटर मिट्टी के पोषक तत्वों को संतुलित करता है।",
          reason: "प्याज का पर्पल ब्लॉच रोग चक्र तोड़कर उपज बढ़ाता है।",
        }
      : {
          window: "नव–दिस (रबी) या जन–फर (पछेती रबी)",
          waterBenefit: "कम गहरी 350mm जड़ों से 18–24% पानी की बचत।",
          soilFit: "पुणे की दोमट व काली मिट्टी के लिए उपयुक्त रोटेशन।",
          reason: "टमाटर के अर्ली ब्लाइट रोग चक्र को तोड़ता है।",
        },
    mr: isOnion
      ? {
          window: "ऑक्टो–नोव्हें (रब्बी) किंवा जून–जुलै (खरीप)",
          waterBenefit: "कांद्यानंतर उरलेल्या खोल ओलाव्याचा उत्तम वापर.",
          soilFit: "खोल मुळांचा टोमॅटो मातीतील अन्नद्रव्ये संतुलित करतो.",
          reason: "जांभळा करपा रोग साखळी तोडून उत्पन्न स्थिर ठेवतो.",
        }
      : {
          window: "नोव्हें–डिसें (रब्बी) किंवा जाने–फेब्रु (उशिरा रब्बी)",
          waterBenefit: "350mm उथळ मुळांमुळे 18–24% पाण्याची बचत.",
          soilFit: "पुण्याच्या पोयटा व काळ्या मातीसाठी उत्तम फेरपालट.",
          reason: "टोमॅटोवरील लवकर येणारा करपा साखळी खंडित करतो.",
        },
  }[lang === "hi" || lang === "mr" ? lang : "en"];

  return { nextCrop, ...copy };
}

export function buildMultiFactorAlerts({
  plot,
  soilHealth,
  tempC,
  rhPct,
  rain24hMm,
  mlDiseaseProb,
  mlAnomaly,
  lang = "en",
}) {
  const alerts = [];
  const t = soilHealth.targets;
  const isOnion = plot.crop === "onion";
  const diseaseName = {
    en: isOnion ? "Purple Blotch" : "Early Blight",
    hi: isOnion ? "पर्पल ब्लॉच" : "अर्ली ब्लाइट",
    mr: isOnion ? "जांभळा करपा" : "लवकर येणारा करपा",
  }[lang === "hi" || lang === "mr" ? lang : "en"];

  if (mlAnomaly && mlAnomaly.label !== "healthy") {
    alerts.push({
      id: `fault-${mlAnomaly.label}`,
      severity: "high",
      category: "sensor",
      mlLabel: mlAnomaly.label,
      mlConfidence: Math.round(mlAnomaly.confidence * 100),
      message: {
        en: `Probe fault (${mlAnomaly.label}, ${Math.round(mlAnomaly.confidence * 100)}% ML confidence) — Auto-Pilot safety lock active.`,
        hi: `सेंसर दोष (${mlAnomaly.label}, ${Math.round(mlAnomaly.confidence * 100)}% विश्वास) — सुरक्षा लॉक सक्रिय।`,
        mr: `सेन्सर दोष (${mlAnomaly.label}, ${Math.round(mlAnomaly.confidence * 100)}% खात्री) — सुरक्षा लॉक सुरू.`,
      }[lang] || `Probe fault: ${mlAnomaly.label}`,
    });
  }
  const sw = soilWaterParams(plot.soil, plot.crop, plot.stage);
  if (plot.moisturePct > sw.fc + 1.5) {
    alerts.push({
      id: "waterlogged",
      severity: "high",
      category: "moisture",
      message: {
        en: `Over-wet lock: ${plot.moisturePct.toFixed(1)}% exceeds FC+1.5% (${(sw.fc + 1.5).toFixed(1)}%). Pause irrigation.`,
        hi: `जलभराव रोक: नमी ${plot.moisturePct.toFixed(1)}% सीमा FC+1.5% से अधिक है।`,
        mr: `पाणी साचण्याची थांब: ओलावा ${plot.moisturePct.toFixed(1)}% FC+1.5% पेक्षा जास्त आहे.`,
      }[lang],
    });
  } else if (plot.moisturePct <= sw.rawMoisturePct + 0.1) {
    alerts.push({
      id: "dry-raw",
      severity: "warn",
      category: "moisture",
      message: {
        en: `Moisture ${plot.moisturePct.toFixed(1)}% reached RAW threshold (${sw.rawMoisturePct.toFixed(1)}%). Irrigation recommended.`,
        hi: `नमी ${plot.moisturePct.toFixed(1)}% RAW सीमा (${sw.rawMoisturePct.toFixed(1)}%) पर पहुंची। सिंचाई आवश्यक।`,
        mr: `ओलावा ${plot.moisturePct.toFixed(1)}% RAW मर्यादेवर (${sw.rawMoisturePct.toFixed(1)}%) पोहोचला.`,
      }[lang],
    });
  }
  if (rain24hMm >= 3.5) {
    alerts.push({
      id: "rain-skip",
      severity: "info",
      category: "weather",
      message: {
        en: `Rain-skip hold: ${rain24hMm.toFixed(1)} mm forecast saves ~${Math.round(effectiveRainfall(rain24hMm) * plot.areaM2 / 10)} L on this plot.`,
        hi: `रेन-स्किप होल्ड: ${rain24hMm.toFixed(1)} mm वर्षा से सिंचाई पानी बचेगा।`,
        mr: `रेन-स्किप होल्ड: ${rain24hMm.toFixed(1)} mm पावसामुळे पाण्याची बचत होईल.`,
      }[lang],
    });
  }
  if (soilHealth.n < t.n[0] || soilHealth.p < t.p[0] || soilHealth.k < t.k[0]) {
    alerts.push({
      id: "npk-low",
      severity: "warn",
      category: "soil",
      message: {
        en: `Low N-P-K (${soilHealth.n}-${soilHealth.p}-${soilHealth.k} vs ${t.n[0]}-${t.p[0]}-${t.k[0]}+ kg/ha). Schedule balanced drip fertigation.`,
        hi: `कम N-P-K (${soilHealth.n}-${soilHealth.p}-${soilHealth.k})। संतुलित ड्रिप फर्टिगेशन दें।`,
        mr: `कमी N-P-K (${soilHealth.n}-${soilHealth.p}-${soilHealth.k}). संतुलित ठिबक फर्टिगेशन द्या.`,
      }[lang],
    });
  }
  if (soilHealth.ph < t.ph[0]) {
    alerts.push({
      id: "ph-acidic",
      severity: "warn",
      category: "soil",
      message: {
        en: `Acidic soil pH ${soilHealth.ph.toFixed(1)} (<${t.ph[0]}). Apply agricultural lime to restore uptake.`,
        hi: `अम्लीय मिट्टी pH ${soilHealth.ph.toFixed(1)}। चूना (lime) मिलाकर संतुलन सुधारें।`,
        mr: `आम्लयुक्त माती pH ${soilHealth.ph.toFixed(1)}. चुना (lime) वापरून समतोल साधा.`,
      }[lang],
    });
  } else if (soilHealth.ph > t.ph[1]) {
    alerts.push({
      id: "ph-alkaline",
      severity: "warn",
      category: "soil",
      message: {
        en: `Alkaline soil pH ${soilHealth.ph.toFixed(1)} (>${t.ph[1]}). Apply gypsum + organic compost.`,
        hi: `क्षारीय मिट्टी pH ${soilHealth.ph.toFixed(1)}। जिप्सम और जैविक खाद डालें।`,
        mr: `अल्कधर्मी माती pH ${soilHealth.ph.toFixed(1)}. जिप्सम व सेंद्रिय खत वापरा.`,
      }[lang],
    });
  }
  if (soilHealth.ec > t.ecMax) {
    alerts.push({
      id: "ec-high",
      severity: "warn",
      category: "soil",
      message: {
        en: `High salinity EC ${soilHealth.ec.toFixed(2)} dS/m (>${t.ecMax}). Schedule a light leaching flush.`,
        hi: `उच्च क्षारता EC ${soilHealth.ec.toFixed(2)} dS/m। हल्का लीचिंग फ्लश चलाएं।`,
        mr: `जास्त क्षारता EC ${soilHealth.ec.toFixed(2)} dS/m. हलका लीचिंग फ्लश द्या.`,
      }[lang],
    });
  }
  if ((rhPct >= 72 && tempC >= 18 && tempC <= 31) || (mlDiseaseProb ?? 0) >= 0.65) {
    const pct = Math.round((mlDiseaseProb ?? 0.72) * 100);
    alerts.push({
      id: "fungal-risk",
      severity: "warn",
      category: "disease",
      message: {
        en: `${diseaseName} fungal risk ${pct}% (${tempC}°C, ${rhPct}% RH). Run drip early morning to keep leaves dry.`,
        hi: `${diseaseName} फफूंद जोखिम ${pct}%। पत्तियां सूखी रखने को सुबह ड्रिप चलाएं।`,
        mr: `${diseaseName} बुरशी धोका ${pct}%. पाने कोरडी ठेवण्यासाठी सकाळी ठिबक द्या.`,
      }[lang],
    });
  }
  if (tempC >= 34) {
    alerts.push({
      id: "heat-stress",
      severity: "warn",
      category: "weather",
      message: {
        en: `Heat stress alert (${tempC.toFixed(1)}°C ≥ 34°C). Split drip runs into cooler dawn/evening windows.`,
        hi: `गर्मी तनाव चेतावनी (${tempC.toFixed(1)}°C)। सिंचाई सुबह/शाम ठंडे समय में बांटें।`,
        mr: `उष्णतेचा ताण (${tempC.toFixed(1)}°C). सिंचन सकाळी किंवा संध्याकाळी द्या.`,
      }[lang],
    });
  }
  return alerts;
}
