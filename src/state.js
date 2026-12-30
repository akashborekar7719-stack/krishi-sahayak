/**
 * JalMitra (AG-02) — State Store, Rotation Logic, Schedule & Fault Scenarios
 * Crops strictly scoped to Tomato and Onion only.
 */

const STORAGE_KEY = "jalmitra_ag02_state_v2";

export const SENSOR_PRESETS = {
  healthy: {
    id: "healthy",
    moisturePct: 26.4,
    absDeltaPct: 0.9,
    rollingStd6: 1.2,
    ageMinutes: 2,
    flatlineRunNorm: 0.0,
    tempC: 29.4,
    ecDsM: 1.15,
    history: [28.6, 28.1, 27.5, 27.2, 26.8, 26.4],
  },
  flatline: {
    id: "flatline",
    moisturePct: 27.0,
    absDeltaPct: 0.0,
    rollingStd6: 0.01,
    ageMinutes: 3,
    flatlineRunNorm: 1.0,
    tempC: 29.1,
    ecDsM: 1.15,
    history: [27.0, 27.0, 27.0, 27.0, 27.0, 27.0],
  },
  spike: {
    id: "spike",
    moisturePct: 58.6,
    absDeltaPct: 29.8,
    rollingStd6: 11.4,
    ageMinutes: 1,
    flatlineRunNorm: 0.0,
    tempC: 30.2,
    ecDsM: 1.2,
    history: [27.6, 27.4, 28.0, 28.4, 28.8, 58.6],
  },
  out_of_range: {
    id: "out_of_range",
    moisturePct: 114.2,
    absDeltaPct: 4.5,
    rollingStd6: 2.8,
    ageMinutes: 2,
    flatlineRunNorm: 0.0,
    tempC: 61.0,
    ecDsM: 9.4,
    history: [29.0, 31.0, 99.0, 108.0, 111.0, 114.2],
  },
  stale: {
    id: "stale",
    moisturePct: 26.9,
    absDeltaPct: 0.5,
    rollingStd6: 0.7,
    ageMinutes: 118,
    flatlineRunNorm: 0.167,
    tempC: 28.9,
    ecDsM: 1.15,
    history: [28.4, 28.0, 27.5, 27.4, 27.1, 26.9],
  },
};

export function defaultWeatherDays() {
  const now = new Date();
  const base = [
    { tempMaxC: 30.2, tempMinC: 14.8, tempMeanC: 22.5, rhPct: 54, rainMm: 0.0, windMs: 2.1, et0MmDay: 4.5, condition: "clear" },
    { tempMaxC: 31.0, tempMinC: 15.2, tempMeanC: 23.1, rhPct: 50, rainMm: 0.0, windMs: 2.3, et0MmDay: 4.8, condition: "clear" },
    { tempMaxC: 29.5, tempMinC: 16.0, tempMeanC: 22.8, rhPct: 62, rainMm: 1.5, windMs: 2.5, et0MmDay: 4.2, condition: "partly_cloudy" },
    { tempMaxC: 28.4, tempMinC: 16.4, tempMeanC: 22.4, rhPct: 69, rainMm: 4.2, windMs: 2.8, et0MmDay: 3.6, condition: "light_rain" },
    { tempMaxC: 29.8, tempMinC: 15.6, tempMeanC: 22.7, rhPct: 58, rainMm: 0.5, windMs: 2.2, et0MmDay: 4.3, condition: "partly_cloudy" },
    { tempMaxC: 31.4, tempMinC: 15.5, tempMeanC: 23.5, rhPct: 48, rainMm: 0.0, windMs: 2.4, et0MmDay: 4.9, condition: "clear" },
    { tempMaxC: 32.0, tempMinC: 16.1, tempMeanC: 24.1, rhPct: 45, rainMm: 0.0, windMs: 2.6, et0MmDay: 5.2, condition: "warm" },
  ];
  return base.map((o, i) => ({
    date: new Date(now.getTime() + i * 86_400_000).toISOString().slice(0, 10),
    ...o,
  }));
}

export function getInitialState() {
  const prefersDark = typeof window !== "undefined" && window.matchMedia?.("(prefers-color-scheme: dark)").matches;
  const defaults = {
    lang: "en",
    theme: prefersDark ? "dark" : "light",
    crop: "tomato",
    stage: "mid",
    soil: "loamy",
    areaAcres: 1.5,
    efficiency: 0.9,
    moisturePct: 26.4,
    tempC: 29.4,
    rhPct: 54,
    windMs: 2.1,
    rain24hMm: 0.0,
    rain48hMm: 0.0,
    et0MmDay: 4.5,
    nKgHa: 185,
    pKgHa: 50,
    kKgHa: 215,
    ph: 6.5,
    ecDsM: 1.15,
    fertilityTargetsCleared: false,
    autoPilot: true,
    lowDataMode: false,
    activeTab: "overview",
    sensorPreset: "healthy",
    alerts: [],
    weatherDays: defaultWeatherDays(),
    whatif: {
      tempC: 32.0,
      rhPct: 46,
      rain24hMm: 0.0,
      ecDsM: 1.15,
      stage: "mid",
      efficiency: 0.9,
    },
    chatMessages: [],
  };
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return defaults;
    const saved = JSON.parse(raw);
    return {
      ...defaults,
      ...saved,
      crop: saved.crop === "onion" ? "onion" : "tomato",
      whatif: { ...defaults.whatif, ...(saved.whatif || {}) },
      weatherDays: Array.isArray(saved.weatherDays) && saved.weatherDays.length === 7
        ? saved.weatherDays
        : defaults.weatherDays,
      alerts: Array.isArray(saved.alerts) ? saved.alerts : [],
      chatMessages: Array.isArray(saved.chatMessages) ? saved.chatMessages.slice(-12) : [],
    };
  } catch {
    return defaults;
  }
}

export function saveState(state) {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify({
      lang: state.lang,
      theme: state.theme,
      crop: state.crop,
      stage: state.stage,
      soil: state.soil,
      areaAcres: state.areaAcres,
      efficiency: state.efficiency,
      moisturePct: state.moisturePct,
      nKgHa: state.nKgHa,
      pKgHa: state.pKgHa,
      kKgHa: state.kKgHa,
      ph: state.ph,
      ecDsM: state.ecDsM,
      fertilityTargetsCleared: state.fertilityTargetsCleared,
      autoPilot: state.autoPilot,
      lowDataMode: state.lowDataMode,
      activeTab: state.activeTab,
      sensorPreset: state.sensorPreset,
      alerts: state.alerts.slice(0, 15),
      whatif: state.whatif,
      chatMessages: state.chatMessages.slice(-10),
    }));
  } catch {
    // Ignore storage quota errors in restricted browsing modes.
  }
}

/**
 * 1-tap Tomato <-> Onion rotation:
 * Switches crop, resets stage strictly to 'initial', and clears old fertility targets.
 */
export function rotateCrop(state) {
  const nextCrop = state.crop === "onion" ? "tomato" : "onion";
  state.crop = nextCrop;
  state.stage = "initial";
  state.whatif.stage = "initial";
  state.fertilityTargetsCleared = true;
  state.nKgHa = 0;
  state.pKgHa = 0;
  state.kKgHa = 0;
  return nextCrop;
}

export function dripDurationMinutes(grossMm, efficiency = 0.9) {
  // Typical Pune drip lateral application rate ~6.5 mm/hr net equivalent
  const rateMmPerHr = 6.5 * Math.max(0.7, efficiency);
  return Math.max(0, Math.round((grossMm / rateMmPerHr) * 60));
}

export function buildSevenDaySchedule(state, kc, doseMultiplier = 1.0) {
  const days = state.weatherDays || defaultWeatherDays();
  return days.map((day, idx) => {
    const etc = day.et0MmDay * kc;
    const effRain = day.rainMm * 0.78;
    const rawNet = Math.max(0, etc - effRain);
    const tuned = Math.min(10.0, rawNet * doseMultiplier);
    const hold = tuned < 0.8 || day.rainMm >= 3.5;
    const doseMm = hold ? 0 : Number(tuned.toFixed(2));
    const grossMm = doseMm / Math.max(0.55, state.efficiency);
    return {
      index: idx,
      date: new Date(`${day.date}T06:00:00`),
      tempMaxC: day.tempMaxC,
      tempMinC: day.tempMinC,
      rhPct: day.rhPct,
      rainMm: day.rainMm,
      et0MmDay: day.et0MmDay,
      etcMmDay: Number(etc.toFixed(2)),
      doseMm,
      durationMin: dripDurationMinutes(grossMm, state.efficiency),
      status: hold ? "hold" : "irrigate",
    };
  });
}
