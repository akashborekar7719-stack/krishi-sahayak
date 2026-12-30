/**
 * JalMitra (AG-02) — Main PWA Application Controller
 * Pure ES Module · Zero inline scripts/styles/handlers (strict CSP safe)
 * Full tri-language EN/HI/MR · Offline-first AI/ML + Live Sync API
 */

import { buildSmsPreviews, formatShortDate, LANGUAGES, TEXT } from "./i18n.js";
import { buildLocalAdvice, buildModelCard, loadLocalWeights, predictLocal } from "./ml.js";
import {
  buildSevenDaySchedule,
  dripDurationMinutes,
  getInitialState,
  rotateCrop,
  saveState,
  SENSOR_PRESETS,
} from "./state.js";
import { renderMoistureTrajectorySvg, renderWeeklyBarsSvg } from "./charts.js";

const state = getInitialState();
let localWeights = null;
let serverOnline = false;
let latestPred = null;
let faoDrawerOpen = false;
let modalOpen = false;
let modelCardData = null;
let pumpTimer = null;
let pumpSecondsLeft = 0;
let toastTimer = null;
let chatBusy = false;

const $app = document.getElementById("app");
const $modalRoot = document.getElementById("modal-root");
const $toastRoot = document.getElementById("toast-root");

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function showToast(message) {
  if (!$toastRoot) return;
  $toastRoot.textContent = message;
  $toastRoot.classList.remove("hidden");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => $toastRoot.classList.add("hidden"), 2800);
}

function applyTheme() {
  document.documentElement.setAttribute("data-theme", state.theme);
  document.documentElement.setAttribute("lang", state.lang);
}

function telemetryPayload(overrides = {}) {
  const sensor = SENSOR_PRESETS[state.sensorPreset] || SENSOR_PRESETS.healthy;
  return {
    crop: state.crop,
    stage: state.stage,
    soil: state.soil,
    efficiency: state.efficiency,
    moisturePct: state.moisturePct,
    tempC: state.tempC,
    rhPct: state.rhPct,
    windMs: state.windMs,
    rain24hMm: state.rain24hMm,
    rain48hMm: state.rain48hMm,
    et0MmDay: state.et0MmDay,
    nKgHa: state.nKgHa,
    pKgHa: state.pKgHa,
    kKgHa: state.kKgHa,
    ph: state.ph,
    ecDsM: state.ecDsM,
    sensor,
    ...overrides,
  };
}

function computePredictionsSync() {
  if (!localWeights) return null;
  latestPred = predictLocal(telemetryPayload(), localWeights);
  return latestPred;
}

async function refreshFromServer() {
  if (state.lowDataMode || !navigator.onLine) {
    serverOnline = false;
    computePredictionsSync();
    return;
  }
  try {
    const [wResp, pResp] = await Promise.all([
      fetch("./api/weather"),
      fetch("./api/ai/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(telemetryPayload()),
      }),
    ]);
    if (wResp.ok) {
      const wd = await wResp.json();
      if (Array.isArray(wd.days) && wd.days.length === 7) {
        state.weatherDays = wd.days;
        state.tempC = Number(wd.days[0].tempMaxC ?? state.tempC);
        state.rhPct = Number(wd.days[0].rhPct ?? state.rhPct);
        state.rain24hMm = Number(wd.days[0].rainMm ?? 0);
        state.rain48hMm = Number(wd.days[1]?.rainMm ?? 0);
        state.et0MmDay = Number(wd.days[0].et0MmDay ?? state.et0MmDay);
        state.windMs = Number(wd.days[0].windMs ?? state.windMs);
      }
    }
    if (pResp.ok) {
      latestPred = await pResp.json();
      serverOnline = true;
    } else {
      serverOnline = false;
      computePredictionsSync();
    }
  } catch {
    serverOnline = false;
    computePredictionsSync();
  }
}

function triggerFaultScenario(presetKey) {
  const t = TEXT[state.lang];
  state.sensorPreset = presetKey;
  if (presetKey === "healthy") {
    computePredictionsSync();
    showToast(t.testReset);
    saveState(state);
    render();
    return;
  }
  const pred = computePredictionsSync();
  const anom = pred?.anomaly || { label: presetKey, confidence: 0.95 };
  const label = t.anomalyClasses[anom.label] || anom.label;
  state.autoPilot = false;
  state.alerts.unshift({
    id: `al_${Date.now()}`,
    preset: presetKey,
    mlLabel: anom.label,
    mlConfidence: Math.round(anom.confidence * 100),
    message: `${label} detected on plot probe (${Math.round(anom.confidence * 100)}% ML confidence) — Auto-Pilot paused.`,
    createdAt: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
    resolved: false,
  });
  state.alerts = state.alerts.slice(0, 12);
  if (pumpTimer) stopPump(false);
  saveState(state);
  render();
}

function startPumpPulse() {
  const t = TEXT[state.lang];
  if (latestPred && latestPred.anomaly.label !== "healthy") {
    showToast(t.pumpLocked);
    return;
  }
  if (pumpTimer) return;
  pumpSecondsLeft = 30;
  render();
  pumpTimer = setInterval(() => {
    pumpSecondsLeft -= 1;
    if (pumpSecondsLeft <= 0) {
      stopPump(true);
      return;
    }
    const prog = document.getElementById("pump-progress");
    const lbl = document.getElementById("pump-countdown");
    if (prog) prog.value = 30 - pumpSecondsLeft;
    if (lbl) lbl.textContent = `${pumpSecondsLeft}s`;
  }, 1000);
}

function stopPump(completed = false) {
  const t = TEXT[state.lang];
  clearInterval(pumpTimer);
  pumpTimer = null;
  pumpSecondsLeft = 0;
  if (completed) showToast(t.pumpDone);
  render();
}

async function openModelCard() {
  modalOpen = true;
  if (!modelCardData) {
    if (!state.lowDataMode && navigator.onLine) {
      try {
        const r = await fetch("./api/ai/model-card");
        if (r.ok) modelCardData = await r.json();
      } catch {
        // Fallback to bundled weights
      }
    }
    if (!modelCardData && localWeights) modelCardData = buildModelCard(localWeights);
  }
  renderModal();
}

function closeModal() {
  modalOpen = false;
  $modalRoot.innerHTML = "";
}

async function submitCopilot(question) {
  const clean = String(question || "").trim();
  if (!clean || chatBusy) return;
  chatBusy = true;
  state.chatMessages.push({ role: "user", text: clean });
  render();

  let reply = "";
  let source = "on-device";
  if (!state.lowDataMode && navigator.onLine) {
    try {
      const resp = await fetch("./api/ai/advise", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question: clean,
          lang: state.lang,
          telemetry: telemetryPayload(),
        }),
      });
      if (resp.ok) {
        const data = await resp.json();
        reply = data.reply;
        source = data.source === "enhanced-ai" ? "enhanced-ai" : "server";
        if (data.prediction) latestPred = data.prediction;
      }
    } catch {
      // Offline graceful fallback below
    }
  }
  if (!reply) {
    const pred = latestPred || computePredictionsSync();
    reply = buildLocalAdvice(clean, state.lang, pred);
    source = "on-device";
  }

  state.chatMessages.push({ role: "ai", text: reply, source });
  chatBusy = false;
  saveState(state);
  render();
  const log = document.getElementById("chat-log");
  if (log) log.scrollTop = log.scrollHeight;
}

function renderHeader(t) {
  const langBtns = LANGUAGES.map(
    (l) => `<button type="button" class="seg-btn ${state.lang === l.code ? "active" : ""}" data-lang="${l.code}" aria-label="${l.full}">${l.label}</button>`,
  ).join("");
  return `
    <header class="site-header">
      <div class="brand-group">
        <div class="brand-mark">
          <img src="assets/icons/favicon.svg" alt="JalMitra icon">
        </div>
        <div class="brand-text">
          <h1>${t.brandTitle}</h1>
          <p>${t.brandSub}</p>
        </div>
      </div>
      <div class="header-controls">
        <div class="seg-group" role="group" aria-label="Language">
          ${langBtns}
        </div>
        <div class="seg-group" role="group" aria-label="Theme">
          <button type="button" class="seg-btn ${state.theme === "light" ? "active" : ""}" data-theme-set="light">${t.themeBright}</button>
          <button type="button" class="seg-btn ${state.theme === "dark" ? "active" : ""}" data-theme-set="dark">${t.themeNight}</button>
        </div>
        <span class="status-pill ${serverOnline ? "" : "offline"}">
          ${serverOnline ? t.modeOnline : t.modeOffline}
        </span>
        <button type="button" class="btn btn-soft btn-sm" data-action="open-model-card">${t.modelCardBtn}</button>
      </div>
    </header>
  `;
}

function renderHero(t, pred, schedule) {
  const cropTile = state.crop === "onion" ? "assets/tiles/onion.jpg" : "assets/tiles/tomato.jpg";
  const cropName = state.crop === "onion" ? t.cropOnion : t.cropTomato;
  const stageName = t.stages[state.stage] || state.stage;
  const dt = pred.doseTuner;
  const mf = pred.moistureForecast;
  const fao = pred.fao56;
  const durMin = dripDurationMinutes(dt.grossAdjustedMm, state.efficiency);
  const nextIrrigate = schedule.find((d) => d.index > 0 && d.status === "irrigate") || schedule[1];
  const faultActive = pred.anomaly.label !== "healthy";

  const pumpHtml = pumpTimer
    ? `<button type="button" class="btn btn-danger" data-action="stop-pump">${t.pumpStop} (<span id="pump-countdown">${pumpSecondsLeft}s</span>)</button>`
    : `<button type="button" class="btn btn-primary" data-action="start-pump" ${faultActive ? "disabled" : ""}>${t.pumpBtn}</button>`;

  const pulseProgressHtml = pumpTimer
    ? `<div>
        <div class="row-wrap muted"><strong>${t.pumpRunning}</strong><span class="spacer"></span><span>${30 - pumpSecondsLeft}s / 30s</span></div>
        <progress id="pump-progress" class="pulse-progress" value="${30 - pumpSecondsLeft}" max="30"></progress>
      </div>`
    : "";

  const faoHtml = faoDrawerOpen
    ? `<div class="clay-inset fao-drawer">
        <div class="fao-item"><span class="muted">ET₀ (Reference)</span><strong>${fao.et0MmDay} mm/day</strong></div>
        <div class="fao-item"><span class="muted">Crop Coefficient (Kc)</span><strong>${fao.kc}</strong></div>
        <div class="fao-item"><span class="muted">ETc (Crop Demand)</span><strong>${fao.etcMmDay} mm/day</strong></div>
        <div class="fao-item"><span class="muted">Field Capacity / WP</span><strong>${fao.thetaFc}% / ${fao.thetaWp}%</strong></div>
        <div class="fao-item"><span class="muted">TAW / RAW</span><strong>${fao.tawMm} / ${fao.rawMm} mm</strong></div>
        <div class="fao-item"><span class="muted">Effective Rain</span><strong>${fao.effRainMm} mm</strong></div>
        <div class="fao-item"><span class="muted">Baseline FAO-56 Net</span><strong>${fao.baseNetMm} mm/day</strong></div>
        <div class="fao-item"><span class="muted">ML Residual Tuner</span><strong>${dt.adjustmentPct >= 0 ? "+" : ""}${dt.adjustmentPct}% (${dt.multiplier}×)</strong></div>
      </div>`
    : "";

  return `
    <section class="clay-card hero-card">
      <div class="hero-top">
        <div class="hero-lead">
          <img src="${cropTile}" alt="${cropName}" class="tile-img tile-hero">
          <div>
            <p class="kicker">${t.heroKicker} · ${formatShortDate(new Date(), state.lang)}</p>
            <h2 class="hero-title">${cropName} — ${stageName}</h2>
            <p class="hero-sub">${t.soils[state.soil]} · ${state.areaAcres} ac · ${faultActive ? t.pumpLocked : t.autoPilotSafety}</p>
          </div>
        </div>
        <div class="hero-actions">
          ${pumpHtml}
          <button type="button" class="btn" data-action="toggle-fao" aria-expanded="${faoDrawerOpen ? "true" : "false"}">${t.faoToggle}</button>
        </div>
      </div>
      ${pulseProgressHtml}
      <div class="kpi-grid">
        <div class="kpi-box">
          <div class="kpi-label">${t.moistureNow}</div>
          <div class="kpi-val">${mf.nowPct.toFixed(1)}%</div>
          <div class="kpi-meta">RAW ${mf.rawThresholdPct.toFixed(1)}%</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label">${t.netDose}</div>
          <div class="kpi-val">${dt.adjustedDoseMm.toFixed(2)} mm</div>
          <div class="kpi-meta">${dt.adjustmentPct >= 0 ? "+" : ""}${dt.adjustmentPct}% ML${dt.capped ? " · CAP" : ""}</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label">${t.runtime}</div>
          <div class="kpi-val">${durMin} min</div>
          <div class="kpi-meta">Gross ${dt.grossAdjustedMm.toFixed(2)} mm</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label">${t.nextRun}</div>
          <div class="kpi-val">${nextIrrigate ? formatShortDate(nextIrrigate.date, state.lang) : "—"}</div>
          <div class="kpi-meta">${t.hoursToRaw}: ~${mf.hoursToRaw}h</div>
        </div>
      </div>
      ${faoHtml}
    </section>
  `;
}

function renderControlRow(t) {
  const nextCropName = state.crop === "onion" ? t.cropTomato : t.cropOnion;
  return `
    <section class="clay-card">
      <div class="control-row">
        <div class="field">
          <label>${t.cropTomato} / ${t.cropOnion}</label>
          <div class="crop-switch">
            <button type="button" class="btn btn-sm ${state.crop === "tomato" ? "btn-primary" : ""}" data-crop="tomato">${t.cropTomato}</button>
            <button type="button" class="btn btn-sm ${state.crop === "onion" ? "btn-primary" : ""}" data-crop="onion">${t.cropOnion}</button>
          </div>
        </div>
        <div class="field">
          <label for="stage-select">${t.stageLabel}</label>
          <select id="stage-select" data-field="stage">
            ${["initial", "development", "mid", "late"].map((s) => `<option value="${s}" ${state.stage === s ? "selected" : ""}>${t.stages[s]}</option>`).join("")}
          </select>
        </div>
        <div class="field">
          <label for="soil-select">${t.soilLabel}</label>
          <select id="soil-select" data-field="soil">
            ${["sandy_loam", "loamy", "clay_loam", "black_cotton"].map((s) => `<option value="${s}" ${state.soil === s ? "selected" : ""}>${t.soils[s]}</option>`).join("")}
          </select>
        </div>
        <div class="field">
          <label for="area-input">${t.areaLabel}</label>
          <input id="area-input" type="number" min="0.1" max="50" step="0.1" value="${state.areaAcres}" data-field="areaAcres">
        </div>
        <div class="field">
          <button type="button" class="btn btn-soft" data-action="rotate-crop">⇄ ${t.rotateBtn} ${nextCropName}</button>
          <p class="rotate-helper">${t.rotateNote}</p>
        </div>
      </div>
    </section>
  `;
}

function renderAlertsCenter(t, pred) {
  const anom = pred.anomaly;
  const anomName = t.anomalyClasses[anom.label] || anom.label;
  const isHealthy = anom.label === "healthy";
  const alertRows = state.alerts.length === 0
    ? `<div class="clay-inset muted">${t.noAlerts}</div>`
    : `<div class="alert-list">
        ${state.alerts.map((al) => `
          <div class="alert-item ${al.resolved ? "resolved" : "fault"}">
            <div>
              <div class="row-wrap">
                <span class="badge ${al.resolved ? "badge-ok" : "badge-high"}">ML: ${t.anomalyClasses[al.mlLabel] || al.mlLabel} (${al.mlConfidence}%)</span>
                <span class="muted">${escapeHtml(al.createdAt)}</span>
              </div>
              <div>${escapeHtml(al.message)}</div>
            </div>
            ${al.resolved
              ? `<span class="badge badge-ok">${t.resolvedBadge}</span>`
              : `<button type="button" class="btn btn-sm" data-resolve-alert="${al.id}">${t.resolveBtn}</button>`}
          </div>
        `).join("")}
      </div>`;

  return `
    <section class="clay-card">
      <div class="alerts-header">
        <div class="alerts-title-group">
          <img src="assets/tiles/alerts.jpg" alt="Smart alerts shield" class="tile-img tile-mini">
          <div>
            <h2>${t.autoPilotTitle}</h2>
            <p>${t.autoPilotSafety} · Probe: <strong>${anomName} (${Math.round(anom.confidence * 100)}%)</strong></p>
          </div>
        </div>
        <button type="button" class="btn btn-sm ${state.autoPilot ? "btn-primary" : ""}" data-action="toggle-autopilot">
          ${state.autoPilot ? t.autoPilotOn : t.autoPilotOff}
        </button>
      </div>
      <div class="test-btn-row">
        <button type="button" class="btn btn-sm" data-fault="flatline">${t.testFlatline}</button>
        <button type="button" class="btn btn-sm" data-fault="spike">${t.testSpike}</button>
        <button type="button" class="btn btn-sm" data-fault="out_of_range">${t.testOob}</button>
        <button type="button" class="btn btn-sm" data-fault="stale">${t.testStale}</button>
        <button type="button" class="btn btn-soft btn-sm" data-fault="healthy" ${isHealthy ? "disabled" : ""}>${t.testReset}</button>
      </div>
      ${alertRows}
    </section>
  `;
}

function renderTabBar(t) {
  const keys = ["overview", "schedule", "anomaly", "whatif", "sms"];
  return `
    <nav class="tab-bar" role="tablist" aria-label="JalMitra sections">
      ${keys.map((k) => `
        <button type="button" role="tab" class="tab-btn ${state.activeTab === k ? "active" : ""}"
          aria-selected="${state.activeTab === k ? "true" : "false"}"
          data-tab="${k}">${t.tabs[k]}</button>
      `).join("")}
    </nav>
  `;
}

function riskBadgeClass(level) {
  if (level === "high") return "badge-high";
  if (level === "moderate") return "badge-warn";
  return "badge-ok";
}

function renderOverviewTab(t, pred) {
  const mf = pred.moistureForecast;
  const dh = pred.diseaseAndHeat;
  const dt = pred.doseTuner;
  const soil = pred.soilScore;
  const nextCropTile = state.crop === "onion" ? "assets/tiles/tomato.jpg" : "assets/tiles/onion.jpg";
  const nextCropName = state.crop === "onion" ? t.cropTomato : t.cropOnion;
  const primaryDiseaseKey = dh.primaryDisease;
  const primaryDiseaseLabel = primaryDiseaseKey === "onionPurpleBlotch" ? t.blotchLabel : t.blightLabel;
  const primaryDisease = dh[primaryDiseaseKey];
  const aiSourceBadge = pred.inferenceSource === "server" ? t.aiBadgeServer : t.aiBadgeOffline;

  const chatHtml = state.chatMessages.length
    ? state.chatMessages.map((m) => `
        <div class="chat-msg ${m.role === "user" ? "user" : "ai"}">
          ${escapeHtml(m.text)}
          ${m.role === "ai" && m.source ? `<div class="muted">${m.source === "on-device" ? t.aiBadgeOffline : t.aiBadgeServer}</div>` : ""}
        </div>
      `).join("")
    : `<div class="muted">${escapeHtml(t.copilotPrompts[0])}</div>`;

  return `
    <div class="overview-grid">
      <div class="stack-sm">
        <article class="clay-card">
          <div class="card-head">
            <div class="card-head-left">
              <img src="assets/tiles/ai.jpg" alt="JalMitra AI" class="tile-img tile-mini">
              <div>
                <h2>${t.aiTitle}</h2>
                <span class="badge ${pred.inferenceSource === "server" ? "badge-ok" : "badge-info"}">${aiSourceBadge} · v${pred.modelVersion}</span>
              </div>
            </div>
            <button type="button" class="btn btn-soft btn-sm" data-action="open-model-card">${t.modelCardBtn}</button>
          </div>
          <div class="kpi-grid">
            <div class="kpi-box">
              <div class="kpi-label">${t.forecast24}</div>
              <div class="kpi-val">${mf.h24Pct.toFixed(1)}%</div>
              <div class="kpi-meta">±${mf.band24Pct.toFixed(1)}% (90% CI)</div>
            </div>
            <div class="kpi-box">
              <div class="kpi-label">${t.forecast48}</div>
              <div class="kpi-val">${mf.h48Pct.toFixed(1)}%</div>
              <div class="kpi-meta">±${mf.band48Pct.toFixed(1)}% (90% CI)</div>
            </div>
            <div class="kpi-box">
              <div class="kpi-label">${t.doseTunerLabel}</div>
              <div class="kpi-val">${dt.adjustmentPct >= 0 ? "+" : ""}${dt.adjustmentPct}%</div>
              <div class="kpi-meta">${dt.adjustedDoseMm.toFixed(2)} mm net</div>
            </div>
          </div>
          <div class="risk-row">
            <div class="risk-chip">
              <span>${primaryDiseaseLabel}</span>
              <strong>${Math.round(primaryDisease.probability * 100)}%</strong>
              <span class="badge ${riskBadgeClass(primaryDisease.level)}">${t.riskLevels[primaryDisease.level]}</span>
            </div>
            <div class="risk-chip">
              <span>${t.heatLabel}</span>
              <strong>${Math.round(dh.heatStress.probability * 100)}%</strong>
              <span class="badge ${riskBadgeClass(dh.heatStress.level)}">${t.riskLevels[dh.heatStress.level]}</span>
            </div>
            <div class="risk-chip">
              <span>VPD</span>
              <strong>${dh.vpdKpa} kPa</strong>
              <span class="badge badge-info">${t.hoursToRaw}: ${mf.hoursToRaw}h</span>
            </div>
          </div>
          <div class="chart-wrap">
            <div class="muted"><strong>${t.trajectoryTitle}</strong></div>
            ${renderMoistureTrajectorySvg(mf, { title: t.trajectoryTitle, aria: t.trajectoryTitle })}
          </div>
        </article>

        <article class="clay-card">
          <div class="card-head">
            <div class="card-head-left">
              <img src="assets/tiles/moisture.jpg" alt="Soil layers" class="tile-img tile-mini">
              <h3>${t.soilHealthTitle}</h3>
            </div>
            <span class="badge ${soil.score >= 80 ? "badge-ok" : soil.score >= 60 ? "badge-warn" : "badge-high"}">${soil.score}/100</span>
          </div>
          ${state.fertilityTargetsCleared
            ? `<div class="clay-inset muted">${t.targetsCleared}</div>`
            : `<div class="kpi-grid">
                <div class="kpi-box"><div class="kpi-label">pH</div><div class="kpi-val">${soil.ph}</div></div>
                <div class="kpi-box"><div class="kpi-label">EC (dS/m)</div><div class="kpi-val">${soil.ecDsM}</div></div>
                <div class="kpi-box"><div class="kpi-label">N-P-K (kg/ha)</div><div class="kpi-val">${soil.nKgHa}-${soil.pKgHa}-${soil.kKgHa}</div></div>
              </div>`}
        </article>
      </div>

      <div class="stack-sm">
        <article class="clay-card">
          <div class="card-head">
            <h3>${t.copilotTitle}</h3>
            <span class="badge badge-info">${serverOnline && !state.lowDataMode ? t.aiBadgeServer : t.aiBadgeOffline}</span>
          </div>
          <div class="prompt-chips">
            ${t.copilotPrompts.map((p) => `<button type="button" class="btn btn-sm" data-prompt="${escapeHtml(p)}">${escapeHtml(p)}</button>`).join("")}
          </div>
          <div id="chat-log" class="chat-log">${chatHtml}</div>
          <form id="copilot-form" class="chat-form">
            <input id="copilot-input" type="text" placeholder="${escapeHtml(t.copilotPlaceholder)}" autocomplete="off">
            <button type="submit" class="btn btn-primary btn-sm" ${chatBusy ? "disabled" : ""}>${t.copilotAsk}</button>
          </form>
        </article>

        <article class="clay-card">
          <div class="card-head">
            <div class="card-head-left">
              <img src="${nextCropTile}" alt="${nextCropName}" class="tile-img tile-mini">
              <div>
                <h3>${t.rotationTitle}</h3>
                <span class="muted">${nextCropName}</span>
              </div>
            </div>
            <button type="button" class="btn btn-soft btn-sm" data-action="rotate-crop">⇄ ${nextCropName}</button>
          </div>
          <p class="muted">${t.rotationDesc}</p>
        </article>
      </div>
    </div>
  `;
}

function renderScheduleTab(t, schedule) {
  return `
    <section class="clay-card">
      <div class="card-head">
        <div class="card-head-left">
          <img src="assets/tiles/weather.jpg" alt="7-day weather" class="tile-img tile-mini">
          <h2>${t.scheduleTitle}</h2>
        </div>
        <span class="badge badge-info">Pune · FAO-56 + ML</span>
      </div>
      <div class="chart-wrap">
        ${renderWeeklyBarsSvg(schedule, state.lang, formatShortDate)}
        <div class="chart-legend">
          <span><span class="dot-swatch swatch-etc"></span>ETc (mm)</span>
          <span><span class="dot-swatch swatch-dose"></span>${t.colDose} (mm)</span>
          <span><span class="dot-swatch swatch-rain"></span>${t.colRain} (mm)</span>
        </div>
      </div>
      <div class="table-scroll">
        <table class="data-table">
          <thead>
            <tr>
              <th>${t.colDate}</th>
              <th>${t.colWeather}</th>
              <th>${t.colRain}</th>
              <th>${t.colEtc}</th>
              <th>${t.colDose}</th>
              <th>${t.colTime}</th>
              <th>${t.colStatus}</th>
            </tr>
          </thead>
          <tbody>
            ${schedule.map((d) => `
              <tr>
                <td><strong>${formatShortDate(d.date, state.lang)}</strong></td>
                <td>${d.tempMaxC.toFixed(1)}° / ${d.rhPct}%</td>
                <td>${d.rainMm.toFixed(1)} mm</td>
                <td>${d.etcMmDay.toFixed(2)} mm</td>
                <td><strong>${d.doseMm.toFixed(2)} mm</strong></td>
                <td>${d.durationMin} min</td>
                <td><span class="badge ${d.status === "irrigate" ? "badge-ok" : "badge-info"}">${d.status === "irrigate" ? t.statusIrrigate : t.statusHold}</span></td>
              </tr>
            `).join("")}
          </tbody>
        </table>
      </div>
    </section>
  `;
}

function renderAnomalyTab(t, pred) {
  const anom = pred.anomaly;
  const preset = SENSOR_PRESETS[state.sensorPreset] || SENSOR_PRESETS.healthy;
  const probRows = Object.entries(anom.probabilities)
    .sort((a, b) => b[1] - a[1])
    .map(([cls, prob]) => {
      const pct = Math.round(prob * 100);
      const isFault = cls !== "healthy" && cls === anom.label;
      return `
        <div class="prob-row">
          <span><strong>${t.anomalyClasses[cls] || cls}</strong></span>
          <svg class="prob-svg" viewBox="0 0 100 10" preserveAspectRatio="none" aria-hidden="true">
            <rect x="0" y="0" width="100" height="10" rx="5" class="prob-track-rect" />
            <rect x="0" y="0" width="${Math.max(1, pct)}" height="10" rx="5" class="prob-fill-rect ${isFault ? "fault" : ""}" />
          </svg>
          <span>${pct}%</span>
        </div>
      `;
    }).join("");

  const contribs = Object.entries(anom.featureContributions)
    .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]))
    .slice(0, 6)
    .map(([k, v]) => `<div class="contrib-chip"><span>${k}</span><strong>${v >= 0 ? "+" : ""}${v}</strong></div>`)
    .join("");

  return `
    <section class="clay-card stack-sm">
      <div class="card-head">
        <h2>${t.anomalyTitle}</h2>
        <span class="badge ${anom.label === "healthy" ? "badge-ok" : "badge-high"}">
          ${t.anomalyClasses[anom.label] || anom.label} · ${Math.round(anom.confidence * 100)}%
        </span>
      </div>
      <div class="prob-list">${probRows}</div>
      <div>
        <h3>${t.contribTitle}</h3>
        <div class="contrib-grid">${contribs}</div>
      </div>
      <div class="clay-inset muted">
        Last 6 readings (% VWC): <strong>${preset.history.map((v) => v.toFixed(1)).join(" → ")}</strong> · Signal age: <strong>${preset.ageMinutes} min</strong> · EC: <strong>${preset.ecDsM} dS/m</strong>
      </div>
    </section>
  `;
}

function renderWhatIfTab(t, pred) {
  const w = state.whatif;
  const simPred = localWeights
    ? predictLocal(telemetryPayload({
        tempC: w.tempC,
        rhPct: w.rhPct,
        rain24hMm: w.rain24hMm,
        ecDsM: w.ecDsM,
        stage: w.stage,
        efficiency: w.efficiency,
      }), localWeights)
    : pred;
  const baseDose = pred.doseTuner.adjustedDoseMm;
  const simDose = simPred.doseTuner.adjustedDoseMm;
  const delta = Number((simDose - baseDose).toFixed(2));
  const sign = delta >= 0 ? "+" : "";

  return `
    <section class="clay-card">
      <div class="card-head">
        <h2>${t.whatifTitle}</h2>
        <span class="badge badge-info">Live FAO-56 + ML</span>
      </div>
      <p class="muted">${t.whatifSub}</p>
      <div class="sim-grid">
        <div class="slider-field">
          <div class="slider-top"><span>Temp (°C)</span><span>${w.tempC.toFixed(1)}°C</span></div>
          <input type="range" min="16" max="42" step="0.5" value="${w.tempC}" data-sim="tempC">
        </div>
        <div class="slider-field">
          <div class="slider-top"><span>Humidity (%)</span><span>${w.rhPct}%</span></div>
          <input type="range" min="20" max="95" step="1" value="${w.rhPct}" data-sim="rhPct">
        </div>
        <div class="slider-field">
          <div class="slider-top"><span>Rain (mm)</span><span>${w.rain24hMm.toFixed(1)} mm</span></div>
          <input type="range" min="0" max="25" step="0.5" value="${w.rain24hMm}" data-sim="rain24hMm">
        </div>
        <div class="slider-field">
          <div class="slider-top"><span>Salinity EC (dS/m)</span><span>${w.ecDsM.toFixed(2)}</span></div>
          <input type="range" min="0.3" max="4.0" step="0.05" value="${w.ecDsM}" data-sim="ecDsM">
        </div>
        <div class="slider-field">
          <div class="slider-top"><span>Drip Efficiency</span><span>${Math.round(w.efficiency * 100)}%</span></div>
          <input type="range" min="0.60" max="0.95" step="0.01" value="${w.efficiency}" data-sim="efficiency">
        </div>
        <div class="field">
          <label for="sim-stage">${t.stageLabel}</label>
          <select id="sim-stage" data-sim="stage">
            ${["initial", "development", "mid", "late"].map((s) => `<option value="${s}" ${w.stage === s ? "selected" : ""}>${t.stages[s]}</option>`).join("")}
          </select>
        </div>
      </div>
      <div class="compare-grid">
        <div class="kpi-box">
          <div class="kpi-label">${t.baselineLabel}</div>
          <div class="kpi-val">${baseDose.toFixed(2)} mm</div>
          <div class="kpi-meta">${dripDurationMinutes(pred.doseTuner.grossAdjustedMm, state.efficiency)} min</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label">${t.simulatedLabel}</div>
          <div class="kpi-val">${simDose.toFixed(2)} mm</div>
          <div class="kpi-meta">${dripDurationMinutes(simPred.doseTuner.grossAdjustedMm, w.efficiency)} min</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label">${t.savingsLabel}</div>
          <div class="kpi-val">${sign}${delta} mm</div>
          <div class="kpi-meta">${t.heatLabel}: ${t.riskLevels[simPred.diseaseAndHeat.heatStress.level]}</div>
        </div>
      </div>
    </section>
  `;
}

function renderSmsTab(t, pred, schedule) {
  const nextIrrigate = schedule.find((d) => d.index > 0 && d.status === "irrigate") || schedule[1];
  const previews = buildSmsPreviews({
    crop: state.crop,
    moisturePct: pred.moistureForecast.nowPct,
    doseMm: pred.doseTuner.adjustedDoseMm,
    durationMin: dripDurationMinutes(pred.doseTuner.grossAdjustedMm, state.efficiency),
    nextDate: nextIrrigate ? nextIrrigate.date : new Date(Date.now() + 86_400_000),
    heatLevel: pred.diseaseAndHeat.heatStress.level,
  });

  return `
    <section class="clay-card stack-sm">
      <div class="card-head">
        <div>
          <h2>${t.smsTitle}</h2>
          <p class="muted">${t.smsSub}</p>
        </div>
        <button type="button" class="btn btn-sm ${state.lowDataMode ? "btn-primary" : ""}" data-action="toggle-lowdata">
          ${t.lowDataToggle}: ${state.lowDataMode ? "ON" : "OFF"}
        </button>
      </div>
      <div class="sms-grid">
        ${["en", "hi", "mr"].map((code) => {
          const p = previews[code];
          return `
            <div class="clay-inset">
              <div class="row-wrap">
                <strong>${code === "en" ? "English" : code === "hi" ? "हिंदी" : "मराठी"}</strong>
                <span class="spacer"></span>
                <span class="badge ${p.fits ? "badge-ok" : "badge-high"}">${p.len}/${p.limit} · ${p.encoding}</span>
              </div>
              <div class="sms-bubble">${escapeHtml(p.text)}</div>
              <button type="button" class="btn btn-sm" data-copy-sms="${escapeHtml(p.text)}">${t.copyBtn}</button>
            </div>
          `;
        }).join("")}
      </div>
      <p class="muted">${t.lowDataDesc}</p>
    </section>
  `;
}

function renderModal() {
  if (!modalOpen || !modelCardData) {
    $modalRoot.innerHTML = "";
    return;
  }
  const t = TEXT[state.lang];
  const ms = modelCardData.models;
  const rows = [
    [ms.moistureForecast.name, ms.moistureForecast.type, ms.moistureForecast.nSamples, `R² ${ms.moistureForecast.metrics.r2} · MAE ${ms.moistureForecast.metrics.mae}`],
    [ms.anomalyClassifier.name, ms.anomalyClassifier.type, ms.anomalyClassifier.nSamples, `Acc ${(ms.anomalyClassifier.metrics.accuracy * 100).toFixed(1)}% · Macro-F1 ${ms.anomalyClassifier.metrics.macroF1}`],
    [ms.diseaseAndHeat.tomatoEarlyBlight.name, ms.diseaseAndHeat.tomatoEarlyBlight.type, ms.diseaseAndHeat.tomatoEarlyBlight.nSamples, `F1 ${ms.diseaseAndHeat.tomatoEarlyBlight.metrics.f1}`],
    [ms.diseaseAndHeat.onionPurpleBlotch.name, ms.diseaseAndHeat.onionPurpleBlotch.type, ms.diseaseAndHeat.onionPurpleBlotch.nSamples, `F1 ${ms.diseaseAndHeat.onionPurpleBlotch.metrics.f1}`],
    [ms.diseaseAndHeat.heatStress.name, ms.diseaseAndHeat.heatStress.type, ms.diseaseAndHeat.heatStress.nSamples, `F1 ${ms.diseaseAndHeat.heatStress.metrics.f1}`],
    [ms.doseTuner.name, ms.doseTuner.type, ms.doseTuner.nSamples, `R² ${ms.doseTuner.metrics.r2} · ±18% cap`],
  ];

  $modalRoot.innerHTML = `
    <div class="modal-backdrop" data-action="close-modal-backdrop">
      <div class="modal-panel" role="dialog" aria-modal="true" aria-labelledby="mc-title">
        <div class="card-head">
          <div>
            <h2 id="mc-title">${t.modalTitle}</h2>
            <p class="muted">${escapeHtml(modelCardData.trainingRegion)} · ${escapeHtml(modelCardData.splitStrategy)} · Seed ${modelCardData.seed}</p>
          </div>
          <button type="button" class="btn btn-sm" data-action="close-modal">${t.modalClose}</button>
        </div>
        <div class="table-scroll">
          <table class="data-table">
            <thead>
              <tr><th>Model</th><th>Method</th><th>Samples</th><th>Held-out Validation</th></tr>
            </thead>
            <tbody>
              ${rows.map(([n, ty, ns, met]) => `<tr><td><strong>${escapeHtml(n)}</strong></td><td>${escapeHtml(ty)}</td><td>${ns}</td><td>${escapeHtml(met)}</td></tr>`).join("")}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  `;
}

function render() {
  const t = TEXT[state.lang];
  const pred = latestPred || computePredictionsSync();
  if (!pred) return;
  const schedule = buildSevenDaySchedule(state, pred.fao56.kc, pred.doseTuner.multiplier);

  let panelHtml = "";
  if (state.activeTab === "overview") panelHtml = renderOverviewTab(t, pred);
  else if (state.activeTab === "schedule") panelHtml = renderScheduleTab(t, schedule);
  else if (state.activeTab === "anomaly") panelHtml = renderAnomalyTab(t, pred);
  else if (state.activeTab === "whatif") panelHtml = renderWhatIfTab(t, pred);
  else panelHtml = renderSmsTab(t, pred, schedule);

  $app.innerHTML = `
    ${renderHeader(t)}
    ${renderHero(t, pred, schedule)}
    ${renderControlRow(t)}
    ${renderAlertsCenter(t, pred)}
    ${renderTabBar(t)}
    <main>${panelHtml}</main>
    <footer class="app-footer">${t.footerNote}</footer>
  `;
  applyTheme();
}

// Delegated click handler (CSP compliant)
document.addEventListener("click", (ev) => {
  const btn = ev.target.closest("button, .modal-backdrop");
  if (!btn) return;
  const t = TEXT[state.lang];

  if (btn.dataset.lang) {
    state.lang = btn.dataset.lang;
    saveState(state);
    render();
    return;
  }
  if (btn.dataset.themeSet) {
    state.theme = btn.dataset.themeSet;
    saveState(state);
    applyTheme();
    render();
    return;
  }
  if (btn.dataset.crop) {
    if (state.crop !== btn.dataset.crop) {
      state.crop = btn.dataset.crop;
      computePredictionsSync();
      saveState(state);
      render();
    }
    return;
  }
  if (btn.dataset.tab) {
    state.activeTab = btn.dataset.tab;
    saveState(state);
    render();
    return;
  }
  if (btn.dataset.fault) {
    triggerFaultScenario(btn.dataset.fault);
    return;
  }
  if (btn.dataset.resolveAlert) {
    const al = state.alerts.find((a) => a.id === btn.dataset.resolveAlert);
    if (al) al.resolved = true;
    saveState(state);
    render();
    return;
  }
  if (btn.dataset.prompt) {
    submitCopilot(btn.dataset.prompt);
    return;
  }
  if (btn.dataset.copySms) {
    navigator.clipboard?.writeText(btn.dataset.copySms).then(() => showToast(t.copiedBtn)).catch(() => showToast(t.copiedBtn));
    return;
  }

  const action = btn.dataset.action;
  if (action === "toggle-fao") {
    faoDrawerOpen = !faoDrawerOpen;
    render();
  } else if (action === "start-pump") {
    startPumpPulse();
  } else if (action === "stop-pump") {
    stopPump(false);
  } else if (action === "rotate-crop") {
    rotateCrop(state);
    computePredictionsSync();
    saveState(state);
    showToast(t.rotatedToast);
    render();
  } else if (action === "toggle-autopilot") {
    state.autoPilot = !state.autoPilot;
    saveState(state);
    render();
  } else if (action === "toggle-lowdata") {
    state.lowDataMode = !state.lowDataMode;
    saveState(state);
    render();
  } else if (action === "open-model-card") {
    openModelCard();
  } else if (action === "close-modal" || (action === "close-modal-backdrop" && ev.target === btn)) {
    closeModal();
  }
});

document.addEventListener("change", (ev) => {
  const el = ev.target;
  if (el.dataset.field) {
    const f = el.dataset.field;
    state[f] = f === "areaAcres" ? Math.max(0.1, Number(el.value) || 1) : el.value;
    computePredictionsSync();
    saveState(state);
    render();
    return;
  }
  if (el.dataset.sim === "stage") {
    state.whatif.stage = el.value;
    saveState(state);
    render();
  }
});

document.addEventListener("input", (ev) => {
  const el = ev.target;
  if (el.dataset.sim && el.dataset.sim !== "stage") {
    state.whatif[el.dataset.sim] = Number(el.value);
    render();
  }
});

document.addEventListener("submit", (ev) => {
  if (ev.target.id === "copilot-form") {
    ev.preventDefault();
    const input = document.getElementById("copilot-input");
    if (input && input.value.trim()) {
      const q = input.value.trim();
      input.value = "";
      submitCopilot(q);
    }
  }
});

async function bootstrap() {
  applyTheme();
  localWeights = await loadLocalWeights();
  computePredictionsSync();
  render();

  if ("serviceWorker" in navigator) {
    navigator.serviceWorker.register("./sw.js").catch(() => {});
  }

  // Upgrade seamlessly with live backend predictions/weather when online
  await refreshFromServer();
  render();
}

bootstrap();
