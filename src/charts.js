/**
 * JalMitra (AG-02) — Accessible Inline SVG Chart Renderers
 * Zero external charting libraries. Non-overlapping labels & ARIA descriptions.
 */

export function renderMoistureTrajectorySvg(forecast, labels = {}) {
  const now = Number(forecast.nowPct ?? 26);
  const h24 = Number(forecast.h24Pct ?? 24);
  const h48 = Number(forecast.h48Pct ?? 22);
  const b24 = Number(forecast.band24Pct ?? 1.0);
  const b48 = Number(forecast.band48Pct ?? 1.3);
  const raw = Number(forecast.rawThresholdPct ?? 23);

  const w = 440;
  const h = 195;
  const padL = 46;
  const padR = 30;
  const padT = 22;
  const padB = 34;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  const allVals = [now, h24 + b24, h24 - b24, h48 + b48, h48 - b48, raw];
  const minY = Math.max(0, Math.floor((Math.min(...allVals) - 2.5) / 2) * 2);
  const maxY = Math.min(60, Math.ceil((Math.max(...allVals) + 2.5) / 2) * 2);
  const spanY = Math.max(6, maxY - minY);

  const x0 = padL;
  const x1 = padL + plotW * 0.5;
  const x2 = padL + plotW;
  const yOf = (val) => Number((padT + ((maxY - val) / spanY) * plotH).toFixed(1));

  const yNow = yOf(now);
  const y24 = yOf(h24);
  const y48 = yOf(h48);
  const y24Hi = yOf(h24 + b24);
  const y24Lo = yOf(h24 - b24);
  const y48Hi = yOf(h48 + b48);
  const y48Lo = yOf(h48 - b48);
  const yRaw = yOf(raw);

  // Place RAW label carefully above or below dashed line to avoid overlapping forecast dots
  const rightDotNearRaw = Math.abs(y48 - yRaw) < 16;
  const rawLabelY = rightDotNearRaw ? Math.max(padT + 10, yRaw - 10) : Math.min(h - padB - 4, yRaw - 6);
  const rawLabelAnchor = "end";

  // Grid ticks (3 clean horizontal lines)
  const ticks = [minY, Math.round((minY + maxY) / 2), maxY];
  const gridSvg = ticks.map((tk) => {
    const ty = yOf(tk);
    return `
      <line x1="${padL}" y1="${ty}" x2="${w - padR}" y2="${ty}" class="svg-grid" />
      <text x="${padL - 8}" y="${ty + 4}" text-anchor="end" class="svg-tick">${tk}%</text>
    `;
  }).join("");

  const bandPoints = `${x0},${yNow} ${x1},${y24Hi} ${x2},${y48Hi} ${x2},${y48Lo} ${x1},${y24Lo}`;
  const linePoints = `${x0},${yNow} ${x1},${y24} ${x2},${y48}`;

  // Smart value label offsets so labels never collide with the RAW line or edges
  const lblOff = (yVal) => (Math.abs(yVal - yRaw) < 14 && yVal >= yRaw ? 18 : -11);

  return `
    <svg class="traj-svg" viewBox="0 0 ${w} ${h}" role="img"
      aria-label="${labels.aria || "Soil moisture trajectory chart"}">
      <title>${labels.title || "Soil Moisture Forecast (+24h and +48h)"}</title>
      <desc>Moisture starts at ${now.toFixed(1)}%, projected ${h24.toFixed(1)}% plus or minus ${b24.toFixed(1)}% at 24 hours, and ${h48.toFixed(1)}% plus or minus ${b48.toFixed(1)}% at 48 hours. RAW threshold is ${raw.toFixed(1)}%.</desc>
      ${gridSvg}
      <polygon points="${bandPoints}" class="svg-band" />
      <line x1="${padL}" y1="${yRaw}" x2="${w - padR}" y2="${yRaw}" class="svg-raw-line" />
      <rect x="${w - padR - 86}" y="${rawLabelY - 12}" width="84" height="16" rx="8" class="svg-raw-pill" />
      <text x="${w - padR - 44}" y="${rawLabelY}" text-anchor="middle" class="svg-raw-text">RAW ${raw.toFixed(1)}%</text>
      <polyline points="${linePoints}" class="svg-line" />
      <circle cx="${x0}" cy="${yNow}" r="5" class="svg-dot-now" />
      <circle cx="${x1}" cy="${y24}" r="5" class="svg-dot" />
      <circle cx="${x2}" cy="${y48}" r="5" class="svg-dot" />
      <text x="${x0}" y="${yNow + lblOff(yNow)}" text-anchor="start" class="svg-val">${now.toFixed(1)}%</text>
      <text x="${x1}" y="${y24 + lblOff(y24)}" text-anchor="middle" class="svg-val">${h24.toFixed(1)}%</text>
      <text x="${x2}" y="${y48 + lblOff(y48)}" text-anchor="end" class="svg-val">${h48.toFixed(1)}%</text>
      <text x="${x0}" y="${h - 10}" text-anchor="start" class="svg-axis-lbl">Now</text>
      <text x="${x1}" y="${h - 10}" text-anchor="middle" class="svg-axis-lbl">+24h</text>
      <text x="${x2}" y="${h - 10}" text-anchor="end" class="svg-axis-lbl">+48h</text>
    </svg>
  `;
}

export function renderWeeklyBarsSvg(schedule, lang, formatShortDateFn) {
  const w = 520;
  const h = 155;
  const padL = 34;
  const padR = 12;
  const padT = 18;
  const padB = 30;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  const maxMm = Math.max(6, ...schedule.map((d) => Math.max(d.etcMmDay, d.doseMm, d.rainMm)));
  const groupW = plotW / schedule.length;
  const barW = Math.min(18, groupW * 0.28);

  const bars = schedule.map((d, i) => {
    const cx = padL + i * groupW + groupW / 2;
    const hEtc = (d.etcMmDay / maxMm) * plotH;
    const hDose = (d.doseMm / maxMm) * plotH;
    const hRain = (d.rainMm / maxMm) * plotH;
    const lbl = formatShortDateFn(d.date, lang);
    return `
      <rect x="${(cx - barW - 2).toFixed(1)}" y="${(padT + plotH - hEtc).toFixed(1)}" width="${barW.toFixed(1)}" height="${Math.max(2, hEtc).toFixed(1)}" rx="4" class="bar-etc" />
      <rect x="${(cx + 2).toFixed(1)}" y="${(padT + plotH - hDose).toFixed(1)}" width="${barW.toFixed(1)}" height="${Math.max(2, hDose).toFixed(1)}" rx="4" class="bar-dose" />
      ${d.rainMm > 0.2 ? `<rect x="${(cx + barW + 4).toFixed(1)}" y="${(padT + plotH - hRain).toFixed(1)}" width="5" height="${Math.max(2, hRain).toFixed(1)}" rx="2.5" class="bar-rain" />` : ""}
      <text x="${cx.toFixed(1)}" y="${h - 10}" text-anchor="middle" class="svg-axis-lbl">${lbl}</text>
    `;
  }).join("");

  return `
    <svg class="bars-svg" viewBox="0 0 ${w} ${h}" role="img" aria-label="7-day ETc versus net irrigation dose chart">
      <line x1="${padL}" y1="${padT + plotH}" x2="${w - padR}" y2="${padT + plotH}" class="svg-grid" />
      <text x="${padL - 6}" y="${padT + 8}" text-anchor="end" class="svg-tick">${Math.ceil(maxMm)}</text>
      <text x="${padL - 6}" y="${padT + plotH + 3}" text-anchor="end" class="svg-tick">0</text>
      ${bars}
    </svg>
  `;
}
