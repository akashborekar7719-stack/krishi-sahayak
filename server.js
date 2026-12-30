/**
 * JalMitra (AG-02) — Production Express 5 Backend (Zero Extra Dependencies)
 * Mounts:
 *  - Security headers, strict CSP (no 'unsafe-inline' scripts), HSTS, rate limiting (429)
 *  - Cached Brotli/gzip compression + explicit Cache-Control rules
 *  - L1 LRU + optional RESP2 Redis cache
 *  - 3-state circuit breaker for /api/weather Open-Meteo proxy
 *  - Paginated searchable /api/advisories
 *  - Secure preference cookies (POST /api/prefs)
 *  - Async idempotent job queue (POST /api/jobs, GET /api/jobs, GET /api/jobs/:id)
 *  - AI/ML endpoints (GET /api/ai/model-card, POST /api/ai/predict, POST /api/ai/advise)
 *  - JSON/Prometheus metrics (GET /api/metrics, ?format=prom, GET /metrics)
 *  - W3C traceparent propagation + structured JSON logs + optional OTLP export
 *  - Explicit HTTP timeouts + graceful SIGINT/SIGTERM shutdown
 */

import fs from "node:fs";
import path from "node:path";
import zlib from "node:zlib";
import { fileURLToPath } from "node:url";
import express from "express";

import { LRUCache, TieredCache } from "./server/cache.js";
import { CircuitBreaker } from "./server/circuit_breaker.js";
import { JobQueue } from "./server/jobs.js";
import { adviseFarmer, getModelCard, runPredictions } from "./server/ml_inference.js";
import { applySecurityHeaders, createRateLimiter, setPreferenceCookie } from "./server/security.js";
import { logJson, makeTraceparent, Telemetry } from "./server/telemetry.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = __dirname;

const ADVISORY_CATALOG = [
  { id: "adv-01", crop: "tomato", stage: "initial", title: "Root Establishment Drip Pulse", summary: "Keep shallow topsoil evenly moist (60% of FC) during the first 20 days after transplanting." },
  { id: "adv-02", crop: "tomato", stage: "vegetative", title: "Balanced N-P-K Fertigation", summary: "Target 100–180 kg/ha N and 140–240 kg/ha K via split drip doses." },
  { id: "adv-03", crop: "tomato", stage: "flowering", title: "Early Blight Morning Drip Rule", summary: "Run drip before 8 AM when RH ≥72% and temp is 18–31°C to keep canopy dry." },
  { id: "adv-04", crop: "tomato", stage: "flowering", title: "Blossom-End Rot Prevention", summary: "Avoid abrupt dry-to-wet swings; irrigate when moisture nears the RAW threshold." },
  { id: "adv-05", crop: "tomato", stage: "maturity", title: "Flavor & Cracking Control", summary: "Trim net dose by 10–15% in late maturity to reduce fruit cracking." },
  { id: "adv-06", crop: "onion", stage: "initial", title: "Shallow 350mm Root Protection", summary: "Give light frequent pulses so young onion roots do not dry between cycles." },
  { id: "adv-07", crop: "onion", stage: "vegetative", title: "Purple Blotch Watch", summary: "Monitor leaves closely when humid spells persist above 72% RH." },
  { id: "adv-08", crop: "onion", stage: "flowering", title: "Bulb Development Moisture Stability", summary: "Onion sensitivity peaks (Ky=1.10); prioritize this plot during deficit budgets." },
  { id: "adv-09", crop: "onion", stage: "maturity", title: "Pre-Harvest Curing Cutoff", summary: "Gradually reduce watering 10–12 days before harvest to improve bulb shelf life." },
  { id: "adv-10", crop: "tomato", stage: "all", title: "Salinity EC Leaching Flush", summary: "When EC exceeds 2.2 dS/m, schedule a brief leaching flush to clear root salts." },
  { id: "adv-11", crop: "onion", stage: "all", title: "Rotation: Onion → Tomato", summary: "Follow shallow onion with deep-rooted tomato to break fungal disease cycles." },
  { id: "adv-12", crop: "tomato", stage: "all", title: "Rotation: Tomato → Onion", summary: "Switching to onion cuts seasonal irrigation water use by roughly 18–24%." },
];

const STATIC_FILES = new Map([
  ["/", "index.html"],
  ["/index.html", "index.html"],
  ["/offline.html", "public/offline.html"],
  ["/manifest.webmanifest", "public/manifest.webmanifest"],
  ["/sw.js", "public/sw.js"],
]);

const STATIC_PREFIXES = [
  { prefix: "/src/", dir: "src" },
  { prefix: "/styles/", dir: "styles" },
  { prefix: "/assets/", dir: "assets" },
  { prefix: "/images/", dir: "assets/tiles" },
  { prefix: "/icons/", dir: "assets/icons" },
];

const MIME_TYPES = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".mjs": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".webmanifest": "application/manifest+json; charset=utf-8",
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".webp": "image/webp",
  ".woff2": "font/woff2",
};

const COMPRESSIBLE_EXTS = new Set([".html", ".js", ".mjs", ".css", ".json", ".webmanifest", ".svg"]);

function chooseEncoding(accept = "") {
  const h = String(accept).toLowerCase();
  if (h.includes("br")) return "br";
  if (h.includes("gzip")) return "gzip";
  return null;
}

function compressBuffer(buf, encoding) {
  if (encoding === "br") {
    return zlib.brotliCompressSync(buf, { params: { [zlib.constants.BROTLI_PARAM_QUALITY]: 4 } });
  }
  return zlib.gzipSync(buf, { level: 6 });
}

function buildPuneWeatherFallback() {
  const now = new Date();
  const base = [
    { tempMaxC: 30.2, tempMinC: 14.8, rhPct: 54, rainMm: 0.0, windMs: 2.1, et0MmDay: 4.5, condition: "clear" },
    { tempMaxC: 31.0, tempMinC: 15.2, rhPct: 50, rainMm: 0.0, windMs: 2.3, et0MmDay: 4.8, condition: "clear" },
    { tempMaxC: 29.5, tempMinC: 16.0, rhPct: 62, rainMm: 1.5, windMs: 2.5, et0MmDay: 4.2, condition: "partly_cloudy" },
    { tempMaxC: 28.4, tempMinC: 16.4, rhPct: 69, rainMm: 4.2, windMs: 2.8, et0MmDay: 3.6, condition: "light_rain" },
    { tempMaxC: 29.8, tempMinC: 15.6, rhPct: 58, rainMm: 0.5, windMs: 2.2, et0MmDay: 4.3, condition: "partly_cloudy" },
    { tempMaxC: 31.4, tempMinC: 15.5, rhPct: 48, rainMm: 0.0, windMs: 2.4, et0MmDay: 4.9, condition: "clear" },
    { tempMaxC: 32.0, tempMinC: 16.1, rhPct: 45, rainMm: 0.0, windMs: 2.6, et0MmDay: 5.2, condition: "warm" },
  ];
  return {
    location: "Pune, Maharashtra",
    lat: 18.5204,
    lon: 73.8567,
    source: "regional-climatology",
    updatedAt: now.toISOString(),
    days: base.map((o, i) => ({
      date: new Date(now.getTime() + i * 86_400_000).toISOString().slice(0, 10),
      ...o,
      tempMeanC: Number(((o.tempMaxC + o.tempMinC) / 2).toFixed(1)),
    })),
  };
}

export function createApp(options = {}) {
  const rateLimitMax = Number(options.rateLimitMax ?? process.env.RATE_LIMIT_MAX ?? 120);
  const rateLimitWindowMs = Number(options.rateLimitWindowMs ?? process.env.RATE_LIMIT_WINDOW_MS ?? 60_000);
  const liveWeatherEnabled = options.liveWeather ?? process.env.LIVE_WEATHER === "1";

  const app = express();
  app.disable("x-powered-by");
  app.use(express.json({ limit: "64kb" }));

  const telemetry = new Telemetry();
  const cache = new TieredCache({ maxEntries: 256, defaultTtlMs: 300_000 });
  const compressedCache = new LRUCache(192, 300_000);
  const weatherBreaker = new CircuitBreaker({
    name: "weather_service",
    failureThreshold: options.weatherFailureThreshold ?? 3,
    resetTimeoutMs: options.weatherResetMs ?? 20_000,
  });

  const jobQueue = new JobQueue();
  jobQueue.register("recompute_plan", async (payload) => runPredictions(payload));
  jobQueue.register("export_schedule", async (payload) => ({
    format: payload.format || "csv",
    generatedAt: new Date().toISOString(),
    crop: payload.crop === "onion" ? "onion" : "tomato",
    rows: 7,
  }));
  jobQueue.register("sms_digest", async (payload) => {
    const pred = runPredictions(payload);
    const crop = pred.fao56.crop === "onion" ? "Onion" : "Tomato";
    return {
      segmentCount: 1,
      previewEn: `JalMitra: ${crop}. Soil ${pred.moistureForecast.nowPct}%. Dose ${pred.doseTuner.adjustedDoseMm}mm. Heat:${pred.diseaseAndHeat.heatStress.level}.`,
    };
  });

  app.use((req, res, next) => {
    const startNs = process.hrtime.bigint();
    const traceparent = makeTraceparent(req.headers.traceparent);
    res.setHeader("traceparent", traceparent);
    applySecurityHeaders(req, res);

    res.on("finish", () => {
      const endNs = process.hrtime.bigint();
      const durationMs = Number(endNs - startNs) / 1e6;
      telemetry.recordRequest(res.statusCode, durationMs);
      telemetry.exportOtlpSpan({
        name: `${req.method} ${req.path}`,
        traceparent,
        startTimeNs: startNs,
        endTimeNs: endNs,
        statusCode: res.statusCode,
      });
      logJson("info", "http_request", {
        method: req.method,
        path: req.path,
        status: res.statusCode,
        durationMs: Number(durationMs.toFixed(2)),
        traceparent,
      });
    });
    next();
  });

  app.use("/api", createRateLimiter({ max: rateLimitMax, windowMs: rateLimitWindowMs }));

  function sendCompressedJson(req, res, status, payload, cacheKey = "") {
    const rawBuf = Buffer.from(JSON.stringify(payload), "utf8");
    const enc = chooseEncoding(req.headers["accept-encoding"]);
    res.setHeader("Content-Type", "application/json; charset=utf-8");
    res.setHeader("Vary", "Accept-Encoding");
    if (!enc || rawBuf.length < 180) {
      return res.status(status).send(rawBuf);
    }
    const ck = cacheKey ? `${enc}:${cacheKey}` : "";
    let out = ck ? compressedCache.get(ck) : undefined;
    if (out) {
      telemetry.compressionHits += 1;
      res.setHeader("X-Compression-Cache", "HIT");
    } else {
      out = compressBuffer(rawBuf, enc);
      if (ck) compressedCache.set(ck, out);
      telemetry.compressionMisses += 1;
      res.setHeader("X-Compression-Cache", "MISS");
    }
    res.setHeader("Content-Encoding", enc);
    return res.status(status).send(out);
  }

  // ---- Health & Metrics ----
  app.get("/api/health", (req, res) => {
    sendCompressedJson(req, res, 200, {
      status: "ok",
      service: "jalmitra-ag02",
      time: new Date().toISOString(),
      circuitBreaker: weatherBreaker.snapshot().state,
      cacheEntries: cache.stats().l1.size,
    });
  });

  app.get("/api/metrics", (req, res) => {
    const extras = {
      cache: cache.stats(),
      circuitBreaker: weatherBreaker.snapshot(),
      jobs: jobQueue.stats(),
    };
    if (req.query.format === "prom") {
      res.setHeader("Content-Type", "text/plain; version=0.0.4; charset=utf-8");
      return res.status(200).send(telemetry.toPrometheus(extras));
    }
    return sendCompressedJson(req, res, 200, telemetry.snapshot(extras));
  });

  app.get("/metrics", (req, res) => {
    res.setHeader("Content-Type", "text/plain; version=0.0.4; charset=utf-8");
    res.status(200).send(telemetry.toPrometheus({
      cache: cache.stats(),
      circuitBreaker: weatherBreaker.snapshot(),
      jobs: jobQueue.stats(),
    }));
  });

  // ---- Secure Preference Cookies ----
  app.post("/api/prefs", (req, res) => {
    const { lang, theme } = req.body || {};
    const validLang = ["en", "hi", "mr"].includes(lang) ? lang : null;
    const validTheme = ["light", "dark"].includes(theme) ? theme : null;
    if (!validLang && !validTheme) {
      return res.status(400).json({ error: "Provide valid lang (en|hi|mr) or theme (light|dark)." });
    }
    if (validLang) setPreferenceCookie(req, res, "jm_lang", validLang);
    if (validTheme) setPreferenceCookie(req, res, "jm_theme", validTheme);
    return res.status(200).json({ ok: true, lang: validLang, theme: validTheme });
  });

  // ---- Paginated Searchable Advisories ----
  app.get("/api/advisories", async (req, res) => {
    const page = Math.max(1, Number.parseInt(req.query.page, 10) || 1);
    const limit = Math.max(1, Math.min(20, Number.parseInt(req.query.limit, 10) || 5));
    const crop = ["tomato", "onion"].includes(req.query.crop) ? req.query.crop : "";
    const q = String(req.query.q || "").trim().toLowerCase();
    const cacheKey = `advisories:${page}:${limit}:${crop}:${q}`;

    const hit = await cache.getJson(cacheKey);
    if (hit.value) {
      res.setHeader("X-Cache", hit.layer);
      return sendCompressedJson(req, res, 200, hit.value, cacheKey);
    }

    const filtered = ADVISORY_CATALOG.filter((item) => {
      if (crop && item.crop !== crop) return false;
      if (q && !`${item.title} ${item.summary} ${item.stage}`.toLowerCase().includes(q)) return false;
      return true;
    });
    const start = (page - 1) * limit;
    const payload = {
      page,
      limit,
      total: filtered.length,
      totalPages: Math.max(1, Math.ceil(filtered.length / limit)),
      items: filtered.slice(start, start + limit),
    };
    await cache.setJson(cacheKey, payload, 120_000);
    res.setHeader("X-Cache", "MISS");
    return sendCompressedJson(req, res, 200, payload, cacheKey);
  });

  // ---- Weather API (L1/L2 Cache + 3-state Circuit Breaker + 4.5s timeout) ----
  app.get("/api/weather", async (req, res) => {
    const lat = Number(req.query.lat ?? 18.5204).toFixed(2);
    const lon = Number(req.query.lon ?? 73.8567).toFixed(2);
    const cacheKey = `weather:${lat}:${lon}`;

    if (req.query.bypassCache !== "1") {
      const hit = await cache.getJson(cacheKey);
      if (hit.value) {
        res.setHeader("X-Cache", hit.layer);
        res.setHeader("X-Circuit-State", weatherBreaker.snapshot().state);
        return sendCompressedJson(req, res, 200, hit.value, cacheKey);
      }
    }

    const result = await weatherBreaker.execute(
      async () => {
        if (options.weatherFetcher) return options.weatherFetcher(lat, lon);
        if (!liveWeatherEnabled) return buildPuneWeatherFallback();
        const url = `https://api.open-meteo.com/v1/forecast?latitude=${lat}&longitude=${lon}&daily=temperature_2m_max,temperature_2m_min,precipitation_sum,et0_fao_evapotranspiration,wind_speed_10m_max&hourly=relative_humidity_2m&timezone=Asia%2FKolkata&forecast_days=7`;
        const ac = new AbortController();
        const t = setTimeout(() => ac.abort(), 4500);
        try {
          const r = await fetch(url, { signal: ac.signal });
          if (!r.ok) throw new Error(`Upstream ${r.status}`);
          const d = await r.json();
          const days = (d.daily?.time || []).map((date, idx) => {
            const tMax = Number(d.daily.temperature_2m_max[idx] ?? 30);
            const tMin = Number(d.daily.temperature_2m_min[idx] ?? 16);
            const rain = Number(d.daily.precipitation_sum[idx] ?? 0);
            const windKmh = Number(d.daily.wind_speed_10m_max[idx] ?? 8);
            const et0 = Number(d.daily.et0_fao_evapotranspiration[idx] ?? 4.5);
            const rhSlice = (d.hourly?.relative_humidity_2m || []).slice(idx * 24, (idx + 1) * 24);
            const rh = rhSlice.length ? Math.round(rhSlice.reduce((a, b) => a + b, 0) / rhSlice.length) : 55;
            return {
              date,
              tempMaxC: tMax,
              tempMinC: tMin,
              tempMeanC: Number(((tMax + tMin) / 2).toFixed(1)),
              rhPct: rh,
              rainMm: rain,
              windMs: Number((windKmh / 3.6).toFixed(1)),
              et0MmDay: et0,
              condition: rain > 3 ? "light_rain" : rain > 0.2 ? "partly_cloudy" : "clear",
            };
          });
          return {
            location: `Plot (${lat}, ${lon})`,
            lat: Number(lat),
            lon: Number(lon),
            source: "live-weather",
            updatedAt: new Date().toISOString(),
            days: days.length ? days : buildPuneWeatherFallback().days,
          };
        } finally {
          clearTimeout(t);
        }
      },
      async () => ({ ...buildPuneWeatherFallback(), fallbackActive: true }),
    );

    await cache.setJson(cacheKey, result.value, result.fallback ? 30_000 : 300_000);
    res.setHeader("X-Cache", "MISS");
    res.setHeader("X-Circuit-State", result.breakerState);
    return sendCompressedJson(req, res, 200, result.value);
  });

  // ---- AI / ML Endpoints ----
  app.get("/api/ai/model-card", (req, res) => {
    const card = getModelCard();
    res.setHeader("Cache-Control", "public, max-age=300");
    sendCompressedJson(req, res, 200, card, `model-card:${card.modelVersion}`);
  });

  app.post("/api/ai/predict", (req, res) => {
    try {
      const result = runPredictions(req.body || {});
      telemetry.aiPredictionsTotal += 1;
      sendCompressedJson(req, res, 200, result);
    } catch (err) {
      res.status(400).json({ error: err?.message || "Invalid prediction payload" });
    }
  });

  app.post("/api/ai/advise", async (req, res) => {
    try {
      const body = req.body || {};
      const result = await adviseFarmer({
        question: body.question,
        lang: body.lang,
        telemetry: body.telemetry || body,
      });
      telemetry.aiAdvisoriesTotal += 1;
      sendCompressedJson(req, res, 200, result);
    } catch (err) {
      res.status(400).json({ error: err?.message || "Invalid advisory payload" });
    }
  });

  // ---- Idempotent Async Job Queue ----
  app.post("/api/jobs", (req, res) => {
    const { type, payload } = req.body || {};
    const key = req.headers["idempotency-key"] || req.body?.idempotencyKey || "";
    try {
      const { job, deduplicated } = jobQueue.enqueue(type, payload || {}, key);
      res.setHeader("X-Idempotent-Replay", deduplicated ? "true" : "false");
      res.status(deduplicated ? 200 : 202).json(job);
    } catch (err) {
      res.status(err.status || 400).json({ error: err.message });
    }
  });

  app.get("/api/jobs", (req, res) => {
    sendCompressedJson(req, res, 200, { items: jobQueue.list(Number(req.query.limit) || 50) });
  });

  app.get("/api/jobs/:id", (req, res) => {
    const job = jobQueue.get(req.params.id);
    if (!job) return res.status(404).json({ error: "Job not found" });
    return res.json(job);
  });

  // Unknown API routes -> JSON 404
  app.use("/api", (req, res) => {
    res.status(404).json({ error: "API route not found" });
  });

  // ---- Static Allowlist with Cached Brotli/gzip & Explicit Cache-Control ----
  app.use((req, res, next) => {
    if (req.method !== "GET" && req.method !== "HEAD") return next();
    const reqPath = decodeURIComponent(req.path);
    if (reqPath === "/metrics") return next();

    let relPath = null;
    let cacheControl = "no-cache";
    if (STATIC_FILES.has(reqPath)) {
      relPath = STATIC_FILES.get(reqPath);
      cacheControl = "no-cache";
    } else {
      for (const rule of STATIC_PREFIXES) {
        if (reqPath.startsWith(rule.prefix)) {
          const rest = path.posix.normalize(reqPath.slice(rule.prefix.length));
          if (!rest.startsWith("..") && !path.isAbsolute(rest)) {
            relPath = `${rule.dir}/${rest}`;
            cacheControl = rule.prefix === "/assets/"
              ? "public, max-age=604800, immutable"
              : rule.prefix === "/images/" || rule.prefix === "/icons/"
                ? "public, max-age=86400"
                : "no-cache";
          }
          break;
        }
      }
    }

    if (!relPath) return res.status(404).json({ error: "Not found" });
    const fullPath = path.resolve(ROOT, relPath);
    if (!fullPath.startsWith(ROOT + path.sep)) return res.status(403).json({ error: "Forbidden" });

    let stat;
    try {
      stat = fs.statSync(fullPath);
      if (!stat.isFile()) return res.status(404).json({ error: "Not found" });
    } catch {
      return res.status(404).json({ error: "Not found" });
    }

    const ext = path.extname(fullPath).toLowerCase();
    const etag = `W/"${stat.size}-${Math.floor(stat.mtimeMs)}"`;
    res.setHeader("Content-Type", MIME_TYPES[ext] || "application/octet-stream");
    res.setHeader("Cache-Control", cacheControl);
    res.setHeader("ETag", etag);
    if (req.headers["if-none-match"] === etag) return res.status(304).end();

    const raw = fs.readFileSync(fullPath);
    const enc = COMPRESSIBLE_EXTS.has(ext) ? chooseEncoding(req.headers["accept-encoding"]) : null;
    if (!enc || raw.length < 256) {
      return res.status(200).send(req.method === "HEAD" ? undefined : raw);
    }

    res.setHeader("Vary", "Accept-Encoding");
    const ck = `${enc}:${relPath}:${etag}`;
    let out = compressedCache.get(ck);
    if (out) {
      telemetry.compressionHits += 1;
      res.setHeader("X-Compression-Cache", "HIT");
    } else {
      out = compressBuffer(raw, enc);
      compressedCache.set(ck, out);
      telemetry.compressionMisses += 1;
      res.setHeader("X-Compression-Cache", "MISS");
    }
    res.setHeader("Content-Encoding", enc);
    return res.status(200).send(req.method === "HEAD" ? undefined : out);
  });

  app.use((req, res) => {
    res.status(404).json({ error: "Not found" });
  });

  async function shutdown() {
    jobQueue.close();
    await cache.close();
  }

  return { app, telemetry, cache, weatherBreaker, jobQueue, shutdown };
}

const isMain = process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isMain) {
  const PORT = Number(process.env.PORT || 3000);
  const HOST = process.env.HOST || "0.0.0.0";
  const { app, shutdown } = createApp();
  const server = app.listen(PORT, HOST, () => {
    logJson("info", "server_started", { host: HOST, port: PORT });
    console.log(`JalMitra (AG-02) listening on http://${HOST === "0.0.0.0" ? "localhost" : HOST}:${PORT}`);
  });
  server.requestTimeout = 15_000;
  server.headersTimeout = 10_000;
  server.keepAliveTimeout = 65_000;

  const stop = async (sig) => {
    logJson("info", "shutdown_initiated", { signal: sig });
    server.close(async () => {
      await shutdown();
      process.exit(0);
    });
    setTimeout(() => process.exit(1), 5000).unref();
  };
  process.on("SIGINT", () => stop("SIGINT"));
  process.on("SIGTERM", () => stop("SIGTERM"));
}
