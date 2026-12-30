/**
 * JalMitra (AG-02) — Express 5 Production Backend
 * Features:
 *  - Cached Brotli / gzip compression for text & JSON assets
 *  - Strict CSP (no 'unsafe-inline' scripts) + security headers
 *  - Sliding-window rate limiting (HTTP 429 + Retry-After)
 *  - L1 LRU cache + optional RESP2 Redis L2 cache
 *  - 3-state circuit breaker (CLOSED/OPEN/HALF_OPEN) for /api/weather
 *  - Idempotent async job queue (Idempotency-Key header)
 *  - W3C traceparent propagation
 *  - JSON (/api/metrics) & Prometheus (/metrics) telemetry
 *  - Grounded AI/ML endpoints (/api/ai/model-card, /api/ai/predict, /api/ai/advise)
 *  - Explicit static allowlist (never exposes server/, engine/, tests/, scripts/)
 *  - Graceful shutdown (SIGINT / SIGTERM)
 */

import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import zlib from "node:zlib";
import { fileURLToPath } from "node:url";
import express from "express";

import { LRUCache, TieredCache } from "./cache.js";
import { CircuitBreaker } from "./circuit_breaker.js";
import { IdempotentJobQueue } from "./job_queue.js";
import { MetricsRegistry } from "./metrics.js";
import { adviseFarmer, getModelCard, runPredictions } from "./ml_inference.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");

const ALLOWED_STATIC_FILES = new Map([
  ["/", "index.html"],
  ["/index.html", "index.html"],
  ["/offline.html", "offline.html"],
  ["/manifest.webmanifest", "manifest.webmanifest"],
  ["/sw.js", "sw.js"],
]);

const ALLOWED_STATIC_PREFIXES = ["/src/", "/styles/", "/assets/"];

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

function makeTraceparent(incoming) {
  const valid = typeof incoming === "string" && /^00-[0-9a-f]{32}-[0-9a-f]{16}-[0-9a-f]{2}$/.test(incoming.trim());
  if (valid) return incoming.trim();
  const traceId = crypto.randomBytes(16).toString("hex");
  const spanId = crypto.randomBytes(8).toString("hex");
  return `00-${traceId}-${spanId}-01`;
}

function buildPuneWeatherFallback() {
  const now = new Date();
  const days = [];
  // Representative Pune / Western Maharashtra 7-day forecast fallback
  const offsets = [
    { tMax: 30.2, tMin: 14.8, rh: 54, rain: 0.0, wind: 2.1, et0: 4.5, cond: "clear" },
    { tMax: 31.0, tMin: 15.2, rh: 50, rain: 0.0, wind: 2.3, et0: 4.8, cond: "clear" },
    { tMax: 29.5, tMin: 16.0, rh: 62, rain: 1.5, wind: 2.5, et0: 4.2, cond: "partly_cloudy" },
    { tMax: 28.4, tMin: 16.4, rh: 69, rain: 4.2, wind: 2.8, et0: 3.6, cond: "light_rain" },
    { tMax: 29.8, tMin: 15.6, rh: 58, rain: 0.5, wind: 2.2, et0: 4.3, cond: "partly_cloudy" },
    { tMax: 31.4, tMin: 15.5, rh: 48, rain: 0.0, wind: 2.4, et0: 4.9, cond: "clear" },
    { tMax: 32.0, tMin: 16.1, rh: 45, rain: 0.0, wind: 2.6, et0: 5.2, cond: "warm" },
  ];
  for (let i = 0; i < 7; i += 1) {
    const d = new Date(now.getTime() + i * 86_400_000);
    const o = offsets[i];
    days.push({
      date: d.toISOString().slice(0, 10),
      tempMaxC: o.tMax,
      tempMinC: o.tMin,
      tempMeanC: Number(((o.tMax + o.tMin) / 2).toFixed(1)),
      rhPct: o.rh,
      rainMm: o.rain,
      windMs: o.wind,
      et0MmDay: o.et0,
      condition: o.cond,
    });
  }
  return {
    location: "Pune, Maharashtra",
    lat: 18.5204,
    lon: 73.8567,
    source: "regional-climatology",
    updatedAt: now.toISOString(),
    days,
  };
}

function chooseEncoding(acceptEncodingHeader = "") {
  const h = String(acceptEncodingHeader).toLowerCase();
  if (h.includes("br")) return "br";
  if (h.includes("gzip")) return "gzip";
  return null;
}

function compressBuffer(buf, encoding) {
  if (encoding === "br") {
    return zlib.brotliCompressSync(buf, {
      params: { [zlib.constants.BROTLI_PARAM_QUALITY]: 4 },
    });
  }
  return zlib.gzipSync(buf, { level: 6 });
}

export function createApp(options = {}) {
  const rateLimitMax = Number(options.rateLimitMax ?? process.env.RATE_LIMIT_MAX ?? 120);
  const rateLimitWindowMs = Number(options.rateLimitWindowMs ?? process.env.RATE_LIMIT_WINDOW_MS ?? 60_000);
  const liveWeatherEnabled = options.liveWeather ?? process.env.LIVE_WEATHER === "1";

  const app = express();
  app.disable("x-powered-by");
  app.use(express.json({ limit: "64kb" }));

  const metrics = new MetricsRegistry();
  const cache = new TieredCache({ maxEntries: 256, defaultTtlMs: 300_000 });
  const compressedCache = new LRUCache(128, 300_000);
  const weatherBreaker = new CircuitBreaker({
    name: "weather_service",
    failureThreshold: options.weatherFailureThreshold ?? 3,
    resetTimeoutMs: options.weatherResetMs ?? 20_000,
  });

  const jobQueue = new IdempotentJobQueue();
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
      previewEn: `JalMitra: ${crop}. Soil ${pred.moistureForecast.nowPct}%. Dose ${pred.doseTuner.adjustedDoseMm}mm. Heat: ${pred.diseaseAndHeat.heatStress.level}.`,
    };
  });

  // W3C traceparent + metrics + strict security headers (NO 'unsafe-inline' scripts)
  app.use((req, res, next) => {
    const start = process.hrtime.bigint();
    const traceparent = makeTraceparent(req.headers.traceparent);
    res.setHeader("traceparent", traceparent);
    res.setHeader(
      "Content-Security-Policy",
      [
        "default-src 'self'",
        "script-src 'self'",
        "script-src-attr 'none'",
        "style-src 'self'",
        "img-src 'self' data:",
        "font-src 'self'",
        "connect-src 'self'",
        "worker-src 'self'",
        "manifest-src 'self'",
        "object-src 'none'",
        "base-uri 'self'",
        "frame-ancestors 'none'",
      ].join("; "),
    );
    res.setHeader("X-Content-Type-Options", "nosniff");
    res.setHeader("X-Frame-Options", "DENY");
    res.setHeader("Referrer-Policy", "strict-origin-when-cross-origin");
    res.setHeader("Permissions-Policy", "geolocation=(self), camera=(), microphone=()");
    res.setHeader("Cross-Origin-Opener-Policy", "same-origin");

    res.on("finish", () => {
      const elapsedMs = Number(process.hrtime.bigint() - start) / 1e6;
      metrics.recordRequest(res.statusCode, elapsedMs);
    });
    next();
  });

  // Sliding-window rate limiter on /api/*
  const rateBuckets = new Map();
  app.use("/api", (req, res, next) => {
    if (req.path === "/health") return next();
    const now = Date.now();
    const ip = req.ip || req.socket?.remoteAddress || "local";
    const key = `${ip}`;
    let hits = rateBuckets.get(key) || [];
    hits = hits.filter((ts) => now - ts < rateLimitWindowMs);
    if (hits.length >= rateLimitMax) {
      const retryAfterSec = Math.max(1, Math.ceil((rateLimitWindowMs - (now - hits[0])) / 1000));
      res.setHeader("Retry-After", String(retryAfterSec));
      res.setHeader("X-RateLimit-Limit", String(rateLimitMax));
      res.setHeader("X-RateLimit-Remaining", "0");
      return res.status(429).json({
        error: "Rate limit exceeded. Please wait briefly before retrying.",
        retryAfterSec,
      });
    }
    hits.push(now);
    rateBuckets.set(key, hits);
    res.setHeader("X-RateLimit-Limit", String(rateLimitMax));
    res.setHeader("X-RateLimit-Remaining", String(Math.max(0, rateLimitMax - hits.length)));
    return next();
  });

  // Cached Brotli/gzip JSON helper
  function sendCompressedJson(req, res, status, payload, cacheKey = "") {
    const rawBuf = Buffer.from(JSON.stringify(payload), "utf8");
    const enc = chooseEncoding(req.headers["accept-encoding"]);
    res.setHeader("Content-Type", "application/json; charset=utf-8");
    res.setHeader("Vary", "Accept-Encoding");
    if (!enc || rawBuf.length < 256) {
      return res.status(status).send(rawBuf);
    }
    const ck = cacheKey ? `${enc}:${cacheKey}` : "";
    let outBuf = ck ? compressedCache.get(ck) : undefined;
    if (outBuf) {
      metrics.compressionHits += 1;
      res.setHeader("X-Compression-Cache", "HIT");
    } else {
      outBuf = compressBuffer(rawBuf, enc);
      if (ck) compressedCache.set(ck, outBuf);
      metrics.compressionMisses += 1;
      res.setHeader("X-Compression-Cache", "MISS");
    }
    res.setHeader("Content-Encoding", enc);
    return res.status(status).send(outBuf);
  }

  // ---- Health & Metrics ----
  app.get("/api/health", (req, res) => {
    sendCompressedJson(req, res, 200, {
      status: "ok",
      service: "jalmitra-ag02",
      time: new Date().toISOString(),
      circuitBreaker: weatherBreaker.snapshot().state,
      cache: cache.stats().l1.size,
    });
  });

  app.get("/api/metrics", (req, res) => {
    sendCompressedJson(req, res, 200, metrics.toJSON({
      cache: cache.stats(),
      circuitBreaker: weatherBreaker.snapshot(),
      jobs: jobQueue.stats(),
    }));
  });

  app.get("/metrics", (req, res) => {
    const body = metrics.toPrometheus({
      circuitBreaker: weatherBreaker.snapshot(),
    });
    res.setHeader("Content-Type", "text/plain; version=0.0.4; charset=utf-8");
    res.status(200).send(body);
  });

  // ---- Weather API (L1/L2 Cache + 3-state Circuit Breaker) ----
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
        const t = setTimeout(() => ac.abort(), 3500);
        try {
          const r = await fetch(url, { signal: ac.signal });
          if (!r.ok) throw new Error(`Weather upstream ${r.status}`);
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
      async () => ({
        ...buildPuneWeatherFallback(),
        fallbackActive: true,
      }),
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
      metrics.aiPredictionsTotal += 1;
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
      metrics.aiAdvisoriesTotal += 1;
      sendCompressedJson(req, res, 200, result);
    } catch (err) {
      res.status(400).json({ error: err?.message || "Invalid advisory payload" });
    }
  });

  // ---- Idempotent Async Job Queue ----
  app.post("/api/jobs", (req, res) => {
    const { type, payload } = req.body || {};
    const idempotencyKey = req.headers["idempotency-key"] || req.body?.idempotencyKey || "";
    try {
      const { job, deduplicated } = jobQueue.enqueue(type, payload || {}, idempotencyKey);
      res.setHeader("X-Idempotent-Replay", deduplicated ? "true" : "false");
      res.status(deduplicated ? 200 : 202).json(job);
    } catch (err) {
      res.status(err.status || 400).json({ error: err.message });
    }
  });

  app.get("/api/jobs/:id", (req, res) => {
    const job = jobQueue.get(req.params.id);
    if (!job) return res.status(404).json({ error: "Job not found" });
    return res.json(job);
  });

  // ---- Explicit Static Allowlist with Cached Brotli/gzip Compression ----
  app.use((req, res, next) => {
    if (req.method !== "GET" && req.method !== "HEAD") return next();
    const reqPath = decodeURIComponent(req.path);
    if (reqPath.startsWith("/api/") || reqPath === "/metrics") return next();

    let relPath = null;
    if (ALLOWED_STATIC_FILES.has(reqPath)) {
      relPath = ALLOWED_STATIC_FILES.get(reqPath);
    } else if (ALLOWED_STATIC_PREFIXES.some((p) => reqPath.startsWith(p))) {
      const normalized = path.posix.normalize(reqPath);
      if (!normalized.includes("..") && ALLOWED_STATIC_PREFIXES.some((p) => normalized.startsWith(p))) {
        relPath = normalized.slice(1);
      }
    }

    if (!relPath) {
      return res.status(404).json({ error: "Not found" });
    }

    const fullPath = path.resolve(ROOT, relPath);
    if (!fullPath.startsWith(ROOT + path.sep)) {
      return res.status(403).json({ error: "Forbidden" });
    }

    let stat;
    try {
      stat = fs.statSync(fullPath);
      if (!stat.isFile()) return res.status(404).json({ error: "Not found" });
    } catch {
      return res.status(404).json({ error: "Not found" });
    }

    const ext = path.extname(fullPath).toLowerCase();
    const contentType = MIME_TYPES[ext] || "application/octet-stream";
    const etag = `W/"${stat.size}-${Math.floor(stat.mtimeMs)}"`;
    res.setHeader("Content-Type", contentType);
    res.setHeader("ETag", etag);
    res.setHeader(
      "Cache-Control",
      relPath === "sw.js" || relPath.endsWith(".html")
        ? "no-cache"
        : relPath.startsWith("assets/tiles/")
          ? "public, max-age=86400"
          : "public, max-age=300",
    );

    if (req.headers["if-none-match"] === etag) {
      return res.status(304).end();
    }

    const raw = fs.readFileSync(fullPath);
    const enc = COMPRESSIBLE_EXTS.has(ext) ? chooseEncoding(req.headers["accept-encoding"]) : null;
    if (!enc || raw.length < 256) {
      return res.status(200).send(req.method === "HEAD" ? undefined : raw);
    }

    res.setHeader("Vary", "Accept-Encoding");
    const ck = `${enc}:${relPath}:${etag}`;
    let out = compressedCache.get(ck);
    if (out) {
      metrics.compressionHits += 1;
      res.setHeader("X-Compression-Cache", "HIT");
    } else {
      out = compressBuffer(raw, enc);
      compressedCache.set(ck, out);
      metrics.compressionMisses += 1;
      res.setHeader("X-Compression-Cache", "MISS");
    }
    res.setHeader("Content-Encoding", enc);
    return res.status(200).send(req.method === "HEAD" ? undefined : out);
  });

  // Final 404 fallback
  app.use((req, res) => {
    res.status(404).json({ error: "Not found" });
  });

  async function shutdown() {
    jobQueue.close();
    await cache.close();
  }

  return { app, metrics, cache, weatherBreaker, jobQueue, shutdown };
}

// Direct CLI entrypoint
const isMain = process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isMain) {
  const PORT = Number(process.env.PORT || 3000);
  const HOST = process.env.HOST || "0.0.0.0";
  const { app, shutdown } = createApp();
  const server = app.listen(PORT, HOST, () => {
    console.log(`JalMitra (AG-02) server listening on http://${HOST === "0.0.0.0" ? "localhost" : HOST}:${PORT}`);
  });

  const handleSignal = async (sig) => {
    console.log(`Received ${sig}, shutting down gracefully...`);
    server.close(async () => {
      await shutdown();
      process.exit(0);
    });
    setTimeout(() => process.exit(1), 5000).unref();
  };
  process.on("SIGINT", () => handleSignal("SIGINT"));
  process.on("SIGTERM", () => handleSignal("SIGTERM"));
}
