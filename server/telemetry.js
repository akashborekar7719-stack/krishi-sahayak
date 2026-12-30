/**
 * JalMitra (AG-02) — Structured Telemetry, W3C Traceparent & OTLP Export
 * Zero external dependencies.
 */

import crypto from "node:crypto";

export function makeTraceparent(incoming) {
  const valid =
    typeof incoming === "string" &&
    /^00-[0-9a-f]{32}-[0-9a-f]{16}-[0-9a-f]{2}$/.test(incoming.trim());
  if (valid) return incoming.trim();
  const traceId = crypto.randomBytes(16).toString("hex");
  const spanId = crypto.randomBytes(8).toString("hex");
  return `00-${traceId}-${spanId}-01`;
}

export function logJson(level, msg, fields = {}) {
  if (process.env.NODE_ENV === "test") return;
  const entry = {
    ts: new Date().toISOString(),
    level,
    service: "jalmitra-ag02",
    msg,
    ...fields,
  };
  process.stdout.write(JSON.stringify(entry) + "\n");
}

function percentile(sorted, p) {
  if (!sorted.length) return 0;
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.ceil((p / 100) * sorted.length) - 1));
  return Number(sorted[idx].toFixed(2));
}

export class Telemetry {
  constructor() {
    this.startedAt = Date.now();
    this.requestsTotal = 0;
    this.errorsTotal = 0;
    this.statusClasses = { "2xx": 0, "3xx": 0, "4xx": 0, "5xx": 0 };
    this.rateLimitedTotal = 0;
    this.aiPredictionsTotal = 0;
    this.aiAdvisoriesTotal = 0;
    this.compressionHits = 0;
    this.compressionMisses = 0;
    this.samples = [];
    this.maxSamples = 1000;
  }

  recordRequest(statusCode, durationMs) {
    this.requestsTotal += 1;
    if (statusCode >= 500) this.errorsTotal += 1;
    const cls = `${Math.floor(statusCode / 100)}xx`;
    if (this.statusClasses[cls] !== undefined) this.statusClasses[cls] += 1;
    if (statusCode === 429) this.rateLimitedTotal += 1;
    this.samples.push(durationMs);
    if (this.samples.length > this.maxSamples) this.samples.shift();
  }

  exportOtlpSpan({ name, traceparent, startTimeNs, endTimeNs, statusCode }) {
    const endpoint = process.env.OTEL_EXPORTER_OTLP_ENDPOINT;
    if (!endpoint) return;
    const [, traceId, spanId] = String(traceparent || "").split("-");
    if (!traceId || !spanId) return;
    const payload = {
      resourceSpans: [
        {
          resource: { attributes: [{ key: "service.name", value: { stringValue: "jalmitra-ag02" } }] },
          scopeSpans: [
            {
              spans: [
                {
                  traceId,
                  spanId,
                  name,
                  kind: 2,
                  startTimeUnixNano: String(startTimeNs),
                  endTimeUnixNano: String(endTimeNs),
                  attributes: [{ key: "http.status_code", value: { intValue: String(statusCode) } }],
                },
              ],
            },
          ],
        },
      ],
    };
    const ac = new AbortController();
    const t = setTimeout(() => ac.abort(), 1500);
    if (typeof t.unref === "function") t.unref();
    fetch(`${endpoint.replace(/\/$/, "")}/v1/traces`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal: ac.signal,
    }).catch(() => {}).finally(() => clearTimeout(t));
  }

  snapshot(extras = {}) {
    const sorted = [...this.samples].sort((a, b) => a - b);
    const cacheHits = extras.cache?.l1?.hits ?? 0;
    const cacheMisses = extras.cache?.l1?.misses ?? 0;
    const cacheTotal = cacheHits + cacheMisses;
    const cacheHitRate = cacheTotal ? Number((cacheHits / cacheTotal).toFixed(4)) : 0;
    const errorRate = this.requestsTotal ? Number((this.errorsTotal / this.requestsTotal).toFixed(4)) : 0;
    return {
      service: "jalmitra-ag02",
      uptimeSec: Math.round((Date.now() - this.startedAt) / 1000),
      requestsTotal: this.requestsTotal,
      errorsTotal: this.errorsTotal,
      errorRate,
      statusClasses: this.statusClasses,
      rateLimitedTotal: this.rateLimitedTotal,
      aiPredictionsTotal: this.aiPredictionsTotal,
      aiAdvisoriesTotal: this.aiAdvisoriesTotal,
      latencyMs: {
        p50: percentile(sorted, 50),
        p95: percentile(sorted, 95),
        p99: percentile(sorted, 99),
      },
      cacheHitRate,
      compressionCache: {
        hits: this.compressionHits,
        misses: this.compressionMisses,
      },
      queueDepth: extras.jobs?.queueDepth ?? 0,
      memoryRssBytes: process.memoryUsage().rss,
      ...extras,
    };
  }

  toPrometheus(extras = {}) {
    const s = this.snapshot(extras);
    const lines = [
      "# HELP jalmitra_uptime_seconds Server uptime in seconds.",
      "# TYPE jalmitra_uptime_seconds gauge",
      `jalmitra_uptime_seconds ${s.uptimeSec}`,
      "# HELP jalmitra_http_requests_total Total HTTP requests.",
      "# TYPE jalmitra_http_requests_total counter",
      `jalmitra_http_requests_total ${s.requestsTotal}`,
      "# HELP jalmitra_http_error_rate Fraction of 5xx responses.",
      "# TYPE jalmitra_http_error_rate gauge",
      `jalmitra_http_error_rate ${s.errorRate}`,
      "# HELP jalmitra_http_latency_ms HTTP latency percentiles in ms.",
      "# TYPE jalmitra_http_latency_ms gauge",
      `jalmitra_http_latency_ms{quantile="0.5"} ${s.latencyMs.p50}`,
      `jalmitra_http_latency_ms{quantile="0.95"} ${s.latencyMs.p95}`,
      `jalmitra_http_latency_ms{quantile="0.99"} ${s.latencyMs.p99}`,
      "# HELP jalmitra_cache_hit_rate L1 cache hit ratio.",
      "# TYPE jalmitra_cache_hit_rate gauge",
      `jalmitra_cache_hit_rate ${s.cacheHitRate}`,
      "# HELP jalmitra_queue_depth Active queued/running async jobs.",
      "# TYPE jalmitra_queue_depth gauge",
      `jalmitra_queue_depth ${s.queueDepth}`,
      "# HELP jalmitra_rate_limited_total Total HTTP 429 responses.",
      "# TYPE jalmitra_rate_limited_total counter",
      `jalmitra_rate_limited_total ${s.rateLimitedTotal}`,
      "# HELP jalmitra_ai_predictions_total Total AI prediction calls.",
      "# TYPE jalmitra_ai_predictions_total counter",
      `jalmitra_ai_predictions_total ${s.aiPredictionsTotal}`,
      "# HELP jalmitra_ai_advisories_total Total AI copilot advisory calls.",
      "# TYPE jalmitra_ai_advisories_total counter",
      `jalmitra_ai_advisories_total ${s.aiAdvisoriesTotal}`,
    ];
    if (extras.circuitBreaker) {
      const code = extras.circuitBreaker.state === "CLOSED" ? 0 : extras.circuitBreaker.state === "HALF_OPEN" ? 1 : 2;
      lines.push(
        "# HELP jalmitra_weather_circuit_state Weather circuit breaker state (0=CLOSED,1=HALF_OPEN,2=OPEN).",
        "# TYPE jalmitra_weather_circuit_state gauge",
        `jalmitra_weather_circuit_state ${code}`,
      );
    }
    return lines.join("\n") + "\n";
  }
}
