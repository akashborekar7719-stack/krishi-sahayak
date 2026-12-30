/**
 * JalMitra (AG-02) — JSON & Prometheus Metrics Collector
 */

export class MetricsRegistry {
  constructor() {
    this.startedAt = Date.now();
    this.requestsTotal = 0;
    this.statusClasses = { "2xx": 0, "3xx": 0, "4xx": 0, "5xx": 0 };
    this.rateLimitedTotal = 0;
    this.aiPredictionsTotal = 0;
    this.aiAdvisoriesTotal = 0;
    this.latencySumMs = 0;
    this.latencyCount = 0;
    this.latencyMaxMs = 0;
    this.compressionHits = 0;
    this.compressionMisses = 0;
  }

  recordRequest(statusCode, durationMs) {
    this.requestsTotal += 1;
    const cls = `${Math.floor(statusCode / 100)}xx`;
    if (this.statusClasses[cls] !== undefined) this.statusClasses[cls] += 1;
    if (statusCode === 429) this.rateLimitedTotal += 1;
    this.latencySumMs += durationMs;
    this.latencyCount += 1;
    if (durationMs > this.latencyMaxMs) this.latencyMaxMs = durationMs;
  }

  toJSON(extras = {}) {
    const uptimeSec = Math.round((Date.now() - this.startedAt) / 1000);
    const avgLatency = this.latencyCount ? this.latencySumMs / this.latencyCount : 0;
    return {
      service: "jalmitra-ag02",
      uptimeSec,
      requestsTotal: this.requestsTotal,
      statusClasses: this.statusClasses,
      rateLimitedTotal: this.rateLimitedTotal,
      aiPredictionsTotal: this.aiPredictionsTotal,
      aiAdvisoriesTotal: this.aiAdvisoriesTotal,
      latencyMs: {
        avg: Number(avgLatency.toFixed(2)),
        max: Number(this.latencyMaxMs.toFixed(2)),
      },
      compressionCache: {
        hits: this.compressionHits,
        misses: this.compressionMisses,
      },
      memoryRssBytes: process.memoryUsage().rss,
      ...extras,
    };
  }

  toPrometheus(extras = {}) {
    const j = this.toJSON(extras);
    const lines = [
      "# HELP jalmitra_uptime_seconds Server uptime in seconds.",
      "# TYPE jalmitra_uptime_seconds gauge",
      `jalmitra_uptime_seconds ${j.uptimeSec}`,
      "# HELP jalmitra_http_requests_total Total HTTP requests.",
      "# TYPE jalmitra_http_requests_total counter",
      `jalmitra_http_requests_total ${j.requestsTotal}`,
      "# HELP jalmitra_http_status_total HTTP responses grouped by status class.",
      "# TYPE jalmitra_http_status_total counter",
      `jalmitra_http_status_total{class="2xx"} ${j.statusClasses["2xx"]}`,
      `jalmitra_http_status_total{class="3xx"} ${j.statusClasses["3xx"]}`,
      `jalmitra_http_status_total{class="4xx"} ${j.statusClasses["4xx"]}`,
      `jalmitra_http_status_total{class="5xx"} ${j.statusClasses["5xx"]}`,
      "# HELP jalmitra_rate_limited_total Total HTTP 429 rate-limited responses.",
      "# TYPE jalmitra_rate_limited_total counter",
      `jalmitra_rate_limited_total ${j.rateLimitedTotal}`,
      "# HELP jalmitra_ai_predictions_total Total AI prediction calls.",
      "# TYPE jalmitra_ai_predictions_total counter",
      `jalmitra_ai_predictions_total ${j.aiPredictionsTotal}`,
      "# HELP jalmitra_ai_advisories_total Total AI copilot advisory calls.",
      "# TYPE jalmitra_ai_advisories_total counter",
      `jalmitra_ai_advisories_total ${j.aiAdvisoriesTotal}`,
      "# HELP jalmitra_http_latency_avg_ms Average HTTP response latency in ms.",
      "# TYPE jalmitra_http_latency_avg_ms gauge",
      `jalmitra_http_latency_avg_ms ${j.latencyMs.avg}`,
      "# HELP jalmitra_compression_cache_hits_total Cached Brotli/gzip response hits.",
      "# TYPE jalmitra_compression_cache_hits_total counter",
      `jalmitra_compression_cache_hits_total ${j.compressionCache.hits}`,
      "# HELP jalmitra_memory_rss_bytes Process resident set size in bytes.",
      "# TYPE jalmitra_memory_rss_bytes gauge",
      `jalmitra_memory_rss_bytes ${j.memoryRssBytes}`,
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
