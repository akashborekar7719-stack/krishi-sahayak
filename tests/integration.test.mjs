import assert from "node:assert/strict";
import { after, before, describe, it } from "node:test";
import { createApp } from "../server/index.js";

let server;
let baseUrl;
let appCtx;

before(async () => {
  appCtx = createApp({
    rateLimitMax: 500,
    weatherFailureThreshold: 2,
    weatherResetMs: 5000,
    liveWeather: false,
  });
  await new Promise((resolve) => {
    server = appCtx.app.listen(0, "127.0.0.1", () => {
      const addr = server.address();
      baseUrl = `http://127.0.0.1:${addr.port}`;
      resolve();
    });
  });
});

after(async () => {
  await new Promise((resolve) => server.close(resolve));
  await appCtx.shutdown();
});

describe("JalMitra (AG-02) Express 5 Backend & AI API", () => {
  it("GET /api/health returns ok, strict CSP (no unsafe-inline scripts), and W3C traceparent", async () => {
    const res = await fetch(`${baseUrl}/api/health`);
    assert.equal(res.status, 200);
    const csp = res.headers.get("content-security-policy") || "";
    assert.match(csp, /script-src 'self'/);
    assert.ok(!csp.includes("script-src 'self' 'unsafe-inline'"));
    const tp = res.headers.get("traceparent") || "";
    assert.match(tp, /^00-[0-9a-f]{32}-[0-9a-f]{16}-[0-9a-f]{2}$/);
    const body = await res.json();
    assert.equal(body.status, "ok");
    assert.equal(body.service, "jalmitra-ag02");
  });

  it("GET /api/ai/model-card returns trained metrics meeting all gates", async () => {
    const res = await fetch(`${baseUrl}/api/ai/model-card`, {
      headers: { "Accept-Encoding": "br, gzip" },
    });
    assert.equal(res.status, 200);
    const card = await res.json();
    assert.equal(card.product, "JalMitra (AG-02)");
    assert.ok(card.trainingRegion.includes("Pune"));
    assert.ok(card.models.moistureForecast.metrics.r2 >= 0.90);
    assert.ok(card.models.anomalyClassifier.metrics.macroF1 >= 0.90);
    assert.ok(card.models.diseaseAndHeat.tomatoEarlyBlight.metrics.f1 >= 0.85);
    assert.ok(card.models.diseaseAndHeat.onionPurpleBlotch.metrics.f1 >= 0.85);
    assert.ok(card.models.diseaseAndHeat.heatStress.metrics.f1 >= 0.85);
    assert.ok(card.models.doseTuner.nSamples >= 1000);
  });

  it("POST /api/ai/predict returns forecast, anomaly probabilities, disease risk, and bounded dose", async () => {
    const res = await fetch(`${baseUrl}/api/ai/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        crop: "tomato",
        stage: "mid",
        soil: "loamy",
        moisturePct: 26.2,
        tempC: 25.0,
        rhPct: 86,
        rain24hMm: 6.0,
        ecDsM: 2.1,
        sensor: {
          moisturePct: 27.0,
          absDeltaPct: 0.0,
          rollingStd6: 0.01,
          ageMinutes: 2,
          flatlineRunNorm: 1.0,
        },
      }),
    });
    assert.equal(res.status, 200);
    const data = await res.json();
    assert.equal(data.inferenceSource, "server");
    assert.equal(data.anomaly.label, "flatline");
    assert.ok(data.anomaly.confidence > 0.8);
    assert.equal(data.diseaseAndHeat.tomatoEarlyBlight.level, "high");
    assert.ok(data.doseTuner.multiplier >= 0.82 && data.doseTuner.multiplier <= 1.18);
    assert.ok(data.doseTuner.adjustedDoseMm <= 10.0);
  });

  it("POST /api/ai/advise answers in EN, HI, and MR grounded in telemetry", async () => {
    for (const [lang, q] of [
      ["en", "How much water today?"],
      ["hi", "आज कितना पानी दें?"],
      ["mr", "आज किती पाणी द्यावे?"],
    ]) {
      const res = await fetch(`${baseUrl}/api/ai/advise`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          lang,
          question: q,
          telemetry: { crop: "onion", stage: "mid", tempC: 30, rhPct: 50, moisturePct: 25 },
        }),
      });
      assert.equal(res.status, 200);
      const data = await res.json();
      assert.equal(data.lang, lang);
      assert.ok(data.reply.length > 20);
      assert.ok(data.prediction?.moistureForecast);
    }
  });

  it("Caches compressed static responses with Brotli/gzip", async () => {
    const first = await fetch(`${baseUrl}/api/ai/model-card`, {
      headers: { "Accept-Encoding": "br" },
    });
    assert.equal(first.status, 200);
    const second = await fetch(`${baseUrl}/api/ai/model-card`, {
      headers: { "Accept-Encoding": "br" },
    });
    assert.equal(second.status, 200);
    assert.equal(second.headers.get("x-compression-cache"), "HIT");
  });

  it("Supports idempotent async job queue", async () => {
    const key = "idem-test-key-001";
    const r1 = await fetch(`${baseUrl}/api/jobs`, {
      method: "POST",
      headers: { "Content-Type": "application/json", "Idempotency-Key": key },
      body: JSON.stringify({ type: "export_schedule", payload: { crop: "tomato" } }),
    });
    assert.equal(r1.status, 202);
    const j1 = await r1.json();

    const r2 = await fetch(`${baseUrl}/api/jobs`, {
      method: "POST",
      headers: { "Content-Type": "application/json", "Idempotency-Key": key },
      body: JSON.stringify({ type: "export_schedule", payload: { crop: "tomato" } }),
    });
    assert.equal(r2.status, 200);
    assert.equal(r2.headers.get("x-idempotent-replay"), "true");
    const j2 = await r2.json();
    assert.equal(j2.id, j1.id);

    await new Promise((r) => setTimeout(r, 60));
    const r3 = await fetch(`${baseUrl}/api/jobs/${j1.id}`);
    assert.equal(r3.status, 200);
    const j3 = await r3.json();
    assert.equal(j3.status, "completed");
    assert.equal(j3.result.rows, 7);
  });

  it("Exposes JSON /api/metrics and Prometheus /metrics", async () => {
    const rJson = await fetch(`${baseUrl}/api/metrics`);
    assert.equal(rJson.status, 200);
    const mj = await rJson.json();
    assert.ok(mj.requestsTotal >= 1);

    const rProm = await fetch(`${baseUrl}/metrics`);
    assert.equal(rProm.status, 200);
    const text = await rProm.text();
    assert.match(text, /jalmitra_http_requests_total/);
  });

  it("Blocks private backend & config files from static serving", async () => {
    for (const p of ["/server/index.js", "/engine/train_models.py", "/firestore.rules", "/package.json"]) {
      const res = await fetch(`${baseUrl}${p}`);
      assert.equal(res.status, 404, `Expected ${p} to be blocked`);
    }
  });

  it("Enforces HTTP 429 rate limiting and 3-state circuit breaker fallback", async () => {
    const rlCtx = createApp({
      rateLimitMax: 2,
      rateLimitWindowMs: 5000,
      weatherFailureThreshold: 1,
      weatherFetcher: async () => {
        throw new Error("Simulated upstream outage");
      },
    });
    const rlServer = await new Promise((resolve) => {
      const s = rlCtx.app.listen(0, "127.0.0.1", () => resolve(s));
    });
    const rlUrl = `http://127.0.0.1:${rlServer.address().port}`;
    try {
      const w1 = await fetch(`${rlUrl}/api/weather?bypassCache=1`);
      assert.equal(w1.status, 200);
      assert.equal(w1.headers.get("x-circuit-state"), "OPEN");
      const wb = await w1.json();
      assert.equal(wb.fallbackActive, true);

      const ok2 = await fetch(`${rlUrl}/api/ai/model-card`);
      assert.equal(ok2.status, 200);
      const blocked = await fetch(`${rlUrl}/api/ai/model-card`);
      assert.equal(blocked.status, 429);
      assert.ok(blocked.headers.get("retry-after"));
    } finally {
      await new Promise((r) => rlServer.close(r));
      await rlCtx.shutdown();
    }
  });
});
