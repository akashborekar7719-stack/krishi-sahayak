/**
 * JalMitra (AG-02) — Async Job Queue with Retry Backoff & 10m Idempotency Deduplication
 */

import crypto from "node:crypto";

const IDEMPOTENCY_TTL_MS = 10 * 60 * 1000;

export class JobQueue {
  constructor({ maxJobs = 250, maxRetries = 2 } = {}) {
    this.maxJobs = maxJobs;
    this.maxRetries = maxRetries;
    this.jobs = new Map();
    this.idempotencyIndex = new Map();
    this.handlers = new Map();
    this.timers = new Set();
    this.counts = { enqueued: 0, completed: 0, failed: 0, deduplicated: 0, retried: 0 };
  }

  register(type, handlerFn) {
    this.handlers.set(type, handlerFn);
  }

  _pruneIdempotency() {
    const now = Date.now();
    for (const [k, rec] of this.idempotencyIndex.entries()) {
      if (rec.expiresAt <= now) this.idempotencyIndex.delete(k);
    }
  }

  enqueue(type, payload = {}, idempotencyKey = "") {
    if (!this.handlers.has(type)) {
      const err = new Error(`Unsupported job type: ${type}`);
      err.status = 400;
      throw err;
    }
    this._pruneIdempotency();
    const cleanKey = String(idempotencyKey || "").trim();
    if (cleanKey && this.idempotencyIndex.has(cleanKey)) {
      const rec = this.idempotencyIndex.get(cleanKey);
      const existing = this.jobs.get(rec.id);
      if (existing) {
        this.counts.deduplicated += 1;
        return { job: existing, deduplicated: true };
      }
    }

    const id = `job_${crypto.randomBytes(6).toString("hex")}`;
    const now = new Date().toISOString();
    const job = {
      id,
      type,
      status: "queued",
      attempts: 0,
      idempotencyKey: cleanKey || null,
      createdAt: now,
      updatedAt: now,
      result: null,
      error: null,
    };
    this.jobs.set(id, job);
    if (cleanKey) this.idempotencyIndex.set(cleanKey, { id, expiresAt: Date.now() + IDEMPOTENCY_TTL_MS });
    this.counts.enqueued += 1;

    while (this.jobs.size > this.maxJobs) {
      const oldestId = this.jobs.keys().next().value;
      const old = this.jobs.get(oldestId);
      if (old?.idempotencyKey) this.idempotencyIndex.delete(old.idempotencyKey);
      this.jobs.delete(oldestId);
    }

    this._scheduleRun(job, payload, 12);
    return { job, deduplicated: false };
  }

  _scheduleRun(job, payload, delayMs) {
    const timer = setTimeout(async () => {
      this.timers.delete(timer);
      job.status = "running";
      job.attempts += 1;
      job.updatedAt = new Date().toISOString();
      try {
        job.result = await this.handlers.get(job.type)(payload);
        job.status = "completed";
        job.error = null;
        this.counts.completed += 1;
      } catch (err) {
        if (job.attempts <= this.maxRetries) {
          this.counts.retried += 1;
          job.status = "queued";
          job.error = err?.message || "Retrying job";
          this._scheduleRun(job, payload, delayMs * 2);
        } else {
          job.status = "failed";
          job.error = err?.message || "Job execution error";
          this.counts.failed += 1;
        }
      } finally {
        job.updatedAt = new Date().toISOString();
      }
    }, delayMs);
    if (typeof timer.unref === "function") timer.unref();
    this.timers.add(timer);
  }

  get(id) {
    return this.jobs.get(id) || null;
  }

  list(limit = 50) {
    return [...this.jobs.values()].reverse().slice(0, Math.max(1, Math.min(200, limit)));
  }

  stats() {
    let queueDepth = 0;
    for (const j of this.jobs.values()) {
      if (j.status === "queued" || j.status === "running") queueDepth += 1;
    }
    return { stored: this.jobs.size, queueDepth, ...this.counts };
  }

  close() {
    for (const t of this.timers) clearTimeout(t);
    this.timers.clear();
  }
}
