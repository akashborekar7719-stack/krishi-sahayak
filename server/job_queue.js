/**
 * JalMitra (AG-02) — Idempotent Async Job Queue
 */

import crypto from "node:crypto";

export class IdempotentJobQueue {
  constructor({ maxJobs = 200 } = {}) {
    this.maxJobs = maxJobs;
    this.jobs = new Map();
    this.idempotencyIndex = new Map();
    this.handlers = new Map();
    this.timers = new Set();
    this.counts = { enqueued: 0, completed: 0, failed: 0, deduplicated: 0 };
  }

  register(type, handlerFn) {
    this.handlers.set(type, handlerFn);
  }

  enqueue(type, payload = {}, idempotencyKey = "") {
    if (!this.handlers.has(type)) {
      const err = new Error(`Unsupported job type: ${type}`);
      err.status = 400;
      throw err;
    }
    const cleanKey = String(idempotencyKey || "").trim();
    if (cleanKey && this.idempotencyIndex.has(cleanKey)) {
      const existingId = this.idempotencyIndex.get(cleanKey);
      const existing = this.jobs.get(existingId);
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
      idempotencyKey: cleanKey || null,
      createdAt: now,
      updatedAt: now,
      result: null,
      error: null,
    };
    this.jobs.set(id, job);
    if (cleanKey) this.idempotencyIndex.set(cleanKey, id);
    this.counts.enqueued += 1;

    while (this.jobs.size > this.maxJobs) {
      const oldestId = this.jobs.keys().next().value;
      const old = this.jobs.get(oldestId);
      if (old?.idempotencyKey) this.idempotencyIndex.delete(old.idempotencyKey);
      this.jobs.delete(oldestId);
    }

    const timer = setTimeout(async () => {
      this.timers.delete(timer);
      job.status = "running";
      job.updatedAt = new Date().toISOString();
      try {
        const handler = this.handlers.get(type);
        job.result = await handler(payload);
        job.status = "completed";
        this.counts.completed += 1;
      } catch (err) {
        job.status = "failed";
        job.error = err?.message || "Job execution error";
        this.counts.failed += 1;
      } finally {
        job.updatedAt = new Date().toISOString();
      }
    }, 15);
    if (typeof timer.unref === "function") timer.unref();
    this.timers.add(timer);

    return { job, deduplicated: false };
  }

  get(id) {
    return this.jobs.get(id) || null;
  }

  stats() {
    return {
      stored: this.jobs.size,
      ...this.counts,
    };
  }

  close() {
    for (const timer of this.timers) clearTimeout(timer);
    this.timers.clear();
  }
}
