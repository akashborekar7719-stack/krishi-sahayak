/**
 * JalMitra (AG-02) — L1 LRU Cache + Optional Zero-Dependency RESP2 Redis Client
 */

import net from "node:net";

export class LRUCache {
  constructor(maxEntries = 256, defaultTtlMs = 60_000) {
    this.maxEntries = maxEntries;
    this.defaultTtlMs = defaultTtlMs;
    this.map = new Map();
    this.hits = 0;
    this.misses = 0;
    this.sets = 0;
  }

  get(key) {
    const entry = this.map.get(key);
    if (!entry) {
      this.misses += 1;
      return undefined;
    }
    if (entry.expiresAt <= Date.now()) {
      this.map.delete(key);
      this.misses += 1;
      return undefined;
    }
    // Refresh recency
    this.map.delete(key);
    this.map.set(key, entry);
    this.hits += 1;
    return entry.value;
  }

  set(key, value, ttlMs = this.defaultTtlMs) {
    if (this.map.has(key)) this.map.delete(key);
    this.map.set(key, { value, expiresAt: Date.now() + ttlMs });
    this.sets += 1;
    while (this.map.size > this.maxEntries) {
      const oldestKey = this.map.keys().next().value;
      this.map.delete(oldestKey);
    }
  }

  size() {
    return this.map.size;
  }

  stats() {
    return {
      size: this.map.size,
      maxEntries: this.maxEntries,
      hits: this.hits,
      misses: this.misses,
      sets: this.sets,
    };
  }
}

/**
 * Minimal RESP2 Redis GET/SET/PING client over node:net.
 * Silently degrades if REDIS_URL is unset or Redis is unavailable.
 */
export class Resp2Client {
  constructor(redisUrl = process.env.REDIS_URL || "") {
    this.enabled = false;
    this.host = "127.0.0.1";
    this.port = 6379;
    this.password = null;
    if (redisUrl) {
      try {
        const u = new URL(redisUrl);
        this.host = u.hostname || "127.0.0.1";
        this.port = Number(u.port || 6379);
        this.password = u.password || null;
        this.enabled = true;
      } catch {
        this.enabled = false;
      }
    }
  }

  encodeCommand(args) {
    let out = `*${args.length}\r\n`;
    for (const arg of args) {
      const str = String(arg);
      out += `$${Buffer.byteLength(str)}\r\n${str}\r\n`;
    }
    return out;
  }

  send(args, timeoutMs = 400) {
    if (!this.enabled) return Promise.resolve(null);
    return new Promise((resolve) => {
      const socket = net.createConnection({ host: this.host, port: this.port });
      let buf = "";
      let settled = false;
      const done = (val) => {
        if (settled) return;
        settled = true;
        socket.destroy();
        resolve(val);
      };
      socket.setTimeout(timeoutMs, () => done(null));
      socket.on("error", () => done(null));
      socket.on("connect", () => {
        if (this.password) socket.write(this.encodeCommand(["AUTH", this.password]));
        socket.write(this.encodeCommand(args));
      });
      socket.on("data", (chunk) => {
        buf += chunk.toString("utf8");
        if (buf.startsWith("+")) {
          const end = buf.indexOf("\r\n");
          if (end >= 0) done(buf.slice(1, end));
        } else if (buf.startsWith("-")) {
          done(null);
        } else if (buf.startsWith("$-1\r\n")) {
          done(null);
        } else if (buf.startsWith("$")) {
          const endLen = buf.indexOf("\r\n");
          if (endLen >= 0) {
            const len = Number(buf.slice(1, endLen));
            const start = endLen + 2;
            if (buf.length >= start + len + 2) {
              done(buf.slice(start, start + len));
            }
          }
        }
      });
    });
  }

  async get(key) {
    return this.send(["GET", key]);
  }

  async set(key, value, ttlSec = 300) {
    return this.send(["SET", key, value, "EX", String(Math.max(1, Math.round(ttlSec)))]);
  }

  async close() {
    // Per-command ephemeral sockets close automatically.
    return Promise.resolve();
  }
}

export class TieredCache {
  constructor({ maxEntries = 256, defaultTtlMs = 120_000, redisUrl = process.env.REDIS_URL } = {}) {
    this.l1 = new LRUCache(maxEntries, defaultTtlMs);
    this.l2 = new Resp2Client(redisUrl);
    this.defaultTtlMs = defaultTtlMs;
  }

  async getJson(key) {
    const local = this.l1.get(key);
    if (local !== undefined) return { value: local, layer: "L1" };
    if (this.l2.enabled) {
      const raw = await this.l2.get(key);
      if (raw) {
        try {
          const parsed = JSON.parse(raw);
          this.l1.set(key, parsed, this.defaultTtlMs);
          return { value: parsed, layer: "L2" };
        } catch {
          return { value: null, layer: "MISS" };
        }
      }
    }
    return { value: null, layer: "MISS" };
  }

  async setJson(key, value, ttlMs = this.defaultTtlMs) {
    this.l1.set(key, value, ttlMs);
    if (this.l2.enabled) {
      await this.l2.set(key, JSON.stringify(value), ttlMs / 1000);
    }
  }

  stats() {
    return {
      l1: this.l1.stats(),
      l2Enabled: this.l2.enabled,
    };
  }

  async close() {
    await this.l2.close();
  }
}
