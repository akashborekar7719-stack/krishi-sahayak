/**
 * JalMitra (AG-02) — Security Headers, Rate Limiter, Secure Cookies & RBAC
 * Zero external dependencies.
 */

import crypto from "node:crypto";

const ROLE_RANK = { viewer: 1, farmer: 2, agronomist: 3, admin: 4 };

export function applySecurityHeaders(req, res) {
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

  const isHttps = req.secure || req.headers["x-forwarded-proto"] === "https";
  if (isHttps) {
    res.setHeader("Strict-Transport-Security", "max-age=31536000; includeSubDomains");
  }
}

export function createRateLimiter({ max = 120, windowMs = 60_000 } = {}) {
  const buckets = new Map();
  return (req, res, next) => {
    if (req.path === "/health") return next();
    const now = Date.now();
    const key = req.ip || req.socket?.remoteAddress || "local";
    let hits = buckets.get(key) || [];
    hits = hits.filter((ts) => now - ts < windowMs);
    if (hits.length >= max) {
      const retryAfterSec = Math.max(1, Math.ceil((windowMs - (now - hits[0])) / 1000));
      res.setHeader("Retry-After", String(retryAfterSec));
      res.setHeader("X-RateLimit-Limit", String(max));
      res.setHeader("X-RateLimit-Remaining", "0");
      return res.status(429).json({
        error: "Rate limit exceeded. Please wait briefly before retrying.",
        retryAfterSec,
      });
    }
    hits.push(now);
    buckets.set(key, hits);
    res.setHeader("X-RateLimit-Limit", String(max));
    res.setHeader("X-RateLimit-Remaining", String(Math.max(0, max - hits.length)));
    return next();
  };
}

export function setPreferenceCookie(req, res, name, value) {
  const safeVal = encodeURIComponent(String(value));
  const isHttps = req.secure || req.headers["x-forwarded-proto"] === "https";
  const parts = [
    `${name}=${safeVal}`,
    "Path=/",
    "HttpOnly",
    "SameSite=Strict",
    `Max-Age=${60 * 60 * 24 * 180}`,
  ];
  if (isHttps) parts.push("Secure");
  const prev = res.getHeader("Set-Cookie");
  const list = Array.isArray(prev) ? prev : prev ? [String(prev)] : [];
  list.push(parts.join("; "));
  res.setHeader("Set-Cookie", list);
}

export function timingSafeEqualStr(a, b) {
  const ab = Buffer.from(String(a || ""), "utf8");
  const bb = Buffer.from(String(b || ""), "utf8");
  if (ab.length !== bb.length || ab.length === 0) return false;
  return crypto.timingSafeEqual(ab, bb);
}

export function requireRole(minRole = "admin") {
  const needed = ROLE_RANK[minRole] || ROLE_RANK.admin;
  return (req, res, next) => {
    const configuredKey = process.env.ADMIN_API_KEY || "";
    const providedKey = String(req.headers["x-admin-key"] || "");
    if (configuredKey && timingSafeEqualStr(providedKey, configuredKey)) {
      req.userRole = "admin";
      return next();
    }
    const headerRole = String(req.headers["x-user-role"] || "viewer").toLowerCase();
    const rank = ROLE_RANK[headerRole] || ROLE_RANK.viewer;
    if (rank >= needed && needed < ROLE_RANK.admin) {
      req.userRole = headerRole;
      return next();
    }
    return res.status(403).json({ error: "Forbidden: insufficient role permissions" });
  };
}
