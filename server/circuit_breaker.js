/**
 * JalMitra (AG-02) — 3-State Circuit Breaker (CLOSED -> OPEN -> HALF_OPEN)
 */

export class CircuitBreaker {
  constructor({
    name = "default",
    failureThreshold = 3,
    resetTimeoutMs = 30_000,
    halfOpenMaxSuccess = 1,
  } = {}) {
    this.name = name;
    this.failureThreshold = failureThreshold;
    this.resetTimeoutMs = resetTimeoutMs;
    this.halfOpenMaxSuccess = halfOpenMaxSuccess;

    this.state = "CLOSED";
    this.failures = 0;
    this.successes = 0;
    this.openedAt = null;
    this.totalTrips = 0;
    this.totalFallbacks = 0;
  }

  _canAttempt() {
    if (this.state === "CLOSED") return true;
    if (this.state === "OPEN") {
      if (Date.now() - this.openedAt >= this.resetTimeoutMs) {
        this.state = "HALF_OPEN";
        this.successes = 0;
        return true;
      }
      return false;
    }
    // HALF_OPEN
    return true;
  }

  _recordSuccess() {
    if (this.state === "HALF_OPEN") {
      this.successes += 1;
      if (this.successes >= this.halfOpenMaxSuccess) {
        this.state = "CLOSED";
        this.failures = 0;
        this.openedAt = null;
      }
    } else {
      this.failures = 0;
    }
  }

  _recordFailure() {
    this.failures += 1;
    if (this.state === "HALF_OPEN" || this.failures >= this.failureThreshold) {
      this.state = "OPEN";
      this.openedAt = Date.now();
      this.totalTrips += 1;
    }
  }

  async execute(fn, fallbackFn) {
    if (!this._canAttempt()) {
      this.totalFallbacks += 1;
      return { value: await fallbackFn(), fallback: true, breakerState: this.state };
    }
    try {
      const value = await fn();
      this._recordSuccess();
      return { value, fallback: false, breakerState: this.state };
    } catch {
      this._recordFailure();
      this.totalFallbacks += 1;
      return { value: await fallbackFn(), fallback: true, breakerState: this.state };
    }
  }

  snapshot() {
    return {
      name: this.name,
      state: this.state,
      failures: this.failures,
      failureThreshold: this.failureThreshold,
      resetTimeoutMs: this.resetTimeoutMs,
      openedAt: this.openedAt,
      totalTrips: this.totalTrips,
      totalFallbacks: this.totalFallbacks,
    };
  }
}
