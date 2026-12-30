/* JalMitra (AG-02) — Offline-First Service Worker */
const CACHE_NAME = "jalmitra-ag02-v2";
const PRECACHE_URLS = [
  "./",
  "./index.html",
  "./offline.html",
  "./manifest.webmanifest",
  "./styles/app.css",
  "./src/app.js",
  "./src/i18n.js",
  "./src/ml.js",
  "./src/ml_weights.json",
  "./src/state.js",
  "./src/charts.js",
  "./assets/icons/favicon.svg",
  "./assets/icons/icon-192.png",
  "./assets/icons/icon-512.png",
  "./assets/tiles/tomato.jpg",
  "./assets/tiles/onion.jpg",
  "./assets/tiles/moisture.jpg",
  "./assets/tiles/weather.jpg",
  "./assets/tiles/ai.jpg",
  "./assets/tiles/alerts.jpg",
];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) => cache.addAll(PRECACHE_URLS)).then(() => self.skipWaiting()),
  );
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches.keys().then((keys) =>
      Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k))),
    ).then(() => self.clients.claim()),
  );
});

self.addEventListener("fetch", (event) => {
  const { request } = event;
  if (request.method !== "GET") return;

  const url = new URL(request.url);
  if (url.origin !== self.location.origin) return;

  // Network-first for API requests (graceful offline failure handled in app.js via on-device ML)
  if (url.pathname.startsWith("/api/")) {
    event.respondWith(
      fetch(request).catch(() =>
        new Response(JSON.stringify({ offline: true }), {
          status: 503,
          headers: { "Content-Type": "application/json" },
        }),
      ),
    );
    return;
  }

  // Navigation requests: cache-fallback to offline.html
  if (request.mode === "navigate") {
    event.respondWith(
      fetch(request)
        .then((resp) => {
          const clone = resp.clone();
          caches.open(CACHE_NAME).then((c) => c.put("./index.html", clone));
          return resp;
        })
        .catch(() => caches.match("./index.html").then((r) => r || caches.match("./offline.html"))),
    );
    return;
  }

  // Static shell, weights & tiles: stale-while-revalidate
  event.respondWith(
    caches.match(request).then((cached) => {
      const networkFetch = fetch(request)
        .then((resp) => {
          if (resp && resp.status === 200) {
            const clone = resp.clone();
            caches.open(CACHE_NAME).then((c) => c.put(request, clone));
          }
          return resp;
        })
        .catch(() => cached);
      return cached || networkFetch;
    }),
  );
});
