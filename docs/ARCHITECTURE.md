# Krishi Sahayak — Integration Architecture

## 1. Firebase Integration (`js/services/firebaseConfig.js` & `firebaseService.js`)

Paste your **public web app** configuration from *Firebase Console → Project Settings → Your Apps → Web App* and switch `enabled: true`:

```js
export const FIREBASE_CONFIG = {
  enabled: true,
  apiKey: "<YOUR_WEB_API_KEY>",
  authDomain: "<YOUR_PROJECT>.firebaseapp.com",
  projectId: "<YOUR_PROJECT_ID>",
  storageBucket: "<YOUR_PROJECT>.appspot.com",
  messagingSenderId: "<SENDER_ID>",
  appId: "<APP_ID>",
};
```

> **Security:** Never place Admin SDK / service-account private keys in frontend code. Enforce per-user access with Firestore Security Rules (`request.auth.uid == resource.data.ownerUid`).

### Planned Firestore Collections

- `users` — operator profiles & preferences
- `farms` — farm coordinates, area (ha), soil type
- `zones` — field sub-plots linked to crop & ESP32 `deviceId`
- `sensorReadings` — immutable timestamped telemetry
- `irrigationSchedules` — draft & approved schedules
- `weatherSnapshots` — cached NASA POWER daily summaries
- `waterLogs` — daily flow-sensor totals per zone
- `mlPredictions` — timestamped predictions & model version
- `alerts` — low moisture, anomaly, and dry-run alerts

## 2. Public Agricultural Data APIs (`js/services/publicDataService.js`)

| Source | Auth | Notes |
| --- | --- | --- |
| **NASA POWER** | None required | Already wired as an optional user-triggered fetch to `https://power.larc.nasa.gov/api/temporal/daily/point` (`community=AG`). |
| **FAO AQUASTAT** | None (dataset CSV) | Export curated regional water benchmarks and load via a static JSON/CSV module or backend endpoint. |
| **Agmarknet (data.gov.in)** | API Key required | Proxy through a Cloud Function / backend server so `DATA_GOV_IN_API_KEY` is never exposed in browser JS. |

## 3. Future ML Service Contract (`js/services/mlService.js`)

Planned stack: **Python + Scikit-learn + FastAPI** with CORS restricted to your hosted frontend origin.

Configure `ML_API_CONFIG.baseUrl` and `ML_API_CONFIG.enabled = true` once deployed. Planned endpoints:
- `POST /predict/irrigation-need`
- `POST /predict/water-usage`
- `POST /analyze/moisture-trend`
- `POST /detect/anomalies`
- `POST /optimize/schedule`

## 4. Future ESP32 IoT Telemetry Contract (`js/services/hardwareService.js`)

Expected JSON payload from ESP32 nodes:
```json
{
  "deviceId": "esp32-node-01",
  "firmwareVersion": "0.1.0-planned",
  "timestamp": "2026-01-01T06:00:00Z",
  "zoneId": "zone_a",
  "soilMoistureRaw": 2150,
  "soilMoisturePct": 44.2,
  "temperatureC": 28.1,
  "humidityPct": 61.5,
  "flowRateLpm": 0.0,
  "totalVolumeL": 1840.5,
  "pumpRelayState": "OFF",
  "rssiDbm": -64,
  "safetyFaults": []
}
```

### Mandatory Safety Interlocks Before Enabling Relay Control
1. Live device heartbeat (< 30 seconds stale threshold).
2. Water-flow sensor dry-run shutoff on the ESP32 itself (must not depend on browser connectivity).
3. Hardware watchdog timer enforcing a maximum pump runtime per command.
4. Authenticated operator session with role verification.
