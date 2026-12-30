# Installing Krishi Sahayak on iPhone & iPad (iOS Safari PWA Guide)

## How to Add to Home Screen on iOS / iPadOS

1. Serve the site over **HTTPS** (required for service workers outside `localhost`).
2. Open the site in **Safari** (not an in-app browser).
3. Tap the **Share** button (square icon with upward arrow).
4. Scroll down and select **Add to Home Screen**.
5. Keep the name **Krishi Sahayak** and tap **Add**.
6. Launch the app from the Home Screen icon to open it in standalone full-screen mode.

## Implemented iOS Compatibility Measures

- `viewport-fit=cover` with `env(safe-area-inset-*)` padding for notched iPhones and Home Indicator bars.
- `apple-touch-icon.png` (180×180 opaque PNG) for crisp Home Screen icons.
- `apple-mobile-web-app-capable` and `apple-mobile-web-app-title` metadata.
- Minimum `16px` input font size on mobile to prevent Safari auto-zooming on form fields.
- Minimum `44×44px` tap targets for buttons, nav toggles, and interactive controls.
- `-webkit-overflow-scrolling: touch` on horizontally scrollable tables and tabs.

## Known iOS Safari PWA Limitations

1. **No automatic install banner (`beforeinstallprompt`):** Safari does not fire `beforeinstallprompt`, so iOS users must install manually via Share → Add to Home Screen.
2. **Storage & cache eviction:** If an installed web app is unused for an extended period, Safari may purge cached assets or `localStorage` data (making future Firebase cloud sync important for permanent schedules).
3. **No Background Sync API:** Offline edits cannot automatically sync in the background when the app is closed; sync runs on the next foreground launch.
4. **Web Push constraints:** Requires iOS 16.4+, installation on the Home Screen, and explicit user opt-in.
5. **No native Bluetooth/USB serial for ESP32 provisioning:** Initial Wi-Fi setup of ESP32 nodes on iOS will typically use the ESP32's soft-AP captive portal rather than Web Bluetooth.
