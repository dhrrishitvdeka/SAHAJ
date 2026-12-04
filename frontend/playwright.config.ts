import { defineConfig } from "@playwright/test";
export default defineConfig({
  testDir: "./tests",
  workers: 1,
  timeout: 90000,
  use: {
    baseURL: "http://127.0.0.1:15173",
    channel: "msedge",
    viewport: { width: 1366, height: 900 },
  },
  webServer: [
    {
      command: "..\\.venv\\Scripts\\python.exe ../tests/browser_station.py",
      url: "http://127.0.0.1:18745/api/clips",
      timeout: 60000,
    },
    {
      command: "npm run dev -- --host 127.0.0.1 --port 15173 --strictPort",
      url: "http://127.0.0.1:15173",
      env: { SAHAJ_BACKEND_URL: "http://127.0.0.1:18745" },
    },
  ],
});
