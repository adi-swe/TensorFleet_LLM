import { defineConfig } from "@playwright/test";
import { existsSync } from "node:fs";
export default defineConfig({
  testDir: "./tests",
  use: {
    baseURL: "http://127.0.0.1:8249",
    launchOptions: {
      executablePath:
        process.env.CHROMIUM_PATH ||
        (existsSync("/usr/bin/chromium") ? "/usr/bin/chromium" : undefined),
    },
  },
  webServer: {
    command: 'cd .. && "${PYTHON:-python3}" -m tensorfleet.dashboard',
    env: { UI_PORT: "8249", TENSORFLEET_RUNS: "ui/tests/data" },
    url: "http://127.0.0.1:8249/api/experiments",
  },
});
