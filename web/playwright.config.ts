import { defineConfig, devices } from "@playwright/test";

export default defineConfig({
  testDir: "e2e",
  timeout: 90_000,
  workers: 2,
  reporter: [["list"]],
  use: {
    ...devices["Desktop Chrome"],
    baseURL: "http://localhost:4317",
    viewport: { width: 1680, height: 980 },
    launchOptions: { args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"] },
  },
  // The built site, not the development server.
  webServer: { command: "npx vite preview --port 4317 --strictPort", port: 4317, reuseExistingServer: false },
});
