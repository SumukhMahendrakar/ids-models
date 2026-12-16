import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

// Dev server only: /api goes to the backend (override with IDS_API, e.g. a read-only viewer on :8001).
// The production build is served by the backend itself (backend/app/main.py), so no proxy is needed there.
export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: { port: 5173, proxy: { "/api": process.env.IDS_API ?? "http://127.0.0.1:8000" } },
  build: { chunkSizeWarningLimit: 900 },
});
