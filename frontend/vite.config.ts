import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// Dev: the UI runs on :5173 and proxies /api to FastAPI on :8000 (same-origin, no CORS needed).
// Prod/demo: `npm run build` emits dist/, which FastAPI serves at http://127.0.0.1:8000/.
export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: { port: 5173, proxy: { "/api": "http://127.0.0.1:8000" } },
});
