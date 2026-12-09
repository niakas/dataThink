import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Khi dev: frontend ở :5173, mọi request /api được chuyển sang FastAPI ở :8000
export default defineConfig({
  plugins: [react()],
  server: { port: 5173, proxy: { "/api": "http://127.0.0.1:8000" } },
});
