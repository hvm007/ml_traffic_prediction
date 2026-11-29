import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// /api is the optional live prediction server (ui/server/serve.py); without it the UI uses the stored replay
export default defineConfig({
  plugins: [react()],
  server: { port: 5173, proxy: { "/api": { target: "http://127.0.0.1:8000", changeOrigin: false } } },
});
