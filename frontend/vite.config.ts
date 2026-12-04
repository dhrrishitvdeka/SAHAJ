import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig, loadEnv } from "vite";

export default defineConfig(({ mode }) => {
  const { SAHAJ_BACKEND_URL } = loadEnv(mode, ".", "SAHAJ_");
  const target = SAHAJ_BACKEND_URL || "http://127.0.0.1:8000";
  const proxy = {
    "/api": { target, changeOrigin: true },
    "/ws": { target, ws: true },
  };
  return {
    plugins: [react(), tailwindcss()],
    server: { proxy },
    preview: { proxy },
  };
});
