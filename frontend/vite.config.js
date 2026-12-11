import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// Dev: chạy backend (python -m backend.live) rồi `npm run dev`. Cả hai chỉ nghe trên 127.0.0.1.
export default defineConfig({
  plugins: [react()],
  server: {
    host: "127.0.0.1",
    port: 5173,
    strictPort: true,
    proxy: {
      "/api": "http://127.0.0.1:8000",
      "/ws": { target: "ws://127.0.0.1:8000", ws: true },
    },
  },
  preview: { host: "127.0.0.1" },
  build: { outDir: "dist", emptyOutDir: true, rollupOptions: { input: ["index.html", "monitor.html"] } },
});
