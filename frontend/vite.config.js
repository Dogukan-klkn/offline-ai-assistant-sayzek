import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Geliştirme: `npm run dev` (5173) /api isteklerini ve WebSocket'i backend'e (8000) aktarır.
// Dağıtım: `npm run build` -> frontend/dist; backend bu klasörü kök adresten sunar.
export default defineConfig({
  plugins: [react()],
  build: {
    // Grafik kütüphanesi ayrı parçada: uygulama kodu küçük kalır, tarayıcı önbelleği işe yarar.
    rollupOptions: { output: { manualChunks: { recharts: ["recharts"] } } },
    // Panel yerel ağdan sunulur; recharts parçasının ~580 kB olması sorun değil.
    chunkSizeWarningLimit: 700,
  },
  server: {
    port: 5173,
    proxy: {
      "/api": { target: "http://127.0.0.1:8000", changeOrigin: true, ws: true },
    },
  },
});
