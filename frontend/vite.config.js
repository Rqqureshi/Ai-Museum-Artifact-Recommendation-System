import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// During development (npm run dev) the React site runs on :5173 and forwards
// /api and /img requests to the Python API on :8000. After `npm run build`
// the Python server serves the built site itself on :8000.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/api": "http://127.0.0.1:8000",
      "/img": "http://127.0.0.1:8000",
    },
  },
});
