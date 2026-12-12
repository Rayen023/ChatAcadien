import { reactRouter } from "@react-router/dev/vite";
import tailwindcss from "@tailwindcss/vite";
import { defineConfig } from "vite";

export default defineConfig({
  plugins: [tailwindcss(), reactRouter()],
  server: {
    proxy: {
      "/api": {
        target: "http://127.0.0.1:8086",
        changeOrigin: true,
      },
      "/health": {
        target: "http://127.0.0.1:8086",
        changeOrigin: true,
      },
    },
  },
});
