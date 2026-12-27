import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// In development the page runs on its own port and passes API calls to FastAPI.
const api = "http://127.0.0.1:8000";

export default defineConfig({
  plugins: [react()],
  server: {
    proxy: Object.fromEntries(
      ["/research", "/documents", "/health", "/ingest", "/upload"].map((path) => [path, api]),
    ),
  },
});
