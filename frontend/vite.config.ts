/// <reference types="vitest/config" />
import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// The browser calls the API under /api so that API paths never collide with frontend routes
// such as /investigations. In development, Vite forwards /api to the local FastAPI server.
const apiTarget = process.env.ATI_API_URL ?? "http://127.0.0.1:8000";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    proxy: {
      "/api": {
        target: apiTarget,
        rewrite: (path) => path.replace(/^\/api/, ""),
        // The API scopes its login state cookie to /auth, which the browser sees as /api/auth.
        // Other cookies, such as the session cookie on /, keep their path.
        cookiePathRewrite: { "/auth": "/api/auth" },
      },
    },
  },
  test: {
    environment: "jsdom",
    setupFiles: ["./src/test/setup.ts"],
  },
});
