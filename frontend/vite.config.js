/**
 * ============================================================================
 * FILE: frontend/vite.config.js
 * PURPOSE: Build & Dev Server Setup for Vite + React (Desktop & Mobile HTTPS).
 * ============================================================================
 *
 * LIBRARIES USED AND WHY WE NEED THEM:
 * - vite (defineConfig)     : Fast bundler creating production files in `dist/`.
 * - @vitejs/plugin-react    : Compiles React `.jsx` files and enables hot reload.
 * - @vitejs/plugin-basic-ssl: Creates a local HTTPS certificate when MOBILE=1
 *                             because phone browsers require HTTPS for cameras.
 */
import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import basicSsl from '@vitejs/plugin-basic-ssl';

// MOBILE=1 -> expose on LAN over HTTPS (phone browsers require HTTPS for live camera)
const mobile = process.env.MOBILE === '1';

export default defineConfig({
  plugins: [react(), ...(mobile ? [basicSsl()] : [])],
  server: {
    host: mobile ? '0.0.0.0' : '127.0.0.1',
    port: 5173,
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
      },
    },
  },
});
