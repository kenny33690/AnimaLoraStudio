/// <reference types="vitest" />
import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// 开发时把 /api、/samples 反向代理到 FastAPI（默认 127.0.0.1:8765）。
// 构建产物会被 FastAPI 挂在根路径 / 下（ADR 0012）。
export default defineConfig({
  plugins: [react()],
  base: '/',
  server: {
    port: 5173,
    // Tailscale MagicDNS (and any other explicit preview host) arrives as a
    // real Host header. Vite's DNS-rebinding guard otherwise rejects it even
    // when the listener is bound to 0.0.0.0.
    allowedHosts: [
      'wsl.tail4741c1.ts.net',
      '.ts.net',
      'localhost',
      '127.0.0.1',
    ],
    proxy: {
      '/api': 'http://127.0.0.1:8765',
      '/samples': 'http://127.0.0.1:8765',
    },
  },
  build: {
    outDir: 'dist',
    emptyOutDir: true,
    chunkSizeWarningLimit: 700,
  },
  test: {
    environment: 'jsdom',
    globals: true,
    setupFiles: ['./src/test/setup.ts'],
    css: false,
  },
})
