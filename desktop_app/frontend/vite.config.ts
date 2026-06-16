import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'
import path from 'path'

export default defineConfig({
  plugins: [react(), tailwindcss()],
  resolve: {
    alias: {
      '@': path.resolve(__dirname, './src'),
    },
  },
  server: {
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8087',
        changeOrigin: true,
        // 视频生成需要较长时间，代理超时设为 15 分钟
        timeout: 15 * 60 * 1000,
        // 禁用 SSE 响应缓冲，确保流式输出实时传递
        configure: (proxy) => {
          proxy.on('proxyReq', (_proxyReq) => {
            _proxyReq.setHeader('X-Accel-Buffering', 'no');
          });
        },
      },
    },
  },
})
