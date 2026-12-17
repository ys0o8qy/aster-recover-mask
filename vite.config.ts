import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

export default defineConfig({
  base: process.env.GITHUB_ACTIONS ? '/aster-recover-mask/' : '/',
  plugins: [react(), tailwindcss()],
  worker: {
    format: 'es',
  },
})
