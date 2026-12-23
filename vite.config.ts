import { defineConfig } from 'vitest/config';
import { viteSingleFile } from 'vite-plugin-singlefile';

// The production build is ONE self-contained index.html (JS + map data inlined), so it can be
// opened by double-click, dropped on any static host, or published as a page.
export default defineConfig({
  base: './',
  plugins: [viteSingleFile()],
  assetsInclude: ['**/*.bin.gz'],
  build: { assetsInlineLimit: 100_000_000, chunkSizeWarningLimit: 30_000, target: 'es2022' },
  test: { include: ['tests/**/*.test.ts'], testTimeout: 60_000 },
});
