import { defineConfig } from "vite";

const isolationHeaders = {
  "Cross-Origin-Opener-Policy": "same-origin",
  "Cross-Origin-Embedder-Policy": "require-corp",
} as const;

/**
 * When built in GitHub Actions, `GITHUB_REPOSITORY` is set → site is served at
 * `https://<user>.github.io/<repo>/` and asset URLs must be prefixed.
 */
function pagesBasePath(): string {
  const r = process.env.GITHUB_REPOSITORY;
  if (r) {
    const name = r.split("/")[1];
    if (name) return `/${name}/`;
  }
  return "/";
}

export default defineConfig({
  base: pagesBasePath(),
  build: {
    rollupOptions: {
      input: {
        main: "index.html",
        grayscale: "grayscale.html",
        "people-outline": "people-outline.html",
      },
    },
  },
  optimizeDeps: {
    include: [
      "@tensorflow/tfjs-core",
      "@tensorflow/tfjs-backend-webgl",
      "@tensorflow-models/body-segmentation",
    ],
  },
  server: {
    headers: isolationHeaders,
  },
  preview: {
    headers: isolationHeaders,
  },
});
