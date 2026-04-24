import fs from "fs";
import path from "path";
import { fileURLToPath } from "url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const root = path.join(__dirname, "..");
const src = path.join(root, "node_modules/@mediapipe/selfie_segmentation");
const dest = path.join(root, "public/selfie_segmentation");

if (!fs.existsSync(src)) {
  console.warn("copy-selfie-assets: @mediapipe/selfie_segmentation not found, skip");
  process.exit(0);
}

fs.mkdirSync(dest, { recursive: true });
for (const name of fs.readdirSync(src)) {
  const from = path.join(src, name);
  const to = path.join(dest, name);
  fs.cpSync(from, to, { recursive: true });
}
console.log("copy-selfie-assets: synced to public/selfie_segmentation");
