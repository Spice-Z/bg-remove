import { siteNav } from "./siteNav";
import "./style.css";

const app = document.querySelector<HTMLDivElement>("#app");
if (!app) throw new Error("#app missing");

app.innerHTML = `
  ${siteNav("grayscale")}
  <h1>Image to grayscale</h1>
  <p class="lead">Convert a photo to grayscale in the browser. Uses standard luminance (ITU-R BT.601).</p>
  <div class="panel">
    <label class="file">
      <input type="file" id="file" accept="image/*" />
      Choose image
    </label>
    <div class="actions">
      <button type="button" id="run" disabled>Convert</button>
      <button type="button" id="download" class="secondary" disabled>Download PNG</button>
    </div>
    <p class="error" id="error" hidden></p>
  </div>
  <div class="grid two">
    <figure>
      <figcaption>Original</figcaption>
      <img class="preview" id="previewIn" alt="" hidden />
    </figure>
    <figure>
      <figcaption>Grayscale</figcaption>
      <img class="preview" id="previewOut" alt="" hidden />
    </figure>
  </div>
`;

const fileInput = document.querySelector<HTMLInputElement>("#file")!;
const runBtn = document.querySelector<HTMLButtonElement>("#run")!;
const downloadBtn = document.querySelector<HTMLButtonElement>("#download")!;
const errorEl = document.querySelector<HTMLParagraphElement>("#error")!;
const previewIn = document.querySelector<HTMLImageElement>("#previewIn")!;
const previewOut = document.querySelector<HTMLImageElement>("#previewOut")!;

let selectedFile: File | null = null;
let resultBlob: Blob | null = null;
let inputObjectUrl: string | null = null;
let outputObjectUrl: string | null = null;

function revoke(url: string | null) {
  if (url) URL.revokeObjectURL(url);
}

function setError(message: string | null) {
  if (message) {
    errorEl.textContent = message;
    errorEl.hidden = false;
  } else {
    errorEl.hidden = true;
    errorEl.textContent = "";
  }
}

function imageToGrayscaleBlob(img: HTMLImageElement): Promise<Blob> {
  const w = img.naturalWidth;
  const h = img.naturalHeight;
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) throw new Error("2D context unavailable");
  ctx.drawImage(img, 0, 0);
  const imageData = ctx.getImageData(0, 0, w, h);
  const d = imageData.data;
  for (let i = 0; i < d.length; i += 4) {
    const r = d[i];
    const g = d[i + 1];
    const b = d[i + 2];
    const y = Math.round(0.299 * r + 0.587 * g + 0.114 * b);
    d[i] = y;
    d[i + 1] = y;
    d[i + 2] = y;
  }
  ctx.putImageData(imageData, 0, 0);
  return new Promise((resolve, reject) => {
    canvas.toBlob(
      (b) => {
        if (b) resolve(b);
        else reject(new Error("PNG encode failed"));
      },
      "image/png",
    );
  });
}

fileInput.addEventListener("change", () => {
  const file = fileInput.files?.[0] ?? null;
  setError(null);
  revoke(inputObjectUrl);
  inputObjectUrl = null;
  revoke(outputObjectUrl);
  outputObjectUrl = null;
  resultBlob = null;
  previewOut.hidden = true;
  previewOut.removeAttribute("src");
  downloadBtn.disabled = true;

  selectedFile = file;
  if (!file) {
    runBtn.disabled = true;
    previewIn.hidden = true;
    previewIn.removeAttribute("src");
    return;
  }

  inputObjectUrl = URL.createObjectURL(file);
  previewIn.src = inputObjectUrl;
  previewIn.hidden = false;
  runBtn.disabled = false;
});

runBtn.addEventListener("click", async () => {
  if (!selectedFile) return;
  setError(null);
  runBtn.disabled = true;
  downloadBtn.disabled = true;
  revoke(outputObjectUrl);
  outputObjectUrl = null;
  resultBlob = null;
  previewOut.hidden = true;

  try {
    const img = new Image();
    const url = URL.createObjectURL(selectedFile);
    await new Promise<void>((resolve, reject) => {
      img.onload = () => resolve();
      img.onerror = () => reject(new Error("Could not decode image"));
      img.src = url;
    });
    URL.revokeObjectURL(url);

    const blob = await imageToGrayscaleBlob(img);
    resultBlob = blob;
    outputObjectUrl = URL.createObjectURL(blob);
    previewOut.src = outputObjectUrl;
    previewOut.hidden = false;
    downloadBtn.disabled = false;
  } catch (e) {
    setError(e instanceof Error ? e.message : String(e));
  } finally {
    runBtn.disabled = false;
  }
});

downloadBtn.addEventListener("click", () => {
  if (!resultBlob || !selectedFile) return;
  const base = selectedFile.name.replace(/\.[^.]+$/, "") || "image";
  const a = document.createElement("a");
  a.href = URL.createObjectURL(resultBlob);
  a.download = `${base}-grayscale.png`;
  a.click();
  URL.revokeObjectURL(a.href);
});

window.addEventListener("beforeunload", () => {
  revoke(inputObjectUrl);
  revoke(outputObjectUrl);
});
