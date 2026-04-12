import { removeBackground, type Config } from "@imgly/background-removal";
import "./style.css";

const app = document.querySelector<HTMLDivElement>("#app");
if (!app) throw new Error("#app missing");

app.innerHTML = `
  <h1>Remove image background</h1>
  <p class="lead">Runs in your browser. The first run downloads the model (can take a minute); later runs use the cache.</p>
  <div class="panel">
    <label class="file">
      <input type="file" id="file" accept="image/*" />
      Choose image
    </label>
    <div class="actions">
      <button type="button" id="run" disabled>Remove background</button>
      <button type="button" id="download" class="secondary" disabled>Download PNG</button>
    </div>
    <div class="progress-wrap" id="progressWrap" hidden>
      <div id="progressLabel"></div>
      <div class="progress-bar"><span id="progressBar"></span></div>
    </div>
    <p class="error" id="error" hidden></p>
    <p class="note">Uses <code>@imgly/background-removal</code> (AGPL-3.0).</p>
  </div>
  <div class="grid two">
    <figure>
      <figcaption>Original</figcaption>
      <img class="preview" id="previewIn" alt="" hidden />
    </figure>
    <figure>
      <figcaption>Result</figcaption>
      <img class="preview" id="previewOut" alt="" hidden />
    </figure>
  </div>
`;

const fileInput = document.querySelector<HTMLInputElement>("#file")!;
const runBtn = document.querySelector<HTMLButtonElement>("#run")!;
const downloadBtn = document.querySelector<HTMLButtonElement>("#download")!;
const progressWrap = document.querySelector<HTMLDivElement>("#progressWrap")!;
const progressLabel = document.querySelector<HTMLDivElement>("#progressLabel")!;
const progressBar = document.querySelector<HTMLSpanElement>("#progressBar")!;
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

function setProgress(visible: boolean, label = "", pct = 0) {
  progressWrap.hidden = !visible;
  progressLabel.textContent = label;
  progressBar.style.width = `${Math.min(100, Math.max(0, pct))}%`;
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

  const config: Config = {
    progress: (key, current, total) => {
      const pct = (current / total) * 100;
      setProgress(true, `Loading ${key}: ${current} / ${total}`, pct);
    },
  };

  setProgress(true, "Starting…", 0);

  try {
    const blob = await removeBackground(selectedFile, config);
    resultBlob = blob;
    outputObjectUrl = URL.createObjectURL(blob);
    previewOut.src = outputObjectUrl;
    previewOut.hidden = false;
    downloadBtn.disabled = false;
  } catch (e) {
    const msg = e instanceof Error ? e.message : String(e);
    setError(msg);
  } finally {
    setProgress(false);
    runBtn.disabled = false;
  }
});

downloadBtn.addEventListener("click", () => {
  if (!resultBlob || !selectedFile) return;
  const base = selectedFile.name.replace(/\.[^.]+$/, "") || "image";
  const a = document.createElement("a");
  a.href = URL.createObjectURL(resultBlob);
  a.download = `${base}-no-bg.png`;
  a.click();
  URL.revokeObjectURL(a.href);
});

window.addEventListener("beforeunload", () => {
  revoke(inputObjectUrl);
  revoke(outputObjectUrl);
});
