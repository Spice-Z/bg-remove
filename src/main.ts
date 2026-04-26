import { removeBackground, type Config } from "@imgly/background-removal";
import { siteNav } from "./siteNav";
import "./style.css";

const app = document.querySelector<HTMLDivElement>("#app");
if (!app) throw new Error("#app missing");

app.innerHTML = `
  ${siteNav("remove")}
  <h1>Remove image background</h1>
  <p class="lead">Runs in your browser. First run downloads models (can take a while); later runs use the cache.</p>
  <div class="panel">
    <fieldset class="options">
      <legend>Keep</legend>
      <div class="radio-row">
        <label class="radio"><input type="radio" name="keep" value="foreground" checked /> Foreground <span class="hint">any main subject</span></label>
        <label class="radio"><input type="radio" name="keep" value="people" /> People only <span class="hint">humans, not pets/objects</span></label>
      </div>
    </fieldset>
    <fieldset class="options hidden" id="peopleOpts">
      <legend>People model</legend>
      <div class="radio-row">
        <label class="radio"><input type="radio" name="peoplePipe" value="bodypix" checked /> BodyPix <span class="hint">multiple people</span></label>
        <label class="radio"><input type="radio" name="peoplePipe" value="selfie" /> Selfie <span class="hint">faster, one prominent person</span></label>
      </div>
      <div class="radio-row">
        <label class="radio"><input type="radio" name="peopleQuality" value="fast" /> Fast <span class="hint">BodyPix only</span></label>
        <label class="radio"><input type="radio" name="peopleQuality" value="balanced" checked /> Balanced</label>
        <label class="radio"><input type="radio" name="peopleQuality" value="best" /> Best <span class="hint">ResNet50, slowest</span></label>
      </div>
    </fieldset>
    <fieldset class="options" id="imglyOpts">
      <legend>Foreground quality (imgly)</legend>
      <div class="radio-row">
        <label class="radio"><input type="radio" name="quality" value="isnet_quint8" /> Fast <span class="hint">smaller, faster</span></label>
        <label class="radio"><input type="radio" name="quality" value="isnet_fp16" checked /> Balanced</label>
        <label class="radio"><input type="radio" name="quality" value="isnet" /> Best <span class="hint">larger model</span></label>
      </div>
    </fieldset>
    <label class="checkbox" id="gpuWrap">
      <input type="checkbox" id="useGpu" />
      Use GPU (WebGPU) for imgly when available
    </label>
    <label class="file">
      <input type="file" id="file" accept="image/*" />
      Choose image
    </label>
    <div class="actions">
      <button type="button" id="run" disabled>Process</button>
      <button type="button" id="download" class="secondary" disabled>Download PNG</button>
    </div>
    <div class="progress-wrap" id="progressWrap" hidden>
      <div id="progressLabel"></div>
      <div class="progress-bar"><span id="progressBar"></span></div>
    </div>
    <p class="error" id="error" hidden></p>
    <p class="note"><strong>Foreground</strong> uses <code>@imgly/background-removal</code> (AGPL-3.0). <strong>People only</strong> uses TensorFlow.js Body Segmentation (Apache-2.0). Neither mode is perfect on every photo.</p>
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
const useGpuInput = document.querySelector<HTMLInputElement>("#useGpu")!;
const peopleOpts = document.querySelector<HTMLFieldSetElement>("#peopleOpts")!;
const imglyOpts = document.querySelector<HTMLFieldSetElement>("#imglyOpts")!;
const gpuWrap = document.querySelector<HTMLLabelElement>("#gpuWrap")!;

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

function keepMode(): "foreground" | "people" {
  const el = document.querySelector<HTMLInputElement>('input[name="keep"]:checked');
  return el?.value === "people" ? "people" : "foreground";
}

function peoplePipeline(): "bodypix" | "selfie" {
  const el = document.querySelector<HTMLInputElement>(
    'input[name="peoplePipe"]:checked',
  );
  return el?.value === "selfie" ? "selfie" : "bodypix";
}

function peopleQuality(): "fast" | "balanced" | "best" {
  const el = document.querySelector<HTMLInputElement>(
    'input[name="peopleQuality"]:checked',
  );
  const v = el?.value;
  if (v === "fast" || v === "best" || v === "balanced") return v;
  return "balanced";
}

function syncKeepUi(): void {
  const people = keepMode() === "people";
  peopleOpts.classList.toggle("hidden", !people);
  imglyOpts.classList.toggle("hidden", people);
  gpuWrap.classList.toggle("hidden", people);
}

document.querySelectorAll('input[name="keep"]').forEach((el) => {
  el.addEventListener("change", syncKeepUi);
});
syncKeepUi();

function selectedModel(): Config["model"] {
  const el = document.querySelector<HTMLInputElement>(
    'input[name="quality"]:checked',
  );
  const v = el?.value;
  if (v === "isnet" || v === "isnet_fp16" || v === "isnet_quint8") return v;
  return "isnet_fp16";
}

function buildConfig(): Config {
  return {
    model: selectedModel(),
    device: useGpuInput.checked ? "gpu" : "cpu",
    progress: (key, current, total) => {
      const pct = (current / total) * 100;
      setProgress(true, `Loading ${key}: ${current} / ${total}`, pct);
    },
  };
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

  setProgress(true, "Starting…", 5);

  try {
    let blob: Blob;

    if (keepMode() === "people") {
      const { removeEverythingExceptPeople } = await import("./peopleOnly");
      blob = await removeEverythingExceptPeople(
        selectedFile,
        peoplePipeline(),
        (msg) => setProgress(true, msg, 50),
        { quality: peopleQuality() },
      );
    } else {
      const config = buildConfig();
      blob = await removeBackground(selectedFile, config);
    }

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
