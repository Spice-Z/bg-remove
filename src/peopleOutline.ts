import {
  renderOutlineFromSourceAlpha,
  renderPeopleWithOutline,
  type PeopleOutlineColor,
  type PeopleOutlineEffect,
  type PeopleOutlineOptions,
} from "./peopleOnly";
import { siteNav } from "./siteNav";
import "./style.css";

const app = document.querySelector<HTMLDivElement>("#app");
if (!app) throw new Error("#app missing");

app.innerHTML = `
  ${siteNav("outline")}
  <h1>People outline</h1>
  <p class="lead">Draw a stroke around detected people. Runs the same people segmentation as “People only” on the background removal page. First run downloads models.</p>
  <div class="panel">
    <fieldset class="options">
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
    <fieldset class="options">
      <legend>Outline</legend>
      <div class="radio-row">
        <label class="radio"><input type="radio" name="outlineEffect" value="stroke" checked /> Crisp stroke</label>
        <label class="radio"><input type="radio" name="outlineEffect" value="softShadow" /> Blur / soft shadow <span class="hint">fuzzy halo, not a hard line</span></label>
      </div>
      <div class="radio-row outline-controls">
        <label class="range-inline">Width
          <input type="range" id="outlineWidth" min="1" max="32" value="4" />
          <span id="outlineWidthValue" class="mono">4</span> px
        </label>
        <label class="range-inline">Position
          <input type="range" id="outlinePosition" min="-100" max="100" value="100" />
          <span id="outlinePositionValue" class="mono">Outer</span>
        </label>
        <label class="range-inline">Roundness
          <input type="range" id="outlineRoundness" min="0" max="100" value="60" />
          <span id="outlineRoundnessValue" class="mono">60</span>
        </label>
        <label class="range-inline">Color
          <input type="color" id="outlineColor" value="#ffffff" />
        </label>
        <label class="range-inline" id="shadowBlurWrap" hidden>Shadow blur
          <input type="range" id="shadowBlur" min="1" max="32" value="10" />
          <span id="shadowBlurValue" class="mono">10</span> px
        </label>
        <label class="checkbox tight"><input type="checkbox" id="transparentBg" /> Transparent background (only person + outline)</label>
      </div>
    </fieldset>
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
    <p class="note">If your image already has transparency (for example output from background removal), this page reuses that alpha mask for cleaner/faster outlines. Otherwise it falls back to TensorFlow.js Body Segmentation (Apache-2.0).</p>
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
const outlineWidthInput = document.querySelector<HTMLInputElement>("#outlineWidth")!;
const outlineWidthValue = document.querySelector<HTMLSpanElement>("#outlineWidthValue")!;
const outlinePositionInput =
  document.querySelector<HTMLInputElement>("#outlinePosition")!;
const outlinePositionValue = document.querySelector<HTMLSpanElement>(
  "#outlinePositionValue",
)!;
const outlineRoundnessInput =
  document.querySelector<HTMLInputElement>("#outlineRoundness")!;
const outlineRoundnessValue = document.querySelector<HTMLSpanElement>(
  "#outlineRoundnessValue",
)!;
const outlineColorInput = document.querySelector<HTMLInputElement>("#outlineColor")!;
const shadowBlurWrap = document.querySelector<HTMLLabelElement>("#shadowBlurWrap")!;
const shadowBlurInput = document.querySelector<HTMLInputElement>("#shadowBlur")!;
const shadowBlurValue = document.querySelector<HTMLSpanElement>("#shadowBlurValue")!;
const transparentBgInput = document.querySelector<HTMLInputElement>("#transparentBg")!;

outlineWidthInput.addEventListener("input", () => {
  outlineWidthValue.textContent = outlineWidthInput.value;
});
outlinePositionInput.addEventListener("input", () => {
  const raw = Math.max(-100, Math.min(100, Number(outlinePositionInput.value) || 100));
  if (raw >= 95) {
    outlinePositionValue.textContent = "Outer";
  } else if (raw <= -95) {
    outlinePositionValue.textContent = "Inner";
  } else if (raw > 0) {
    outlinePositionValue.textContent = `Outer ${raw}%`;
  } else if (raw < 0) {
    outlinePositionValue.textContent = `Inner ${Math.abs(raw)}%`;
  } else {
    outlinePositionValue.textContent = "Centered";
  }
});
outlineRoundnessInput.addEventListener("input", () => {
  outlineRoundnessValue.textContent = outlineRoundnessInput.value;
});
for (const el of document.querySelectorAll<HTMLInputElement>(
  'input[name="outlineEffect"]',
)) {
  el.addEventListener("change", syncShadowControls);
}
shadowBlurInput.addEventListener("input", () => {
  shadowBlurValue.textContent = shadowBlurInput.value;
});
outlinePositionInput.dispatchEvent(new Event("input"));
outlineRoundnessInput.dispatchEvent(new Event("input"));
syncShadowControls();
shadowBlurValue.textContent = shadowBlurInput.value;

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

function outlineEffect(): PeopleOutlineEffect {
  const el = document.querySelector<HTMLInputElement>(
    'input[name="outlineEffect"]:checked',
  );
  return el?.value === "softShadow" ? "softShadow" : "stroke";
}

function syncShadowControls() {
  shadowBlurWrap.hidden = outlineEffect() !== "softShadow";
}

function colorFromPicker(hex: string): PeopleOutlineColor {
  const s = hex.replace("#", "");
  if (s.length < 6) {
    return { r: 255, g: 255, b: 255, a: 255 };
  }
  return {
    r: parseInt(s.slice(0, 2), 16),
    g: parseInt(s.slice(2, 4), 16),
    b: parseInt(s.slice(4, 6), 16),
    a: 255,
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
    const w = Math.max(1, Math.min(32, Number(outlineWidthInput.value) || 4));
    const outlineColor = colorFromPicker(outlineColorInput.value);
    const transparentBackground = transparentBgInput.checked;
    const effect = outlineEffect();
    const options: PeopleOutlineOptions = {
      outlineWidth: w,
      outlineColor,
      transparentBackground,
      outlineEffect: effect,
      shadowBlur: Math.max(1, Math.min(48, Number(shadowBlurInput.value) || 10)),
      outlinePosition: Math.max(
        -1,
        Math.min(1, (Number(outlinePositionInput.value) || 100) / 100),
      ),
      outlineRoundness: Math.max(
        0,
        Math.min(1, (Number(outlineRoundnessInput.value) || 0) / 100),
      ),
      peopleQuality: peopleQuality(),
    };

    let blob = await renderOutlineFromSourceAlpha(selectedFile, options, (msg) =>
      setProgress(true, msg, 35),
    );
    if (!blob) {
      blob = await renderPeopleWithOutline(
        selectedFile,
        peoplePipeline(),
        options,
        (msg) => setProgress(true, msg, 50),
      );
    }

    resultBlob = blob;
    outputObjectUrl = URL.createObjectURL(blob);
    previewOut.src = outputObjectUrl;
    previewOut.hidden = false;
    downloadBtn.disabled = false;
  } catch (e) {
    setError(e instanceof Error ? e.message : String(e));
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
  a.download = `${base}-people-outline.png`;
  a.click();
  URL.revokeObjectURL(a.href);
});

window.addEventListener("beforeunload", () => {
  revoke(inputObjectUrl);
  revoke(outputObjectUrl);
});
