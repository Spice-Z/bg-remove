import * as tf from "@tensorflow/tfjs-core";
import "@tensorflow/tfjs-backend-webgl";
import {
  createSegmenter,
  SupportedModels,
  toBinaryMask,
  type BodyPixSegmentationConfig,
} from "@tensorflow-models/body-segmentation";

export type PeoplePipeline = "bodypix" | "selfie";
export type PeopleQuality = "fast" | "balanced" | "best";
export type PeopleSegmentationOptions = { quality?: PeopleQuality };

let tfReady = false;
let activeSegmenter: Awaited<ReturnType<typeof createSegmenter>> | null = null;
let activePipeline: PeoplePipeline | null = null;
let activeQuality: PeopleQuality | null = null;

async function ensureTf(): Promise<void> {
  if (tfReady) return;
  await tf.setBackend("webgl");
  await tf.ready();
  tfReady = true;
}

function disposeSegmenter(): void {
  activeSegmenter?.dispose();
  activeSegmenter = null;
  activePipeline = null;
  activeQuality = null;
}

export async function loadImageFromFile(file: File): Promise<HTMLImageElement> {
  const url = URL.createObjectURL(file);
  try {
    const img = new Image();
    await new Promise<void>((resolve, reject) => {
      img.onload = () => resolve();
      img.onerror = () => reject(new Error("Could not load image"));
      img.src = url;
    });
    return img;
  } finally {
    URL.revokeObjectURL(url);
  }
}

function resolvePeopleQuality(options?: PeopleSegmentationOptions): PeopleQuality {
  return options?.quality ?? "balanced";
}

function bodyPixSegmentationConfig(quality: PeopleQuality): BodyPixSegmentationConfig {
  const internalResolution =
    quality === "best" ? "full" : quality === "balanced" ? "high" : "medium";
  return {
    multiSegmentation: true,
    segmentBodyParts: false,
    flipHorizontal: false,
    internalResolution,
    segmentationThreshold: 0.5,
  };
}

async function getSegmenter(pipeline: PeoplePipeline, quality: PeopleQuality) {
  await ensureTf();
  const needsNewModel =
    activePipeline !== pipeline ||
    (pipeline === "bodypix" && activeQuality !== quality);
  if (activeSegmenter && needsNewModel) disposeSegmenter();
  if (activeSegmenter) return activeSegmenter;

  if (pipeline === "bodypix") {
    const bodyPixModelConfig =
      quality === "best"
        ? {
            architecture: "ResNet50" as const,
            outputStride: 16 as const,
            quantBytes: 4 as const,
          }
        : quality === "fast"
          ? {
              architecture: "MobileNetV1" as const,
              outputStride: 16 as const,
              multiplier: 0.75 as const,
              quantBytes: 2 as const,
            }
          : {
              architecture: "MobileNetV1" as const,
              outputStride: 16 as const,
              multiplier: 1 as const,
              quantBytes: 4 as const,
            };
    activeSegmenter = await createSegmenter(
      SupportedModels.BodyPix,
      bodyPixModelConfig,
    );
  } else {
    activeSegmenter = await createSegmenter(
      SupportedModels.MediaPipeSelfieSegmentation,
      {
        runtime: "mediapipe",
        solutionPath: `${window.location.origin}/selfie_segmentation/`,
        modelType: "general",
      },
    );
  }
  activePipeline = pipeline;
  activeQuality = pipeline === "bodypix" ? quality : null;
  return activeSegmenter;
}

export function imageDataToPngBlob(imageData: ImageData): Promise<Blob> {
  const canvas = document.createElement("canvas");
  canvas.width = imageData.width;
  canvas.height = imageData.height;
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("2D context unavailable");
  ctx.putImageData(imageData, 0, 0);
  return new Promise((resolve, reject) => {
    canvas.toBlob((b) => {
      if (b) resolve(b);
      else reject(new Error("PNG encode failed"));
    }, "image/png");
  });
}

function alignMaskToImageSize(mask: ImageData, w: number, h: number): ImageData {
  if (mask.width === w && mask.height === h) return mask;
  const tmp = document.createElement("canvas");
  tmp.width = w;
  tmp.height = h;
  const tctx = tmp.getContext("2d");
  if (!tctx) throw new Error("2D context unavailable");
  const maskCanvas = document.createElement("canvas");
  maskCanvas.width = mask.width;
  maskCanvas.height = mask.height;
  maskCanvas.getContext("2d")!.putImageData(mask, 0, 0);
  tctx.imageSmoothingEnabled = true;
  tctx.imageSmoothingQuality = "high";
  tctx.drawImage(maskCanvas, 0, 0, w, h);
  return tctx.getImageData(0, 0, w, h);
}

function applyBinaryAlphaMask(
  image: HTMLImageElement,
  mask: ImageData,
): ImageData {
  const w = image.naturalWidth;
  const h = image.naturalHeight;
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("2D context unavailable");
  ctx.drawImage(image, 0, 0);
  const src = ctx.getImageData(0, 0, w, h);
  mask = alignMaskToImageSize(mask, w, h);

  const out = new ImageData(w, h);
  for (let i = 0; i < src.data.length; i += 4) {
    const ma = mask.data[i + 3];
    const sa = src.data[i + 3];
    out.data[i] = src.data[i];
    out.data[i + 1] = src.data[i + 1];
    out.data[i + 2] = src.data[i + 2];
    out.data[i + 3] = Math.round((sa * ma) / 255);
  }
  return out;
}

export type PeopleOutlineColor = { r: number; g: number; b: number; a: number };
export type PeopleOutlineOptions = {
  outlineWidth: number;
  outlineColor: PeopleOutlineColor;
  transparentBackground: boolean;
  outlinePosition?: number;
  outlineRoundness?: number;
  peopleQuality?: PeopleQuality;
};

function mergeBinaryMasks(masks: ImageData[], w: number, h: number): ImageData {
  const out = new ImageData(w, h);
  const d = out.data;
  for (const rawMask of masks) {
    const mask = alignMaskToImageSize(rawMask, w, h);
    const m = mask.data;
    for (let i = 0; i < d.length; i += 4) {
      if (m[i + 3] > 127) {
        d[i] = 255;
        d[i + 1] = 255;
        d[i + 2] = 255;
        d[i + 3] = 255;
      }
    }
  }
  return out;
}

export async function getBinaryPeopleMask(
  file: File,
  pipeline: PeoplePipeline,
  onStatus?: (message: string) => void,
  segmentationOptions?: PeopleSegmentationOptions,
): Promise<{ image: HTMLImageElement; mask: ImageData }> {
  const quality = resolvePeopleQuality(segmentationOptions);
  onStatus?.("Loading image…");
  const image = await loadImageFromFile(file);

  onStatus?.("Loading people segmentation model…");
  const segmenter = await getSegmenter(pipeline, quality);

  onStatus?.("Finding people…");
  let segmentations;
  if (pipeline === "bodypix") {
    const cfg = bodyPixSegmentationConfig(quality);
    segmentations = await segmenter.segmentPeople(image, cfg);
  } else {
    segmentations = await segmenter.segmentPeople(image, {
      flipHorizontal: false,
    });
  }

  if (!segmentations.length) {
    throw new Error(
      "No people detected. Try a clearer photo, the “Selfie” option if one person is prominent, or “Foreground (any subject)” for non‑people subjects.",
    );
  }

  onStatus?.("Building mask…");
  const w = image.naturalWidth;
  const h = image.naturalHeight;
  const masks = await Promise.all(
    segmentations.map((segmentation) =>
      toBinaryMask(
        segmentation,
        { r: 255, g: 255, b: 255, a: 255 },
        { r: 0, g: 0, b: 0, a: 0 },
        false,
        0.5,
      ),
    ),
  );
  const mask = mergeBinaryMasks(masks, w, h);
  return { image, mask };
}

function morphBinaryMask(
  src: Uint8Array,
  w: number,
  h: number,
  mode: "dilate" | "erode",
  includeDiagonals: boolean,
): Uint8Array {
  const out = new Uint8Array(w * h);
  const offsets = includeDiagonals
    ? [
        [-1, -1],
        [0, -1],
        [1, -1],
        [-1, 0],
        [0, 0],
        [1, 0],
        [-1, 1],
        [0, 1],
        [1, 1],
      ]
    : [
        [0, -1],
        [-1, 0],
        [0, 0],
        [1, 0],
        [0, 1],
      ];

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let dilateValue = 0;
      let erodeValue = 1;
      for (const [dx, dy] of offsets) {
        const nx = x + dx;
        const ny = y + dy;
        const inBounds = nx >= 0 && nx < w && ny >= 0 && ny < h;
        const isSet = inBounds && src[ny * w + nx] ? 1 : 0;
        if (mode === "dilate" && isSet) {
          dilateValue = 1;
          break;
        }
        if (mode === "erode" && !isSet) {
          erodeValue = 0;
          break;
        }
      }
      out[y * w + x] = mode === "dilate" ? dilateValue : erodeValue;
    }
  }
  return out;
}

function growOrShrinkMask(
  person: Uint8Array,
  w: number,
  h: number,
  steps: number,
  mode: "dilate" | "erode",
  roundness: number,
): Uint8Array {
  let out = person;
  let carry = 0;
  for (let k = 0; k < steps; k++) {
    carry += roundness;
    const useDiagonals = carry >= 1;
    if (useDiagonals) carry -= 1;
    out = morphBinaryMask(out, w, h, mode, useDiagonals);
  }
  return out;
}

function buildOutlineRing(
  person: Uint8Array,
  w: number,
  h: number,
  outlineWidth: number,
  outlinePosition: number,
  outlineRoundness: number,
): Uint8Array {
  const width = Math.max(1, Math.min(64, Math.round(outlineWidth)));
  const position = Math.max(-1, Math.min(1, outlinePosition));
  const roundness = Math.max(0, Math.min(1, outlineRoundness));
  const outerSteps = Math.max(0, Math.min(width, Math.round(width * ((position + 1) / 2))));
  const innerSteps = width - outerSteps;
  const dilated = growOrShrinkMask(person, w, h, outerSteps, "dilate", roundness);
  const eroded = growOrShrinkMask(person, w, h, innerSteps, "erode", roundness);
  const ring = new Uint8Array(w * h);
  for (let i = 0; i < w * h; i++) {
    ring[i] = dilated[i] && !eroded[i] ? 1 : 0;
  }
  return ring;
}

function maskToPersonBits(mask: ImageData, w: number, h: number): Uint8Array {
  const person = new Uint8Array(w * h);
  const d = mask.data;
  for (let i = 0, p = 0; i < w * h; i++, p += 4) {
    person[i] = d[p + 3] > 127 ? 1 : 0;
  }
  return person;
}

function renderOutlineImageDataFromMask(
  sourceRgba: ImageData,
  mask: ImageData,
  options: PeopleOutlineOptions,
): ImageData {
  const w = sourceRgba.width;
  const h = sourceRgba.height;
  const person = maskToPersonBits(mask, w, h);
  const ring = buildOutlineRing(
    person,
    w,
    h,
    options.outlineWidth,
    options.outlinePosition ?? 1,
    options.outlineRoundness ?? 0.6,
  );
  return compositePeopleOutline(
    sourceRgba,
    mask,
    ring,
    w,
    h,
    options.outlineColor,
    options.transparentBackground,
  );
}

function createMaskFromSourceAlpha(
  sourceRgba: ImageData,
): { mask: ImageData; hasCutoutAlpha: boolean } {
  const w = sourceRgba.width;
  const h = sourceRgba.height;
  const total = w * h;
  const mask = new ImageData(w, h);
  const src = sourceRgba.data;
  const m = mask.data;
  let visiblePixels = 0;
  let hiddenPixels = 0;

  for (let i = 0, p = 0; i < total; i++, p += 4) {
    const a = src[p + 3];
    if (a > 8) {
      visiblePixels += 1;
      m[p] = 255;
      m[p + 1] = 255;
      m[p + 2] = 255;
      m[p + 3] = 255;
    } else {
      hiddenPixels += 1;
    }
  }

  const hasCutoutAlpha =
    visiblePixels > total * 0.01 && hiddenPixels > total * 0.01;
  return { mask, hasCutoutAlpha };
}

/**
 * Paints a stroke around the mask. Optional transparent background keeps only
 * subject + outline; otherwise the full photo is kept.
 */
export function compositePeopleOutline(
  sourceRgba: ImageData,
  mask: ImageData,
  ring: Uint8Array,
  w: number,
  h: number,
  color: PeopleOutlineColor,
  transparentBackground: boolean,
): ImageData {
  if (sourceRgba.width !== w || sourceRgba.height !== h) {
    throw new Error("Source size does not match dimensions");
  }
  const out = new ImageData(w, h);
  const s = sourceRgba.data;
  const o = out.data;
  const m = mask.data;
  for (let i = 0, p = 0; i < w * h; i++, p += 4) {
    const inside = m[p + 3] > 127;
    if (ring[i]) {
      o[p] = color.r;
      o[p + 1] = color.g;
      o[p + 2] = color.b;
      o[p + 3] = color.a;
    } else if (inside) {
      o[p] = s[p];
      o[p + 1] = s[p + 1];
      o[p + 2] = s[p + 2];
      o[p + 3] = s[p + 3];
    } else if (transparentBackground) {
      o[p] = 0;
      o[p + 1] = 0;
      o[p + 2] = 0;
      o[p + 3] = 0;
    } else {
      o[p] = s[p];
      o[p + 1] = s[p + 1];
      o[p + 2] = s[p + 2];
      o[p + 3] = s[p + 3];
    }
  }
  return out;
}

function imageToImageData(image: HTMLImageElement): ImageData {
  const w = image.naturalWidth;
  const h = image.naturalHeight;
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("2D context unavailable");
  ctx.drawImage(image, 0, 0);
  return ctx.getImageData(0, 0, w, h);
}

export async function renderPeopleWithOutline(
  file: File,
  pipeline: PeoplePipeline,
  options: PeopleOutlineOptions,
  onStatus?: (message: string) => void,
): Promise<Blob> {
  const { image, mask } = await getBinaryPeopleMask(file, pipeline, onStatus, {
    quality: options.peopleQuality,
  });
  onStatus?.("Drawing outline…");
  const sourceRgba = imageToImageData(image);
  const out = renderOutlineImageDataFromMask(sourceRgba, mask, options);
  return imageDataToPngBlob(out);
}

export async function renderOutlineFromSourceAlpha(
  file: File,
  options: PeopleOutlineOptions,
  onStatus?: (message: string) => void,
): Promise<Blob | null> {
  onStatus?.("Loading image…");
  const image = await loadImageFromFile(file);
  const sourceRgba = imageToImageData(image);
  const { mask, hasCutoutAlpha } = createMaskFromSourceAlpha(sourceRgba);
  if (!hasCutoutAlpha) return null;
  onStatus?.("Using PNG alpha as mask…");
  const out = renderOutlineImageDataFromMask(sourceRgba, mask, options);
  return imageDataToPngBlob(out);
}

export async function removeEverythingExceptPeople(
  file: File,
  pipeline: PeoplePipeline,
  onStatus?: (message: string) => void,
  segmentationOptions?: PeopleSegmentationOptions,
): Promise<Blob> {
  const { image, mask } = await getBinaryPeopleMask(
    file,
    pipeline,
    onStatus,
    segmentationOptions,
  );
  onStatus?.("Compositing…");
  const out = applyBinaryAlphaMask(image, mask);
  return imageDataToPngBlob(out);
}
