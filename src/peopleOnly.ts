import * as tf from "@tensorflow/tfjs-core";
import "@tensorflow/tfjs-backend-webgl";
import {
  createSegmenter,
  SupportedModels,
  toBinaryMask,
  type BodyPixSegmentationConfig,
} from "@tensorflow-models/body-segmentation";

export type PeoplePipeline = "bodypix" | "selfie";

let tfReady = false;
let activeSegmenter: Awaited<ReturnType<typeof createSegmenter>> | null = null;
let activePipeline: PeoplePipeline | null = null;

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

async function getSegmenter(pipeline: PeoplePipeline) {
  await ensureTf();
  if (activeSegmenter && activePipeline !== pipeline) disposeSegmenter();
  if (activeSegmenter) return activeSegmenter;

  if (pipeline === "bodypix") {
    activeSegmenter = await createSegmenter(SupportedModels.BodyPix, {
      architecture: "MobileNetV1",
      outputStride: 16,
      multiplier: 0.75,
      quantBytes: 2,
    });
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
  return activeSegmenter;
}

function imageDataToPngBlob(imageData: ImageData): Promise<Blob> {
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

  if (mask.width !== w || mask.height !== h) {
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
    mask = tctx.getImageData(0, 0, w, h);
  }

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

export async function removeEverythingExceptPeople(
  file: File,
  pipeline: PeoplePipeline,
  onStatus?: (message: string) => void,
): Promise<Blob> {
  onStatus?.("Loading image…");
  const image = await loadImageFromFile(file);

  onStatus?.("Loading people segmentation model…");
  const segmenter = await getSegmenter(pipeline);

  onStatus?.("Finding people…");
  let segmentations;
  if (pipeline === "bodypix") {
    const cfg: BodyPixSegmentationConfig = {
      multiSegmentation: false,
      segmentBodyParts: false,
      flipHorizontal: false,
    };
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
  const mask = await toBinaryMask(
    segmentations[0],
    { r: 255, g: 255, b: 255, a: 255 },
    { r: 0, g: 0, b: 0, a: 0 },
    false,
    0.5,
  );

  onStatus?.("Compositing…");
  const out = applyBinaryAlphaMask(image, mask);
  return imageDataToPngBlob(out);
}
