"use client";
/**
 * Client-side ONNX inference.
 *
 * The facial and numeric models run in the browser so those pages work with no
 * backend at all. The preprocessing here must match training exactly — the
 * constants come from `models/preprocessing.json`, written by the export step,
 * rather than being retyped.
 */
import type { InferenceSession, Tensor } from "onnxruntime-web";

let ortModule: typeof import("onnxruntime-web") | null = null;
const sessions = new Map<string, InferenceSession>();
let preprocessing: any = null;

async function ort() {
  if (!ortModule) {
    ortModule = await import("onnxruntime-web");
    ortModule.env.wasm.numThreads = 1;
    ortModule.env.wasm.simd = true;
  }
  return ortModule;
}

export async function getPreprocessing(): Promise<any> {
  if (!preprocessing) {
    const response = await fetch("/artifacts/models/preprocessing.json", { cache: "force-cache" });
    if (!response.ok) throw new Error("preprocessing.json is missing — run script 09");
    preprocessing = await response.json();
  }
  return preprocessing;
}

async function session(name: string): Promise<InferenceSession> {
  const cached = sessions.get(name);
  if (cached) return cached;
  const runtime = await ort();
  const created = await runtime.InferenceSession.create(`/artifacts/models/${name}.onnx`, {
    executionProviders: ["wasm"],
    graphOptimizationLevel: "all",
  });
  sessions.set(name, created);
  return created;
}

/** Resize to the model's input size, replicate to 3 channels, normalise. */
export async function imageToTensor(image: ImageData | HTMLCanvasElement): Promise<Tensor> {
  const runtime = await ort();
  const config = (await getPreprocessing()).facial;
  const size = config.input_shape[2] as number;

  const canvas = document.createElement("canvas");
  canvas.width = size; canvas.height = size;
  const context = canvas.getContext("2d");
  if (!context) throw new Error("canvas 2d context unavailable");

  if (image instanceof HTMLCanvasElement) {
    context.drawImage(image, 0, 0, size, size);
  } else {
    const source = document.createElement("canvas");
    source.width = image.width; source.height = image.height;
    source.getContext("2d")!.putImageData(image, 0, 0);
    context.drawImage(source, 0, 0, size, size);
  }

  const { data } = context.getImageData(0, 0, size, size);
  const mean = config.normalize_mean as number[];
  const std = config.normalize_std as number[];
  const out = new Float32Array(3 * size * size);

  for (let i = 0; i < size * size; i += 1) {
    // Luminance, matching cv2.IMREAD_GRAYSCALE, then replicated per channel.
    const grey = (0.299 * data[i * 4] + 0.587 * data[i * 4 + 1] + 0.114 * data[i * 4 + 2]) / 255;
    for (let c = 0; c < 3; c += 1) out[c * size * size + i] = (grey - mean[c]) / std[c];
  }
  return new runtime.Tensor("float32", out, [1, 3, size, size]);
}

export async function runFacial(tensor: Tensor): Promise<Float32Array> {
  const model = await session("facial_classifier");
  const output = await model.run({ image: tensor });
  return output[model.outputNames[0]].data as Float32Array;
}

/**
 * Reproduce the four engineered features and the standardisation, exactly as
 * `NumericPreprocessor` does server-side.
 */
export async function numericToTensor(raw: Record<string, number>): Promise<Tensor> {
  const runtime = await ort();
  const config = (await getPreprocessing()).numeric;
  const EPS = 1e-6;
  const filled: Record<string, number> = {};
  for (const name of config.base_features as string[]) {
    const value = raw[name];
    filled[name] = Number.isFinite(value) ? value : config.medians[name];
  }

  const z = (name: string) => (filled[name] - config.raw_mean[name]) / config.raw_std[name];
  const derived: Record<string, number> = {
    idle_usage_ratio: filled.Idle_Time_Min / (filled.Daily_App_Usage_Min + EPS),
    hrv_hr_ratio: filled.HRV_Index / (filled.Heart_Rate_BPM + EPS),
    physio_composite: (z("Heart_Rate_BPM") - z("HRV_Index") + z("GSR_Level") + z("Skin_Temperature")) / 4,
    engagement_composite: (z("Social_Engagement") + z("Session_Frequency") - z("Idle_Time_Min")) / 3,
  };

  const names = config.feature_names as string[];
  const out = new Float32Array(names.length);
  names.forEach((name, i) => {
    const value = name in derived ? derived[name] : filled[name];
    out[i] = (value - config.scale_mean[name]) / config.scale_std[name];
  });
  return new runtime.Tensor("float32", out, [1, names.length]);
}

export async function runNumeric(tensor: Tensor): Promise<{ probabilities: Float32Array; scores: number[] }> {
  const classifier = await session("numeric_classifier");
  const regressor = await session("numeric_regressor");
  const config = (await getPreprocessing()).numeric;

  const clsOut = await classifier.run({ features: tensor });
  const regOut = await regressor.run({ features: tensor });
  const standardised = regOut[regressor.outputNames[0]].data as Float32Array;

  // The ONNX graph stays a pure function of the model; inverse standardisation
  // happens here using the exported target statistics.
  const targets = config.regression_targets as string[];
  const scores = targets.map((name, i) => standardised[i] * config.target_std[name] + config.target_mean[name]);

  return { probabilities: clsOut[classifier.outputNames[0]].data as Float32Array, scores };
}

export const softmaxArgmax = (values: ArrayLike<number>): number => {
  let best = 0;
  for (let i = 1; i < values.length; i += 1) if (values[i] > values[best]) best = i;
  return best;
};
