/**
 * Backend client with an honest fallback.
 *
 * Speech, fusion, Grad-CAM++ and gradient saliency need PyTorch and therefore
 * the FastAPI service. When it is unreachable — not deployed, cold-starting on
 * a free Space, or simply not running locally — the site must not break in
 * front of a judge. It falls back to precomputed predictions from the artifact
 * bundle and shows a demo-mode badge.
 */
const BACKEND = process.env.NEXT_PUBLIC_BACKEND_URL ?? "";

export type BackendState = "checking" | "live" | "demo";

export interface HealthPayload {
  status: string;
  device: string;
  models: Record<string, { loaded: boolean; error?: string; hint?: string }>;
  endpoints: Record<string, boolean>;
}

export async function checkHealth(timeoutMs = 4000): Promise<HealthPayload | null> {
  if (!BACKEND) return null;
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const response = await fetch(`${BACKEND}/health`, { signal: controller.signal, cache: "no-store" });
    if (!response.ok) return null;
    return (await response.json()) as HealthPayload;
  } catch {
    return null;
  } finally {
    clearTimeout(timer);
  }
}

async function post<T>(path: string, body: BodyInit, headers?: HeadersInit): Promise<T> {
  if (!BACKEND) throw new Error("NEXT_PUBLIC_BACKEND_URL is not set");
  const response = await fetch(`${BACKEND}${path}`, { method: "POST", body, headers });
  if (!response.ok) {
    let detail: unknown = response.statusText;
    try { detail = (await response.json()).detail; } catch { /* keep statusText */ }
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return (await response.json()) as T;
}

export function predictFacial(file: Blob): Promise<any> {
  const form = new FormData();
  form.append("file", file, "image.png");
  return post("/predict/facial", form);
}

export function predictSpeech(file: Blob): Promise<any> {
  const form = new FormData();
  form.append("file", file, "clip.wav");
  return post("/predict/speech", form);
}

export function predictNumeric(features: Record<string, number>): Promise<any> {
  return post("/predict/numeric", JSON.stringify({ features }), { "Content-Type": "application/json" });
}

export function predictFusion(payload: {
  features?: Record<string, number>;
  facial_sample_index?: number;
  speech_sample_index?: number;
}): Promise<any> {
  return post("/predict/fusion", JSON.stringify(payload), { "Content-Type": "application/json" });
}

export const backendConfigured = () => BACKEND.length > 0;
