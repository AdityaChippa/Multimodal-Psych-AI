"use client";
/**
 * /facial — gallery, upload or camera capture.
 *
 * Classification runs client-side via ONNX, so this page works with no backend
 * at all. Grad-CAM++ needs autograd and therefore the backend; when it is
 * unreachable the prediction still renders and the overlay panel says why it is
 * absent, rather than the page failing.
 */
import { useCallback, useEffect, useRef, useState } from "react";
import { getGallery } from "@/lib/artifacts";
import { predictFacial } from "@/lib/api";
import { imageToTensor, runFacial, getPreprocessing, softmaxArgmax } from "@/lib/onnx";
import { recordRun } from "@/lib/history";
import { severityColor } from "@/lib/format";
import { BackendBadge, useBackend } from "@/components/BackendStatus";
import { Empty, ProbabilityBars, Reveal, Spinner, StressBadge } from "@/components/ui";
import type { GalleryFacial } from "@/lib/types";

type Result = {
  names: string[]; probabilities: number[]; emotion: string;
  stress: string; confidence: number; cam: number[][] | null; live: boolean;
};

export default function FacialPage() {
  const backend = useBackend();
  const [gallery, setGallery] = useState<GalleryFacial[]>([]);
  const [mapping, setMapping] = useState<Record<string, string>>({});
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<Result | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [camera, setCamera] = useState(false);
  const videoRef = useRef<HTMLVideoElement>(null);
  const streamRef = useRef<MediaStream | null>(null);

  useEffect(() => {
    getGallery().then((g) => setGallery(g?.facial ?? []));
    getPreprocessing().then((p) => setMapping(p.facial.stress_mapping)).catch(() => {});
  }, []);

  // Releasing the camera on unmount matters: a live webcam light left on after
  // navigating away is alarming and looks like a bug.
  useEffect(() => () => { streamRef.current?.getTracks().forEach((t) => t.stop()); }, []);

  const analyse = useCallback(async (blob: Blob, dataUrl: string) => {
    setBusy(true); setError(null); setPreview(dataUrl);
    try {
      let payload: Result;
      if (backend === "live") {
        const response = await predictFacial(blob);
        payload = {
          names: response.class_names, probabilities: response.probabilities,
          emotion: response.predicted_emotion, stress: response.stress_level,
          confidence: response.confidence, cam: response.gradcam, live: true,
        };
      } else {
        const bitmap = await createImageBitmap(blob);
        const canvas = document.createElement("canvas");
        canvas.width = bitmap.width; canvas.height = bitmap.height;
        canvas.getContext("2d")!.drawImage(bitmap, 0, 0);
        const probabilities = Array.from(await runFacial(await imageToTensor(canvas)));
        const config = (await getPreprocessing()).facial;
        const index = softmaxArgmax(probabilities);
        payload = {
          names: config.class_names, probabilities,
          emotion: config.class_names[index],
          stress: config.stress_mapping[config.class_names[index]],
          confidence: probabilities[index], cam: null, live: false,
        };
      }
      setResult(payload);
      await recordRun({
        page: "facial", predicted: payload.stress, confidence: payload.confidence,
        detail: payload.emotion, live: payload.live,
      });
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }, [backend]);

  const onFile = (file: File) => {
    const reader = new FileReader();
    reader.onload = () => analyse(file, reader.result as string);
    reader.readAsDataURL(file);
  };

  const pickSample = async (item: GalleryFacial) => {
    const response = await fetch(`/artifacts/${item.file}`);
    const blob = await response.blob();
    analyse(blob, URL.createObjectURL(blob));
  };

  const startCamera = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "user" } });
      streamRef.current = stream; setCamera(true);
      if (videoRef.current) { videoRef.current.srcObject = stream; await videoRef.current.play(); }
    } catch {
      setError("Camera access was denied or is unavailable in this browser.");
    }
  };

  const capture = () => {
    const video = videoRef.current;
    if (!video) return;
    const canvas = document.createElement("canvas");
    const side = Math.min(video.videoWidth, video.videoHeight);
    canvas.width = side; canvas.height = side;
    canvas.getContext("2d")!.drawImage(
      video, (video.videoWidth - side) / 2, (video.videoHeight - side) / 2, side, side, 0, 0, side, side,
    );
    canvas.toBlob((blob) => { if (blob) analyse(blob, canvas.toDataURL()); }, "image/png");
    streamRef.current?.getTracks().forEach((t) => t.stop());
    setCamera(false);
  };

  return (
    <div className="mx-auto max-w-[1200px] px-6 py-12">
      <Reveal>
        <p className="label">Objective 1 · facial indicators</p>
        <h1 className="text-headline mt-3">Facial expression</h1>
        <p className="mt-4 max-w-readable text-sm leading-relaxed text-muted">
          A 7-class emotion classifier, mapped to a stress level using the organisers&apos;
          table. Classification runs entirely in your browser via ONNX; the Grad-CAM++
          overlay needs the PyTorch backend.
        </p>
        <div className="mt-4"><BackendBadge state={backend} /></div>
      </Reveal>

      <div className="mt-10 grid gap-8 lg:grid-cols-[1fr_1.1fr]">
        <div className="space-y-6">
          <div className="panel p-5">
            <p className="label mb-3">Provide an image</p>
            <div className="flex flex-wrap gap-2">
              <label className="cursor-pointer border border-ink px-4 py-2 font-mono text-xs uppercase tracking-wider hover:bg-ink hover:text-canvas">
                Upload
                <input type="file" accept="image/*" className="hidden"
                  onChange={(e) => e.target.files?.[0] && onFile(e.target.files[0])} />
              </label>
              <button onClick={startCamera}
                className="border border-ink px-4 py-2 font-mono text-xs uppercase tracking-wider hover:bg-ink hover:text-canvas">
                Camera
              </button>
            </div>
            {camera && (
              <div className="mt-4">
                <video ref={videoRef} playsInline muted className="w-full max-w-xs border border-hairline" />
                <button onClick={capture} className="mt-2 border border-ink px-4 py-2 font-mono text-xs uppercase">
                  Capture
                </button>
              </div>
            )}
          </div>

          <div className="panel p-5">
            <p className="label mb-3">Or pick from the test split ({gallery.length})</p>
            {gallery.length === 0 ? (
              <Empty title="Gallery not available" hint="run scripts/09_export_web_artifacts.py" />
            ) : (
              <div className="grid grid-cols-6 gap-1.5">
                {gallery.slice(0, 30).map((item) => (
                  <button key={item.index} onClick={() => pickSample(item)}
                    title={`${item.emotion} → ${item.stress_label}`}
                    className="group relative aspect-square overflow-hidden border border-hairline hover:border-ink">
                    {/* eslint-disable-next-line @next/next/no-img-element */}
                    <img src={`/artifacts/${item.file}`} alt={item.emotion}
                      className="h-full w-full object-cover grayscale transition group-hover:grayscale-0" />
                    <span className="absolute inset-x-0 bottom-0 h-1"
                      style={{ background: severityColor(item.stress_label) }} />
                  </button>
                ))}
              </div>
            )}
          </div>
        </div>

        <div className="space-y-6">
          {busy && <div className="panel p-6"><Spinner label="running inference" /></div>}
          {error && <div className="panel border-severity-severe p-5 text-sm">{error}</div>}
          {!busy && !result && !error && (
            <Empty title="No prediction yet" hint="upload, capture, or pick a sample" />
          )}

          {result && !busy && (
            <>
              <div className="panel p-6">
                <div className="flex items-start justify-between gap-4">
                  <div>
                    <p className="label">Predicted</p>
                    <p className="mt-2 text-title">{result.emotion}</p>
                  </div>
                  <StressBadge label={result.stress} confidence={result.confidence} />
                </div>
                <div className="mt-6">
                  <p className="label mb-3">7-emotion probabilities</p>
                  <ProbabilityBars names={result.names} values={result.probabilities} mapping={mapping} />
                </div>
              </div>

              <div className="panel p-6">
                <p className="label mb-3">Grad-CAM++ · where the model looked</p>
                {result.cam ? (
                  <CamOverlay image={preview} cam={result.cam} />
                ) : (
                  <p className="text-xs leading-relaxed text-muted">
                    The heatmap requires autograd and therefore the inference backend, which is
                    not reachable. The classification above is real and was computed in your
                    browser. Precomputed Grad-CAM++ overlays for the test split are on the
                    Results page.
                  </p>
                )}
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
}

/** Renders the raw CAM array over the input — the site draws it, not the server. */
function CamOverlay({ image, cam }: { image: string | null; cam: number[][] }) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const context = canvas.getContext("2d");
    if (!context) return;
    const size = 256;
    canvas.width = size; canvas.height = size;

    const draw = () => {
      const n = cam.length;
      const cell = size / n;
      for (let y = 0; y < n; y += 1) {
        for (let x = 0; x < n; x += 1) {
          const v = Math.min(1, Math.max(0, cam[y][x]));
          // Warm ramp, matching the offline 'inferno' export closely enough to
          // read as the same explanation.
          const r = Math.round(255 * Math.min(1, v * 1.6));
          const g = Math.round(160 * Math.max(0, v - 0.35) * 1.5);
          const b = Math.round(90 * Math.max(0, 0.5 - v) * 2);
          context.fillStyle = `rgba(${r},${g},${b},${0.15 + 0.5 * v})`;
          context.fillRect(x * cell, (n - 1 - y) * cell, cell + 1, cell + 1);
        }
      }
    };

    if (image) {
      const img = new Image();
      img.onload = () => { context.drawImage(img, 0, 0, size, size); draw(); };
      img.src = image;
    } else { draw(); }
  }, [image, cam]);

  return (
    <div>
      <canvas ref={canvasRef} className="w-full max-w-[256px] border border-hairline" />
      <p className="mt-2 font-mono text-[10px] uppercase tracking-wider text-muted">
        computed live · rendered client-side from the raw activation map
      </p>
    </div>
  );
}
