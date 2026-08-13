"use client";
/**
 * /speech — gallery clip or microphone recording.
 *
 * Speech inference needs PyTorch, so this page depends on the backend. When it
 * is unreachable, precomputed saliency samples from the test split are shown
 * instead of an error — the page still demonstrates the explanation, it just
 * says the numbers are precomputed.
 */
import { useCallback, useEffect, useRef, useState } from "react";
import { getGallery, getSaliencyIndex } from "@/lib/artifacts";
import { predictSpeech } from "@/lib/api";
import { recordRun } from "@/lib/history";
import { BackendBadge, useBackend } from "@/components/BackendStatus";
import { Empty, ProbabilityBars, Reveal, Spinner, StressBadge } from "@/components/ui";
import { getPreprocessing } from "@/lib/onnx";
import { preferredRecordingMimeType, toMonoWav } from "@/lib/audio";
import type { GallerySpeech } from "@/lib/types";

type Result = {
  names: string[]; probabilities: number[]; emotion: string; stress: string;
  confidence: number; attention: number[]; attentionTimes: number[];
  saliency: number[]; saliencyTimes: number[]; agreement: number;
  melPng: string | null; audioUrl: string | null; live: boolean;
};

export default function SpeechPage() {
  const backend = useBackend();
  const [gallery, setGallery] = useState<GallerySpeech[]>([]);
  const [precomputed, setPrecomputed] = useState<any[]>([]);
  const [mapping, setMapping] = useState<Record<string, string>>({});
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<Result | null>(null);
  const [recording, setRecording] = useState(false);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);

  useEffect(() => {
    getGallery().then((g) => setGallery(g?.speech ?? []));
    getSaliencyIndex().then((s) => setPrecomputed(s?.samples ?? []));
    // The speech mapping lives in config; mirror it here for the bar colours.
    getPreprocessing().then(() => {}).catch(() => {});
    setMapping({
      neutral: "Healthy", calm: "Healthy", happy: "Healthy",
      sad: "Mild_Stress", surprised: "Mild_Stress",
      fearful: "Moderate_Stress", angry: "Moderate_Stress", disgust: "Severe_Stress",
    });
  }, []);

  const analyse = useCallback(async (blob: Blob, audioUrl: string | null) => {
    setBusy(true); setError(null);
    try {
      // Convert in the browser to mono 16-bit PCM at the model's sample rate.
      // MediaRecorder emits webm/opus and uploads may be mp3/m4a/stereo — the
      // backend would need ffmpeg for any of those, which is usually absent on
      // Windows. The browser decodes them natively, so converting here removes
      // the dependency. If conversion fails, send the original and let the
      // server try.
      let payloadBlob = blob;
      try {
        payloadBlob = await toMonoWav(blob);
      } catch (conversionError) {
        console.warn("Client-side WAV conversion failed:", conversionError);
      }
      const response = await predictSpeech(payloadBlob);
      const payload: Result = {
        names: response.class_names, probabilities: response.probabilities,
        emotion: response.predicted_emotion, stress: response.stress_level,
        confidence: response.confidence,
        attention: response.attention, attentionTimes: response.attention_times,
        saliency: response.saliency, saliencyTimes: response.saliency_times,
        agreement: response.attention_saliency_agreement,
        melPng: `data:image/png;base64,${response.mel_png_base64}`,
        audioUrl, live: true,
      };
      setResult(payload);
      await recordRun({
        page: "speech", predicted: payload.stress, confidence: payload.confidence,
        detail: payload.emotion, live: true,
      });
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }, []);

  const showPrecomputed = (sample: any) => {
    setError(null);
    setResult({
      names: sample.class_names, probabilities: sample.probabilities,
      emotion: sample.predicted_class, stress: sample.stress_label,
      confidence: sample.confidence,
      attention: sample.attention, attentionTimes: sample.attention_times,
      saliency: sample.saliency, saliencyTimes: sample.saliency_times,
      agreement: sample.attention_saliency_agreement,
      melPng: `/artifacts/speech_saliency_samples/${sample.image}`,
      audioUrl: null, live: false,
    });
  };

  const pickSample = async (item: GallerySpeech) => {
    if (backend !== "live") {
      const match = precomputed.find((s) => s.sample_index === item.index) ?? precomputed[0];
      if (match) showPrecomputed(match);
      else setError("Backend unavailable and no precomputed sample matches this clip.");
      return;
    }
    const response = await fetch(`/artifacts/${item.file}`);
    const blob = await response.blob();
    analyse(blob, URL.createObjectURL(blob));
  };

  const onFile = (file: File) => {
    analyse(file, URL.createObjectURL(file));
  };

  const startRecording = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const mimeType = preferredRecordingMimeType();
      const recorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined);
      chunksRef.current = [];
      recorder.ondataavailable = (event) => chunksRef.current.push(event.data);
      recorder.onstop = () => {
        stream.getTracks().forEach((t) => t.stop());
        const blob = new Blob(chunksRef.current, { type: recorder.mimeType });
        analyse(blob, URL.createObjectURL(blob));
      };
      recorder.start();
      recorderRef.current = recorder;
      setRecording(true);
      // The model consumes a fixed 3-second window; recording longer only adds
      // audio the preprocessing will crop away.
      setTimeout(() => { if (recorder.state === "recording") { recorder.stop(); setRecording(false); } }, 3200);
    } catch {
      setError("Microphone access was denied or is unavailable in this browser.");
    }
  };

  return (
    <div className="mx-auto max-w-[1200px] px-6 py-12">
      <Reveal>
        <p className="label">Objective 1 · speech indicators</p>
        <h1 className="text-headline mt-3">Speech emotion</h1>
        <p className="mt-4 max-w-readable text-sm leading-relaxed text-muted">
          An 8-class emotion model over log-mel spectrograms, evaluated on speakers it never
          heard during training. Attention weights show what the model pooled; gradient
          saliency is an independent causal check on them.
        </p>
        <div className="mt-4"><BackendBadge state={backend} /></div>
      </Reveal>

      <div className="mt-10 grid gap-8 lg:grid-cols-[1fr_1.2fr]">
        <div className="space-y-6">
          <div className="panel p-5">
            <p className="label mb-3">Provide audio</p>
            <div className="flex flex-wrap gap-2">
              <label className={`cursor-pointer border border-ink px-4 py-2 font-mono text-xs uppercase tracking-wider hover:bg-ink hover:text-canvas ${backend !== "live" ? "pointer-events-none opacity-40" : ""}`}>
                Upload audio
                <input type="file" accept="audio/*,.wav,.mp3,.m4a,.ogg,.webm" className="hidden"
                  disabled={backend !== "live"}
                  onChange={(e) => e.target.files?.[0] && onFile(e.target.files[0])} />
              </label>
              <button onClick={startRecording} disabled={recording || backend !== "live"}
                className="border border-ink px-4 py-2 font-mono text-xs uppercase tracking-wider hover:bg-ink hover:text-canvas disabled:opacity-40">
                {recording ? "recording…" : "Record 3 seconds"}
              </button>
            </div>
            <p className="mt-3 text-xs leading-relaxed text-muted">
              Anything the browser can decode works — wav, mp3, m4a, ogg. It is converted to
              mono 22.05 kHz here, so the backend receives exactly the format the model was
              trained on. Only the middle 3 seconds are analysed.
            </p>
            {backend !== "live" && (
              <p className="mt-2 text-xs text-muted">
                Both need the inference backend, which is not reachable. Pick a clip below to
                see precomputed results instead.
              </p>
            )}
          </div>

          <div className="panel p-5">
            <p className="label mb-3">Test-split clips ({gallery.length})</p>
            {gallery.length === 0 ? (
              <Empty title="Gallery not available" hint="run scripts/09_export_web_artifacts.py" />
            ) : (
              <ul className="max-h-80 space-y-1 overflow-auto">
                {gallery.map((item) => (
                  <li key={item.index}>
                    <button onClick={() => pickSample(item)}
                      className="flex w-full items-center justify-between border-b border-hairline py-2 text-left hover:bg-canvas">
                      <span className="font-mono text-xs">{item.emotion}</span>
                      <span className="font-mono text-[10px] uppercase tracking-wider text-muted">
                        actor {item.actor} · {item.sex}
                      </span>
                    </button>
                  </li>
                ))}
              </ul>
            )}
          </div>
        </div>

        <div className="space-y-6">
          {busy && <div className="panel p-6"><Spinner label="running speech inference" /></div>}
          {error && <div className="panel border-severity-severe p-5 text-sm">{error}</div>}
          {!busy && !result && !error && <Empty title="No prediction yet" hint="pick a clip or record" />}

          {result && !busy && (
            <>
              <div className="panel p-6">
                <div className="flex items-start justify-between gap-4">
                  <div>
                    <p className="label">Predicted emotion</p>
                    <p className="mt-2 text-title">{result.emotion}</p>
                    {!result.live && (
                      <p className="mt-1 font-mono text-[10px] uppercase tracking-wider text-muted">
                        precomputed · backend unavailable
                      </p>
                    )}
                  </div>
                  <StressBadge label={result.stress} confidence={result.confidence} />
                </div>
                {result.audioUrl && (
                  <audio controls src={result.audioUrl} className="mt-4 w-full" />
                )}
                <div className="mt-6">
                  <p className="label mb-3">8-emotion probabilities</p>
                  <ProbabilityBars names={result.names} values={result.probabilities} mapping={mapping} />
                </div>
              </div>

              <div className="panel p-6">
                <p className="label mb-1">Mel-spectrogram with attention</p>
                <p className="mb-4 text-xs leading-relaxed text-muted">
                  Attention/saliency agreement{" "}
                  <span className="num">{result.agreement.toFixed(3)}</span>. Where the two
                  curves agree, the explanation is stronger than either alone — a high
                  attention weight by itself does not prove the model used that frame causally.
                </p>
                {result.melPng && (
                  // eslint-disable-next-line @next/next/no-img-element
                  <img src={result.melPng} alt="mel spectrogram" className="w-full border border-hairline" />
                )}
                <SaliencyCurves
                  attention={result.attention} attentionTimes={result.attentionTimes}
                  saliency={result.saliency} saliencyTimes={result.saliencyTimes}
                />
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
}

/** Both curves on one time axis, drawn client-side from the raw arrays. */
function SaliencyCurves({ attention, attentionTimes, saliency, saliencyTimes }: {
  attention: number[]; attentionTimes: number[]; saliency: number[]; saliencyTimes: number[];
}) {
  const width = 600, height = 90;
  const path = (values: number[], times: number[]) => {
    if (!values.length) return "";
    const maxTime = times[times.length - 1] || 1;
    const maxValue = Math.max(...values, 1e-9);
    return values
      .map((v, i) => `${i === 0 ? "M" : "L"}${(times[i] / maxTime) * width},${height - (v / maxValue) * height}`)
      .join(" ");
  };
  return (
    <div className="mt-4">
      <svg viewBox={`0 0 ${width} ${height}`} className="w-full" role="img"
        aria-label="attention and gradient saliency over time">
        <path d={path(saliency, saliencyTimes)} fill="none" stroke="#C1642E" strokeWidth="1.5" opacity="0.75" />
        <path d={path(attention, attentionTimes)} fill="none" stroke="#0A0A0A" strokeWidth="1.8" />
      </svg>
      <div className="mt-2 flex gap-5">
        <span className="label"><span className="mr-1.5 inline-block h-px w-4 bg-ink align-middle" />attention</span>
        <span className="label"><span className="mr-1.5 inline-block h-px w-4 bg-severity-moderate align-middle" />gradient saliency</span>
      </div>
    </div>
  );
}
