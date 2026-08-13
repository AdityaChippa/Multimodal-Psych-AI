"use client";
/**
 * Convert any browser-decodable audio into the exact WAV the model expects.
 *
 * Two problems this solves.
 *
 * `MediaRecorder` produces **webm/opus** (or ogg), never wav — the browser has
 * no wav encoder. Sending that to the backend fails, because librosa needs
 * ffmpeg to decode compressed formats and ffmpeg is not installed on a typical
 * Windows machine. But the browser *can* decode webm natively, so decoding
 * client-side and re-encoding as uncompressed PCM removes the dependency
 * entirely.
 *
 * Uploaded files have the same issue in reverse: an m4a or mp3 would fail
 * server-side for the same reason, and even a wav might be stereo, 44.1 kHz or
 * 24-bit. Routing everything through here guarantees the backend always
 * receives mono 16-bit PCM at the model's sample rate — the same format the
 * training pipeline produced.
 */

const TARGET_SAMPLE_RATE = 22050;

/** Pick a container the browser can actually record. Safari differs from Chrome. */
export function preferredRecordingMimeType(): string | undefined {
  if (typeof MediaRecorder === "undefined") return undefined;
  const candidates = [
    "audio/webm;codecs=opus",
    "audio/webm",
    "audio/ogg;codecs=opus",
    "audio/mp4",
  ];
  return candidates.find((type) => MediaRecorder.isTypeSupported(type));
}

/**
 * Decode `blob`, downmix to mono, resample, and encode as a 16-bit PCM WAV.
 *
 * Throws if the browser cannot decode the input — the caller reports that to
 * the user rather than sending something the backend will reject.
 */
export async function toMonoWav(blob: Blob, sampleRate = TARGET_SAMPLE_RATE): Promise<Blob> {
  const bytes = await blob.arrayBuffer();

  const AudioCtor: typeof AudioContext =
    window.AudioContext ?? (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
  if (!AudioCtor) throw new Error("This browser has no Web Audio support.");

  const context = new AudioCtor();
  let decoded: AudioBuffer;
  try {
    decoded = await context.decodeAudioData(bytes.slice(0));
  } catch {
    throw new Error(
      "This browser could not decode that audio file. Try a .wav, .mp3 or .m4a.",
    );
  } finally {
    void context.close();
  }

  const mono = await resampleToMono(decoded, sampleRate);
  return encodeWav(mono, sampleRate);
}

/** Downmix every channel and resample, using an offline render for quality. */
async function resampleToMono(buffer: AudioBuffer, sampleRate: number): Promise<Float32Array> {
  const frames = Math.max(1, Math.ceil(buffer.duration * sampleRate));
  const OfflineCtor: typeof OfflineAudioContext =
    window.OfflineAudioContext
    ?? (window as unknown as { webkitOfflineAudioContext: typeof OfflineAudioContext }).webkitOfflineAudioContext;

  if (!OfflineCtor) {
    // Fallback: average the channels at the original rate. Slightly lower
    // quality than a proper resample, but it never fails.
    return averageChannels(buffer);
  }

  const offline = new OfflineCtor(1, frames, sampleRate);
  const source = offline.createBufferSource();
  source.buffer = buffer;
  source.connect(offline.destination);
  source.start();
  const rendered = await offline.startRendering();
  return rendered.getChannelData(0).slice();
}

function averageChannels(buffer: AudioBuffer): Float32Array {
  const length = buffer.length;
  const out = new Float32Array(length);
  for (let channel = 0; channel < buffer.numberOfChannels; channel += 1) {
    const data = buffer.getChannelData(channel);
    for (let i = 0; i < length; i += 1) out[i] += data[i];
  }
  for (let i = 0; i < length; i += 1) out[i] /= buffer.numberOfChannels;
  return out;
}

/** Minimal 16-bit PCM WAV writer — 44-byte canonical header plus samples. */
function encodeWav(samples: Float32Array, sampleRate: number): Blob {
  const bytesPerSample = 2;
  const buffer = new ArrayBuffer(44 + samples.length * bytesPerSample);
  const view = new DataView(buffer);

  const writeString = (offset: number, text: string) => {
    for (let i = 0; i < text.length; i += 1) view.setUint8(offset + i, text.charCodeAt(i));
  };

  writeString(0, "RIFF");
  view.setUint32(4, 36 + samples.length * bytesPerSample, true);
  writeString(8, "WAVE");
  writeString(12, "fmt ");
  view.setUint32(16, 16, true);                                   // PCM chunk size
  view.setUint16(20, 1, true);                                    // format = PCM
  view.setUint16(22, 1, true);                                    // mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * bytesPerSample, true);          // byte rate
  view.setUint16(32, bytesPerSample, true);                       // block align
  view.setUint16(34, 16, true);                                   // bits per sample
  writeString(36, "data");
  view.setUint32(40, samples.length * bytesPerSample, true);

  let offset = 44;
  for (let i = 0; i < samples.length; i += 1) {
    // Clamp before scaling: values slightly outside [-1, 1] would wrap around
    // and turn a loud passage into audible garbage.
    const clamped = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff, true);
    offset += bytesPerSample;
  }

  return new Blob([buffer], { type: "audio/wav" });
}