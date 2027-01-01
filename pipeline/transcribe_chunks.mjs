// Persistent Cohere Transcribe 2 (or Nano) chunk transcriber for transcribe_with_speakers.py.
// Reads a JSON request file containing audioPath, modelFile, backend, threads, and chunks:
// [{ id, startSec, endSec }], loads the model ONCE, transcribes every piece, and writes
// JSON output with word timestamps shifted back to the original recording timeline.
// Usage: node transcribe_chunks.mjs <requestJsonPath> <outputJsonPath>
import { spawn } from "node:child_process";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { constants, setPriority } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

setPriority(constants.priority.PRIORITY_BELOW_NORMAL);

const [requestPath, outputPath] = process.argv.slice(2);
if (!requestPath || !outputPath) {
  console.error("Usage: node transcribe_chunks.mjs <requestJsonPath> <outputJsonPath>");
  process.exit(1);
}

const scriptDir = dirname(fileURLToPath(import.meta.url));
const request = JSON.parse(readFileSync(requestPath, "utf8"));
const modelFiles = {
  cohere2: "cohere-transcribe-2.0-Q8_0.gguf",
  nano: "cohere-transcribe-2.0-nano-Q8_0.gguf",
};
const modelFileName = modelFiles[request.model] ?? request.model;
const modelsDir = resolve(process.env.T3_AUDIO_MODELS_DIR || join(scriptDir, "../models"));
const modelPath = join(modelsDir, modelFileName);
const vadPath = resolve(process.env.T3_AUDIO_SILERO_VAD_GGUF || join(modelsDir, "silero-vad-v6.2-F32.gguf"));
const maxThreads = Math.min(Number(request.threads ?? process.env.T3_AUDIO_THREADS ?? 4), 4);
const sampleRate = 16000;

const transcribeCppSpecifier = process.env.T3_AUDIO_TRANSCRIBE_CPP
  ? pathToFileURL(resolve(process.env.T3_AUDIO_TRANSCRIBE_CPP)).href
  : "transcribe-cpp";
const speech = await import(transcribeCppSpecifier);
const { createSpeechAudio } = await import(
  pathToFileURL(join(scriptDir, "../third_party/t3-code/audio.ts")).href
);

function loadPcm16kFloat32(filePath) {
  const bytes = readFileSync(filePath);
  if (filePath.toLowerCase().endsWith(".f32")) {
    return new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4).slice();
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let offset = 12;
  let audioFormat = 1;
  let numChannels = 1;
  let bitsPerSample = 16;
  let rate = 16000;
  while (offset + 8 <= bytes.byteLength) {
    const id = String.fromCharCode(bytes[offset], bytes[offset + 1], bytes[offset + 2], bytes[offset + 3]);
    const size = view.getUint32(offset + 4, true);
    if (id === "fmt ") {
      audioFormat = view.getUint16(offset + 8, true);
      numChannels = view.getUint16(offset + 10, true);
      rate = view.getUint32(offset + 12, true);
      bitsPerSample = view.getUint16(offset + 22, true);
    } else if (id === "data") {
      if (rate !== sampleRate || numChannels !== 1) {
        throw new Error(`Expected 16kHz mono WAV, got ${rate}Hz ${numChannels}ch`);
      }
      const dataStart = offset + 8;
      if (audioFormat === 3 && bitsPerSample === 32) {
        return new Float32Array(bytes.buffer, bytes.byteOffset + dataStart, size / 4).slice();
      }
      if (audioFormat === 1 && bitsPerSample === 16) {
        const count = size / 2;
        const out = new Float32Array(count);
        for (let i = 0; i < count; i++) out[i] = view.getInt16(dataStart + i * 2, true) / 32768;
        return out;
      }
      throw new Error(`Unsupported WAV format=${audioFormat} bits=${bitsPerSample}`);
    }
    offset += 8 + size + (size % 2);
  }
  throw new Error(`No data chunk found in WAV: ${filePath}`);
}

function queryGpuMemory() {
  return new Promise((resolve) => {
    const proc = spawn("nvidia-smi", [
      "--query-gpu=memory.used,memory.free,memory.total",
      "--format=csv,noheader,nounits",
    ]);
    let out = "";
    proc.stdout.on("data", (d) => (out += String(d)));
    proc.on("close", () => {
      const [used, free, total] = out.trim().split(",").map((s) => Number(s.trim()));
      resolve({
        usedMiB: Number.isFinite(used) ? used : 0,
        freeMiB: Number.isFinite(free) ? free : 0,
        totalMiB: Number.isFinite(total) ? total : 0,
      });
    });
    proc.on("error", () => resolve({ usedMiB: 0, freeMiB: 0, totalMiB: 0 }));
  });
}

function selectBackend(requestedBackend, _modelFile, _freeVramMiB) {
  if (requestedBackend === "cpu" || requestedBackend === "vulkan") {
    return requestedBackend;
  }
  // Measured on GTX 1070 with 1,225 MiB free VRAM: Vulkan still ran cleanly at 10.9 s/min
  // (vs 238.3 s/min on CPU), so auto always tries Vulkan first and falls back to CPU on error.
  return "vulkan";
}

function splitLongWindowBySilence(pcm, windowStartSec, maxPieceSec, vadProbArray, frameSamples = 512) {
  const maxSamples = Math.round(maxPieceSec * sampleRate);
  if (pcm.length <= maxSamples) {
    return [{ startSec: windowStartSec, pcm }];
  }
  const pieces = [];
  let cursor = 0;
  const minPieceSamples = Math.round(Math.min(2.0, maxPieceSec * 0.4) * sampleRate);
  while (cursor < pcm.length) {
    if (pcm.length - cursor <= maxSamples) {
      pieces.push({
        startSec: windowStartSec + cursor / sampleRate,
        pcm: pcm.subarray(cursor),
      });
      break;
    }
    const windowEnd = cursor + maxSamples;
    const searchStart = cursor + minPieceSamples;
    const startFrame = Math.floor(searchStart / frameSamples);
    const endFrame = Math.min(vadProbArray.length - 1, Math.floor(windowEnd / frameSamples));
    let bestFrame = -1;
    let bestProb = 1.01;
    // Prefer a low-VAD pause near the end of the allowed window (last 40% if quiet)
    const lateStartFrame = Math.floor((cursor + maxSamples * 0.55) / frameSamples);
    for (let f = Math.max(startFrame, lateStartFrame); f <= endFrame; f++) {
      const p = vadProbArray[f] ?? 1.0;
      if (p < bestProb) {
        bestProb = p;
        bestFrame = f;
      }
    }
    if (bestProb > 0.35) {
      for (let f = startFrame; f < Math.max(startFrame, lateStartFrame); f++) {
        const p = vadProbArray[f] ?? 1.0;
        if (p < bestProb) {
          bestProb = p;
          bestFrame = f;
        }
      }
    }
    const cutSample = bestFrame >= startFrame ? Math.min(windowEnd, bestFrame * frameSamples + frameSamples / 2) : windowEnd;
    const safeCut = Math.max(cursor + Math.round(0.25 * sampleRate), Math.round(cutSample));
    pieces.push({
      startSec: windowStartSec + cursor / sampleRate,
      pcm: pcm.subarray(cursor, safeCut),
    });
    cursor = safeCut;
  }
  return pieces;
}

const gpuBefore = await queryGpuMemory();
let gpuPeakUsedMiB = gpuBefore.usedMiB;
let rssPeakMiB = process.memoryUsage().rss / (1024 * 1024);

const gpuMonitor = spawn("nvidia-smi", ["--query-gpu=memory.used", "--format=csv,noheader,nounits", "-lms", "250"]);
gpuMonitor.stdout.on("data", (chunk) => {
  for (const line of String(chunk).split("\n")) {
    const value = Number(line.trim());
    if (Number.isFinite(value) && value > gpuPeakUsedMiB) gpuPeakUsedMiB = value;
  }
});
const rssTimer = setInterval(() => {
  const mb = process.memoryUsage().rss / (1024 * 1024);
  if (mb > rssPeakMiB) rssPeakMiB = mb;
}, 200);

const totalStart = performance.now();
const pcm = loadPcm16kFloat32(request.audioPath);
const audioSeconds = pcm.length / sampleRate;
const chosenBackend = selectBackend(request.backend ?? "auto", modelFileName, gpuBefore.freeMiB);

let model = null;
let vadModel = null;
let vad = null;
const output = {
  modelFile: modelFileName,
  requestedBackend: request.backend ?? "auto",
  chosenBackend,
  actualBackend: null,
  gpuBefore,
  gpuPeakUsedMiB: null,
  gpuDeltaMiB: null,
  rssPeakMiB: null,
  audioSeconds,
  loadSeconds: null,
  vadSeconds: null,
  transcribeSeconds: null,
  totalSeconds: null,
  errors: [],
  pieces: [],
  words: [],
};

try {
  const loadStart = performance.now();
  try {
    model = await speech.TranscribeModel.load(modelPath, { backend: chosenBackend });
  } catch (error) {
    if (request.backend === "auto" && chosenBackend === "vulkan") {
      output.errors.push({ stage: "load_vulkan_fallback", error: `${error?.constructor?.name}: ${error?.message}` });
      model = await speech.TranscribeModel.load(modelPath, { backend: "cpu" });
    } else {
      throw error;
    }
  }
  output.actualBackend = model.backend;
  output.loadSeconds = (performance.now() - loadStart) / 1000;

  const mode = request.mode ?? "pause_cuts";
  const maxPieceSec = Number(request.maxPieceSec ?? 8.0);
  const padSilenceSec = Number(request.padSilenceSec ?? 0.0);
  const wantTimes = request.wantTimes !== false;
  const options = {
    timestamps: wantTimes ? model.capabilities.maxTimestampKind : "none",
  };

  const piecesToRun = [];
  if (mode === "pause_cuts") {
    // Use T3's own Silero pause splitter (createSpeechAudio) with silence filter OFF so timestamps never drift.
    const vadStart = performance.now();
    vadModel = await speech.TranscribeModel.load(vadPath, { backend: "cpu" });
    vad = vadModel.createVadSession({ nThreads: 1 });
    const audio = createSpeechAudio({
      frameSamples: 512,
      filterSilence: false,
      nativeStreaming: false,
      longForm: false,
      maxAudioMs: maxPieceSec * 2000,
    });
    audio.append(pcm);
    await vad.streamReset();
    const fed = await vad.streamFeed(pcm);
    audio.score(fed.firstFrame, fed.probs);
    const flushed = await vad.streamFlush();
    audio.score(flushed.firstFrame, flushed.probs);
    let sampleOffset = 0;
    let pieceIndex = 0;
    for (const part of audio.take(true)) {
      if (!part.length) continue;
      piecesToRun.push({
        id: pieceIndex++,
        startSec: sampleOffset / sampleRate,
        endSec: (sampleOffset + part.length) / sampleRate,
        speaker: null,
        pcm: part,
      });
      sampleOffset += part.length;
    }
    output.vadSeconds = (performance.now() - vadStart) / 1000;
  } else if (mode === "explicit_chunks") {
    // Caller (Python) supplies speaker-change-bounded chunks; split any chunk > maxPieceSec at lowest-VAD pause.
    const needsVad = (request.chunks ?? []).some((c) => c.endSec - c.startSec > maxPieceSec);
    let vadProbs = [];
    if (needsVad) {
      const vadStart = performance.now();
      vadModel = await speech.TranscribeModel.load(vadPath, { backend: "cpu" });
      vad = vadModel.createVadSession({ nThreads: 1 });
      await vad.streamReset();
      const fed = await vad.streamFeed(pcm);
      const flushed = await vad.streamFlush();
      vadProbs = new Array(Math.ceil(pcm.length / 512)).fill(1.0);
      for (let i = 0; i < fed.probs.length; i++) vadProbs[fed.firstFrame + i] = fed.probs[i];
      for (let i = 0; i < flushed.probs.length; i++) vadProbs[flushed.firstFrame + i] = flushed.probs[i];
      output.vadSeconds = (performance.now() - vadStart) / 1000;
    } else {
      output.vadSeconds = 0;
    }
    let pieceIndex = 0;
    for (const chunk of request.chunks ?? []) {
      const s = Math.max(0, Math.round(chunk.startSec * sampleRate));
      const e = Math.min(pcm.length, Math.round(chunk.endSec * sampleRate));
      if (e <= s) continue;
      const slice = pcm.subarray(s, e);
      if (slice.length <= Math.round(maxPieceSec * sampleRate)) {
        piecesToRun.push({
          id: pieceIndex++,
          startSec: s / sampleRate,
          endSec: e / sampleRate,
          speaker: chunk.speaker ?? null,
          pcm: slice, language: chunk.language,
        });
      } else {
        const subFrames = vadProbs.slice(Math.floor(s / 512), Math.ceil(e / 512) + 1);
        const subPieces = splitLongWindowBySilence(slice, s / sampleRate, maxPieceSec, subFrames);
        for (const sp of subPieces) {
          piecesToRun.push({
            id: pieceIndex++,
            startSec: sp.startSec,
            endSec: sp.startSec + sp.pcm.length / sampleRate,
            speaker: chunk.speaker ?? null,
            pcm: sp.pcm,
          });
        }
      }
    }
  } else {
    throw new Error(`Unknown mode: ${mode}`);
  }

  const session = model.createSession({ nThreads: maxThreads });
  const transcribeStart = performance.now();
  const padSamples = Math.round(padSilenceSec * sampleRate);

  const runOnePiece = async (piece, slice, pieceStartSec) => {
    let input = slice;
    let padOffsetSec = 0;
    if (padSamples > 0) {
      input = new Float32Array(slice.length + padSamples * 2);
      input.set(slice, padSamples);
      padOffsetSec = padSamples / sampleRate;
    }
    const r = await session.run(input, piece.language ? {...options, language:piece.language} : options);
    const words = (r.words ?? []).map(({ t0Ms, t1Ms, text }) => ({
      t0Sec: Math.max(pieceStartSec, Math.round((pieceStartSec + t0Ms / 1000 - padOffsetSec) * 1000) / 1000),
      t1Sec: Math.max(pieceStartSec, Math.round((pieceStartSec + t1Ms / 1000 - padOffsetSec) * 1000) / 1000),
      text,
      pieceId: piece.id,
      pieceSpeaker: piece.speaker,
    }));
    output.pieces.push({
      id: piece.id,
      startSec: Math.round(pieceStartSec * 1000) / 1000,
      endSec: Math.round((pieceStartSec + slice.length / sampleRate) * 1000) / 1000,
      durationSec: Math.round((slice.length / sampleRate) * 1000) / 1000,
      speaker: piece.speaker,
      language: r.language ?? null,
      text: r.text,
      wordCount: words.length,
    });
    for (const w of words) output.words.push(w);
  };

  for (const piece of piecesToRun) {
    try {
      await runOnePiece(piece, piece.pcm, piece.startSec);
    } catch (error) {
      const errorName = error?.constructor?.name ?? "Error";
      if ((errorName === "OutputTruncated" || errorName === "InputTooLong") && piece.pcm.length > 4000) {
        const mid = Math.floor(piece.pcm.length / 2);
        await runOnePiece(piece, piece.pcm.subarray(0, mid), piece.startSec);
        await runOnePiece(piece, piece.pcm.subarray(mid), piece.startSec + mid / sampleRate);
      } else {
        output.errors.push({
          pieceId: piece.id,
          startSec: piece.startSec,
          endSec: piece.endSec,
          error: `${errorName}: ${error?.message ?? String(error)}`,
        });
      }
    }
  }

  output.transcribeSeconds = (performance.now() - transcribeStart) / 1000;
  session.dispose();
} catch (error) {
  output.errors.push({
    stage: "fatal",
    error: `${error?.constructor?.name ?? "Error"}: ${error?.message ?? String(error)}`,
  });
} finally {
  clearInterval(rssTimer);
  gpuMonitor.kill();
  try { vad?.dispose(); } catch {}
  try { vadModel?.dispose(); } catch {}
  try { model?.dispose(); } catch {}
  output.totalSeconds = (performance.now() - totalStart) / 1000;
  output.gpuPeakUsedMiB = gpuPeakUsedMiB;
  output.gpuDeltaMiB = gpuPeakUsedMiB - gpuBefore.usedMiB;
  output.rssPeakMiB = Math.round(rssPeakMiB * 10) / 10;
  mkdirSync(dirname(outputPath), { recursive: true });
  writeFileSync(outputPath, JSON.stringify(output, null, 2), "utf8");
  console.log(
    JSON.stringify({
      modelFile: output.modelFile,
      actualBackend: output.actualBackend,
      pieces: output.pieces.length,
      words: output.words.length,
      errors: output.errors.length,
      loadSeconds: output.loadSeconds != null ? Math.round(output.loadSeconds * 100) / 100 : null,
      vadSeconds: output.vadSeconds != null ? Math.round(output.vadSeconds * 100) / 100 : null,
      transcribeSeconds: output.transcribeSeconds != null ? Math.round(output.transcribeSeconds * 100) / 100 : null,
      gpuDeltaMiB: output.gpuDeltaMiB,
      rssPeakMiB: output.rssPeakMiB,
    }),
  );
}


