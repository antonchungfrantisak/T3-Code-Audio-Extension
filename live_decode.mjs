// One process per recording. Never reuse speech or model output across recordings.
import { createInterface } from "node:readline";
import { dirname, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const sampleRate = 16000;
const scriptDir = dirname(fileURLToPath(import.meta.url));
const modelsDir = resolve(process.env.T3_AUDIO_MODELS_DIR || resolve(scriptDir, "models"));
const transcribeCppSpecifier = process.env.T3_AUDIO_TRANSCRIBE_CPP
  ? pathToFileURL(resolve(process.env.T3_AUDIO_TRANSCRIBE_CPP)).href
  : "transcribe-cpp";
const modelPath = resolve(
  process.env.T3_AUDIO_COHERE_MODEL || resolve(modelsDir, "cohere-transcribe-2.0-Q8_0.gguf")
);
const vadPath = resolve(
  process.env.T3_AUDIO_SILERO_VAD_GGUF || resolve(homedir(), ".t3/userdata/speech/models/silero-vad-v6.2-F32.gguf")
);
const backend = process.env.T3_AUDIO_BACKEND || "vulkan";
const threadCount = Math.min(Number(process.env.T3_AUDIO_THREADS || 4), 4);
const speech = await import(transcribeCppSpecifier);
const model = await speech.TranscribeModel.load(modelPath, {backend});
const session = model.createSession({nThreads:threadCount});
const detector = await speech.TranscribeModel.load(vadPath, {backend:"cpu"});
const vad = detector.createVadSession({nThreads:1});
await vad.streamReset();
const vadProbs = [];
let pcm = new Float32Array();
let cache = new Map();
function scores(batch) {
  for(let index=0;index<batch.probs.length;index++) vadProbs[batch.firstFrame+index]=batch.probs[index];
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

async function decode(request) {
  if(request.audio) {
    const bytes = Buffer.from(request.audio,"base64");
    const samples = new Int16Array(bytes.buffer, bytes.byteOffset, bytes.length/2);
    const previous = pcm.length;
    const combined = new Float32Array(previous + samples.length);
    combined.set(pcm);
    for(let index=0;index<samples.length;index++) combined[previous+index]=samples[index]/32768;
    pcm = combined;
    scores(await vad.streamFeed(pcm.subarray(previous)));
  }
  if(request.final) scores(await vad.streamFlush());
  const piecesToRun = [];
  const maxPieceSec = request.context ? 25 : 8;
  const output = {pieces:[],words:[],errors:[],reused:0};
  const options = {timestamps:model.capabilities.maxTimestampKind};
  const keep = new Map();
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
  const runOnePiece = async (piece, slice, pieceStartSec) => {
    const key = [request.context ? "context" : "main", Math.round(pieceStartSec*sampleRate), slice.length, piece.language || ""].join(":");
    let r = cache.get(key);
    if (r) output.reused++;
    else r = await session.run(slice, piece.language ? {...options, language:piece.language} : options);
    keep.set(key,r);
    const words = (r.words ?? []).map(({ t0Ms, t1Ms, text }) => ({
      t0Sec: Math.max(pieceStartSec, Math.round((pieceStartSec + t0Ms / 1000) * 1000) / 1000),
      t1Sec: Math.max(pieceStartSec, Math.round((pieceStartSec + t1Ms / 1000) * 1000) / 1000),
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


  for (const [key,value] of cache) if (key.startsWith(request.context ? "main:" : "context:")) keep.set(key,value);
  cache = keep;
  return output;
}

for await (const line of createInterface({input:process.stdin})) {
  const result = await decode(JSON.parse(line));
  process.stdout.write(JSON.stringify(result)+"\n");
}
session.dispose();
vad.dispose();
detector.dispose();
model.dispose();
