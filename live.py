"""Process consecutive uploads locally. Only the sealed WAV authorizes a final result."""
from pathlib import Path
import base64
import json
import subprocess
import sys
import time
from threading import Timer
import wave
import tempfile
from worker import save

PIPELINE_DIR = Path(__file__).resolve().parent / "pipeline"
sys.path.insert(0, str(PIPELINE_DIR))
import transcribe_with_speakers as pipeline
from run_sortformer_onnx import SortformerONNX, SortformerStreamingState, compute_log_mel_nemo
from repair import windows
from restore import restore
import numpy as np
from voice_cache import VoiceCache
from audio_conversion import convert_float32_bytes_to_pcm16_bytes


class SpeakerStream(SortformerONNX):
    def __init__(self):
        super().__init__()
        self.frames = 0
        self.history = SortformerStreamingState(self.emb_dim, self.n_spk)
        self.probabilities = []

    def advance(self, audio, final):
        # Include pre-emphasis and Fourier window context at the left edge.
        first = max(0, self.frames - self.lc*self.sub - 3)
        features = compute_log_mel_nemo(audio[first*160:], self.mel_fb, self.mel_win)
        length = first + features.shape[1]
        while self.frames < length:
            start = self.frames
            end = min(start + self.chunk_len*self.sub, length)
            if not final and end + self.rc*self.sub + 2 > length:
                break
            left = min(self.lc*self.sub, start)
            right = min(self.rc*self.sub, length-end)
            chunk = features[:, start-left-first:end+right-first].T[None].astype(np.float32)
            inputs = {"chunk":chunk,"spkcache":self.history.spkcache,"fifo":self.history.fifo}
            for name, array in list(inputs.items()):
                inputs[name+"_lengths"] = np.array([array.shape[1]],dtype=np.int64)
            scores, embeddings, _ = self.sess.run(None,inputs)
            predicted = self._streaming_update(self.history, embeddings, scores,
                                               round(left/self.sub), round(right/self.sub))
            self.probabilities.append(predicted[0].copy())
            self.frames = end
        if not self.probabilities:
            return [], None
        probabilities = np.vstack(self.probabilities)
        segments = pipeline.probs_to_segments(probabilities,thr=.50,median_k=5,min_on_sec=.15,min_off_sec=.15)
        return segments, probabilities


def read_completed(directory, prefix):
    with wave.open(str(directory/"audio.wav"),"rb") as recording:
        if (recording.getnchannels(),recording.getsampwidth(),recording.getframerate()) != (1,2,16000):
            raise ValueError("Unexpected audio format")
        complete = recording.readframes(recording.getnframes())
    if not complete.startswith(prefix):
        raise ValueError("Earlier audio changed")
    return complete


def request(process, **payload):
    process.stdin.write(json.dumps(payload)+"\n")
    process.stdin.flush()
    response = json.loads(process.stdout.readline())
    if response["errors"]:
        raise RuntimeError("Incomplete speech decoding")
    return response


def run(directory):
    process = subprocess.Popen(["node","live_decode.mjs"],cwd=Path(__file__).parent,
        stdin=subprocess.PIPE,stdout=subprocess.PIPE,encoding="utf8")
    def expire():
        process.kill()
        import os
        os._exit(2)
    watchdog = Timer(900, expire)
    watchdog.daemon = True
    watchdog.start()
    def made_progress():
        nonlocal watchdog
        watchdog.cancel()
        watchdog = Timer(900, expire)
        watchdog.daemon = True
        watchdog.start()
    try:
        follow(directory,process,made_progress)
    finally:
        watchdog.cancel()
        process.stdin.close()
        try:
            process.wait(timeout=8)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def follow(directory,process,made_progress):
    speakers = SpeakerStream()
    # This process handles one recording only. Both hybrid passes use the same extractor.
    pipeline.extract_embeddings = VoiceCache(pipeline.extract_embeddings)
    prefix = b""
    index = 0
    last_update = time.monotonic()
    while True:
        if (directory / "removal").exists():
            return
        final = (directory/"ready.json").exists()
        if final:
            complete = read_completed(directory,prefix)
        else:
            pending = []
            while True:
                try:
                    block = (directory/"chunks"/f"{index}.f32").read_bytes()
                except FileNotFoundError:
                    break
                pending.append(convert_float32_bytes_to_pcm16_bytes(block))
                index += 1
            if not pending:
                if time.monotonic()-last_update > 100:
                    return
                time.sleep(.5)
                continue
            complete = prefix + b"".join(pending)
        audio = np.frombuffer(complete,dtype="<i2").astype(np.float32)/32768
        segments, probabilities = speakers.advance(audio,final)
        if not final and not segments:
            # Keep alignment even during initial silence.
            request(process,audio=base64.b64encode(complete[len(prefix):]).decode(),chunks=[])
            prefix = complete
            last_update = time.monotonic()
            continue
        if final:
            if len({person for _,_,person in segments}) >= 4:
                alternate,_,_ = pipeline.run_campp_diarization(audio)
                if len({person for _,_,person in alternate}) >= 5:
                    segments, probabilities = alternate,None
        if probabilities is not None:
            segments, probabilities, _ = pipeline.merge_similar_sortformer_speakers(
                audio,segments,probabilities,merge_cosine_threshold=.65)
        seconds = len(audio)/16000
        chunks = pipeline.build_non_overlapping_speaker_chunks(segments,probabilities,seconds,
            min_gap_merge_sec=.25,min_piece_sec=.25)
        decoded = request(process, audio=base64.b64encode(complete[len(prefix):]).decode(),
                          chunks=chunks,final=final)
        prefix = complete
        turns = pipeline.join_words_into_turns(words=decoded["words"],segments=segments,
            frame_probabilities=probabilities,join_mode="speaker_and_pause",short_answer_mode="mark_risky_short")
        recording = dict(pieces=decoded["pieces"],turns=turns)
        corrections = [dict(startSec=group[0]["startSec"],endSec=group[-1]["endSec"],language=language)
                       for language,group in windows(recording)]
        context = request(process,chunks=corrections,context=True)
        if corrections:
            with tempfile.TemporaryDirectory(dir=directory) as temporary:
                path = Path(temporary)/"context.json"
                path.write_text(json.dumps(dict(context,totalSeconds=0)),encoding="utf8")
                restore(recording,path)
        text = pipeline.format_transcript_text(seconds,turns)
        stats = dict(seconds=seconds,pieces=len(decoded["pieces"]),reused=decoded["reused"],
                     corrections=len(corrections),reusedCorrections=context["reused"],final=final)
        if final:
            if not turns:
                raise ValueError("Empty transcript")
            save(directory/"live.json",json.dumps(dict(transcriptionErrors=[],turns=turns,
                audioDurationSec=seconds,speakerCount=len({turn["speaker"] for turn in turns}),
                transcriptText=text)))
        else:
            save(directory/"partial.txt",text)
        save(directory/"progress.json",json.dumps(stats))
        last_update = time.monotonic()
        made_progress()
        if final:
            return


if __name__ == "__main__":
    run(Path(sys.argv[1]))
