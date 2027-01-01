import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnxruntime as ort
import psutil
import sherpa_onnx
import soundfile as sf
from numpy.lib.stride_tricks import as_strided
from pyannote.core import Annotation, Segment
from pyannote.metrics.diarization import DiarizationErrorRate
from scipy.optimize import linear_sum_assignment
from scipy.ndimage import uniform_filter1d


os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["NUMEXPR_NUM_THREADS"] = "4"

SPEAKERS_2_DIR = Path(__file__).resolve().parent
MODELS_ROOT = Path(os.environ.get("T3_AUDIO_MODELS_DIR", str(SPEAKERS_2_DIR.parents[1] / "models")))
CACHE_DIR = Path(os.environ.get("T3_AUDIO_CACHE_DIR", str(SPEAKERS_2_DIR / ".cache")))
CACHE_DIR.mkdir(parents=True, exist_ok=True)

DATA_1 = Path(os.environ.get("T3_AUDIO_DATA_DIR", str(SPEAKERS_2_DIR / "data")))
DATA_2 = DATA_1
MODELS_1 = MODELS_ROOT
MODELS_2 = MODELS_ROOT

SEG_INT8 = MODELS_1 / "sherpa-onnx-pyannote-segmentation-3-0" / "model.int8.onnx"
SILERO_VAD = MODELS_2 / "silero_vad.onnx"
EMB_MODELS = {
    "campplus": MODELS_1 / "3dspeaker_campplus_zh_en.onnx",
    "titanet": MODELS_1 / "nemo_en_titanet_small.onnx",
}

SAMPLE_RATE = 16000
FRAME_STEP_SEC = 0.02  # 20ms grid for VAD & frame voting


def load_rttm_segments(rttm_path: Path, start_s: float = 0.0, end_s: float | None = None) -> list[tuple[float, float, str]]:
    segs: list[tuple[float, float, str]] = []
    for line in rttm_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 8 or parts[0] != "SPEAKER":
            continue
        s = float(parts[3])
        d = float(parts[4])
        e = s + d
        if end_s is not None:
            s_c = max(s, start_s) - start_s
            e_c = min(e, end_s) - start_s
        else:
            s_c = s - start_s
            e_c = e - start_s
        if e_c - s_c > 0.01:
            segs.append((s_c, e_c, parts[7]))
    return segs


def apply_smart_agc(audio: np.ndarray, sr: int = SAMPLE_RATE, target_rms: float = 0.08, max_gain: float = 12.0) -> np.ndarray:
    """Smooth noise-floor-aware AGC so quiet/far speakers reach target RMS without boosting silence."""
    if len(audio) == 0:
        return audio
    # 100ms frame RMS on 20ms hop
    win = int(0.1 * sr)
    hop = int(0.02 * sr)
    sq = audio.astype(np.float64) ** 2
    # Pad edges with reflect-like zero
    rms_fast = np.sqrt(np.maximum(uniform_filter1d(sq, size=win, mode="nearest"), 0.0))
    # Estimate noise floor from low percentile of non-zero frames (fallback 0.001)
    rms_sub = rms_fast[::hop]
    nonzero = rms_sub[rms_sub > 1e-6]
    if len(nonzero) == 0:
        return audio.copy()
    floor = max(float(np.percentile(rms_sub, 10)), 0.001)
    # Slow 0.4s RMS envelope for gain decision
    rms_slow = np.sqrt(np.maximum(uniform_filter1d(sq, size=int(0.4 * sr), mode="nearest"), 0.0))
    # Desired gain to bring rms_slow toward target_rms
    raw_gain = np.clip(target_rms / np.maximum(rms_slow, floor), 0.25, max_gain)
    # Soft noise-gate ramp: 0 weight at <=1.5*floor, full weight at >=3.5*floor
    snr_ratio = rms_slow / floor
    gate = np.clip((snr_ratio - 1.5) / 2.0, 0.0, 1.0)
    # Blend gain toward 1.0 in silence/noise
    gain = 1.0 + gate * (raw_gain - 1.0)
    # Smooth gain over 0.15s to prevent pumping clicks
    gain = uniform_filter1d(gain, size=int(0.15 * sr), mode="nearest")
    out = (audio * gain).astype(np.float32)
    # Soft limiter to prevent hard clipping on loud transients
    peak = float(np.max(np.abs(out)))
    if peak > 0.95:
        out = np.tanh(out / 0.95 * 1.2).astype(np.float32) * 0.95
    return out


def run_pyannote_vad_and_overlap(audio: np.ndarray, sr: int = SAMPLE_RATE) -> tuple[np.ndarray, np.ndarray]:
    """Run pyannote-segmentation-3-0 ONNX to get per-20ms speech_prob and overlap_prob."""
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(SEG_INT8), sess_options=so, providers=["CPUExecutionProvider"])
    meta = sess.get_modelmeta().custom_metadata_map
    window_size = int(meta["window_size"])
    window_shift = int(0.1 * window_size)  # 1s step on 10s window
    rf_shift = int(meta["receptive_field_shift"])
    rf_size = int(meta["receptive_field_size"])
    local_num_spk = int(meta["num_speakers"])
    powerset_max = int(meta["powerset_max_classes"])
    num_classes = int(meta["num_classes"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name

    num_full = max(0, (len(audio) - window_size) // window_shift + 1)
    outputs = []
    if num_full > 0:
        strided = as_strided(
            audio,
            shape=(num_full, window_size),
            strides=(window_shift * audio.strides[0], audio.strides[0]),
        )
        for b in range(0, num_full, 32):
            batch = np.expand_dims(strided[b : b + 32], axis=1)
            (bo,) = sess.run([out_name], {in_name: batch})
            outputs.append(bo)
    has_last = len(audio) < window_size or (len(audio) - window_size) % window_shift > 0
    if has_last:
        last = audio[num_full * window_shift :]
        last = np.pad(last, (0, window_size - len(last)))
        last = last[None, None, :]
        (lo,) = sess.run([out_name], {in_name: last})
        outputs.append(lo)

    logits = np.vstack(outputs)  # (C, T, K_powerset)
    # Softmax (or log-softmax exp)
    mx = logits.max(axis=-1, keepdims=True)
    probs = np.exp(logits - mx)
    probs /= probs.sum(axis=-1, keepdims=True)

    # Map powerset classes -> count of active speakers (0, 1, 2)
    cls_count = np.zeros(num_classes, dtype=np.int32)
    cur = 1
    for ac in range(1, powerset_max + 1):
        if ac == 1:
            n_c = local_num_spk
        elif ac == 2:
            n_c = local_num_spk * (local_num_spk - 1) // 2
        else:
            n_c = 0
        cls_count[cur : cur + n_c] = ac
        cur += n_c

    p_speech = 1.0 - probs[:, :, 0]  # (C, T)
    p_overlap = probs[:, :, cls_count >= 2].sum(axis=-1)  # (C, T)

    num_chunks, num_frames = p_speech.shape
    total_rf = int((window_size + (num_chunks - 1) * window_shift) / rf_shift) + 1
    sp_sum = np.zeros(total_rf, dtype=np.float32)
    ov_sum = np.zeros(total_rf, dtype=np.float32)
    cnt = np.zeros(total_rf, dtype=np.float32)
    for ci in range(num_chunks):
        sf_i = int(ci * window_shift / rf_shift + 0.5)
        ef_i = sf_i + num_frames
        sp_sum[sf_i:ef_i] += p_speech[ci]
        ov_sum[sf_i:ef_i] += p_overlap[ci]
        cnt[sf_i:ef_i] += 1.0
    sp_rf = sp_sum / np.maximum(cnt, 1e-12)
    ov_rf = ov_sum / np.maximum(cnt, 1e-12)

    # Resample onto 20ms grid aligned to audio duration
    dur = len(audio) / float(sr)
    n_grid = int(np.ceil(dur / FRAME_STEP_SEC))
    t_grid = (np.arange(n_grid) + 0.5) * FRAME_STEP_SEC
    t_rf = np.arange(total_rf) * (rf_shift / float(sr)) + 0.5 * (rf_size / float(sr))
    sp_grid = np.interp(t_grid, t_rf, sp_rf, left=0.0, right=0.0).astype(np.float32)
    ov_grid = np.interp(t_grid, t_rf, ov_rf, left=0.0, right=0.0).astype(np.float32)
    return sp_grid, ov_grid


def run_silero_vad_probs(audio: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Run silero_vad.onnx frame by frame (512 samples = 32ms at 16kHz), return 20ms grid probs."""
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(SILERO_VAD), sess_options=so, providers=["CPUExecutionProvider"])
    in_names = [i.name for i in sess.get_inputs()]
    win = 512
    # Detect silero v4 vs v5 interface
    if "state" in in_names:
        state = np.zeros((2, 1, 128), dtype=np.float32)
        sr_arr = np.array(sr, dtype=np.int64)
        n_frames = len(audio) // win
        probs = np.zeros(n_frames, dtype=np.float32)
        for i in range(n_frames):
            chunk = audio[i * win : (i + 1) * win][None, :]
            out, state = sess.run(None, {"input": chunk, "state": state, "sr": sr_arr})
            probs[i] = float(out[0, 0])
    else:
        h = np.zeros((2, 1, 64), dtype=np.float32)
        c = np.zeros((2, 1, 64), dtype=np.float32)
        n_frames = len(audio) // win
        probs = np.zeros(n_frames, dtype=np.float32)
        for i in range(n_frames):
            chunk = audio[i * win : (i + 1) * win][None, :]
            out, h, c = sess.run(None, {"x": chunk, "h": h, "c": c})
            probs[i] = float(out[0, 0])
    dur = len(audio) / float(sr)
    n_grid = int(np.ceil(dur / FRAME_STEP_SEC))
    t_grid = (np.arange(n_grid) + 0.5) * FRAME_STEP_SEC
    t_sil = (np.arange(n_frames) + 0.5) * (win / float(sr))
    return np.interp(t_grid, t_sil, probs, left=0.0, right=0.0).astype(np.float32)


def probs_to_speech_islands(
    probs: np.ndarray,
    thr: float,
    min_on_sec: float = 0.2,
    min_off_sec: float = 0.3,
    pad_sec: float = 0.06,
) -> list[tuple[float, float]]:
    active = probs >= thr
    dur = len(probs) * FRAME_STEP_SEC
    # Raw runs
    runs: list[list[float]] = []
    start = None
    for i, v in enumerate(active):
        if v and start is None:
            start = i
        elif not v and start is not None:
            runs.append([start * FRAME_STEP_SEC, i * FRAME_STEP_SEC])
            start = None
    if start is not None:
        runs.append([start * FRAME_STEP_SEC, len(active) * FRAME_STEP_SEC])
    # Merge short gaps
    merged: list[list[float]] = []
    for s, e in runs:
        if merged and s - merged[-1][1] <= min_off_sec:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    # Filter short & pad
    out: list[tuple[float, float]] = []
    for s, e in merged:
        if e - s >= min_on_sec:
            ps = max(0.0, s - pad_sec)
            pe = min(dur, e + pad_sec)
            if out and ps <= out[-1][1]:
                out[-1] = (out[-1][0], max(out[-1][1], pe))
            else:
                out.append((ps, pe))
    return out


def make_sliding_windows(
    islands: list[tuple[float, float]],
    win_sec: float = 1.5,
    step_sec: float = 0.75,
    min_win_sec: float = 0.3,
) -> list[tuple[float, float]]:
    """Cut speech islands into overlapping windows (keep short islands as a single window)."""
    windows: list[tuple[float, float]] = []
    for s, e in islands:
        d = e - s
        if d < min_win_sec:
            continue
        if d <= win_sec:
            windows.append((s, e))
            continue
        t = s
        while t + win_sec <= e:
            windows.append((t, t + win_sec))
            t += step_sec
        # Cover trailing tail if significant
        last_s, last_e = windows[-1]
        if e - last_e > 0.2:
            windows.append((max(s, e - win_sec), e))
    return windows


def extract_embeddings(
    audio: np.ndarray,
    windows: list[tuple[float, float]],
    emb_model_path: Path,
    sr: int = SAMPLE_RATE,
) -> np.ndarray:
    extractor = sherpa_onnx.SpeakerEmbeddingExtractor(
        sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(emb_model_path), num_threads=4)
    )
    vecs = []
    for s, e in windows:
        si = max(0, int(round(s * sr)))
        ei = min(len(audio), int(round(e * sr)))
        chunk = audio[si:ei]
        if len(chunk) < int(0.15 * sr):
            chunk = np.pad(chunk, (0, int(0.15 * sr) - len(chunk)))
        stream = extractor.create_stream()
        stream.accept_waveform(sample_rate=sr, waveform=chunk)
        stream.input_finished()
        if extractor.is_ready(stream):
            v = np.asarray(extractor.compute(stream), dtype=np.float32)
            n = float(np.linalg.norm(v))
            vecs.append(v / n if n > 1e-8 else np.zeros_like(v))
        else:
            vecs.append(np.zeros(extractor.dim, dtype=np.float32))
    return np.vstack(vecs) if vecs else np.zeros((0, extractor.dim), dtype=np.float32)


def extract_feature_cache(
    tag: str,
    wav_path: Path,
    rttm_path: Path,
    start_s: float = 0.0,
    end_s: float | None = None,
    win_sec: float = 1.5,
    step_sec: float = 0.75,
    emb_keys: list[str] | None = None,
    audio_mode: str = "raw",
    vad_source: str = "silero_agc",
    vad_thr: float = 0.4,
    transcript_path: Path | None = None,
    fast_vad: bool = False,
) -> Path:
    """Extract VAD curves, windows, and embeddings once and cache to disk."""
    if emb_keys is None:
        emb_keys = ["campplus"]
    proc = psutil.Process()
    peak_mb = proc.memory_info().rss / (1024.0 * 1024.0)
    t0 = time.perf_counter()

    audio, sr = sf.read(wav_path, dtype="float32")
    if audio.ndim > 1:
        audio = audio[:, 0]
    assert sr == SAMPLE_RATE, f"Expected 16kHz, got {sr}"
    if end_s is not None:
        audio = audio[int(start_s * sr) : int(end_s * sr)]
    elif start_s > 0:
        audio = audio[int(start_s * sr) :]
    dur = len(audio) / float(sr)

    t_vad0 = time.perf_counter()
    audio_agc = apply_smart_agc(audio, sr)
    peak_mb = max(peak_mb, proc.memory_info().rss / (1024.0 * 1024.0))

    # Compute VAD curves
    if fast_vad:
        py_sp_raw = np.zeros(0, dtype=np.float32)
        py_ov_raw = np.zeros(0, dtype=np.float32)
        sil_raw = np.zeros(0, dtype=np.float32)
        py_sp_agc, py_ov_agc = run_pyannote_vad_and_overlap(audio_agc, sr)
        sil_agc = run_silero_vad_probs(audio_agc, sr)
    else:
        py_sp_raw, py_ov_raw = run_pyannote_vad_and_overlap(audio, sr)
        py_sp_agc, py_ov_agc = run_pyannote_vad_and_overlap(audio_agc, sr)
        sil_raw = run_silero_vad_probs(audio, sr)
        sil_agc = run_silero_vad_probs(audio_agc, sr)
    t_vad = time.perf_counter() - t_vad0
    peak_mb = max(peak_mb, proc.memory_info().rss / (1024.0 * 1024.0))

    # Pick VAD curve for generating windows
    if vad_source == "silero_agc":
        probs_for_win = sil_agc
    elif vad_source == "silero_raw":
        probs_for_win = sil_raw
    elif vad_source == "py_agc":
        probs_for_win = py_sp_agc
    elif vad_source == "py_raw":
        probs_for_win = py_sp_raw
    elif vad_source == "union_agc":
        probs_for_win = np.maximum(sil_agc, py_sp_agc)
    elif vad_source == "avg_agc":
        probs_for_win = 0.5 * (sil_agc + py_sp_agc)
    else:
        raise ValueError(vad_source)

    islands = probs_to_speech_islands(probs_for_win, thr=vad_thr, min_on_sec=0.2, min_off_sec=0.3, pad_sec=0.06)
    windows = make_sliding_windows(islands, win_sec=win_sec, step_sec=step_sec, min_win_sec=0.25)

    # Window metadata: overlap fraction & speech fraction
    ov_fracs = []
    for s, e in windows:
        i0 = max(0, int(s / FRAME_STEP_SEC))
        i1 = min(len(py_ov_agc), max(i0 + 1, int(np.ceil(e / FRAME_STEP_SEC))))
        ov_fracs.append(float(np.mean(py_ov_agc[i0:i1])))
    ov_fracs_arr = np.array(ov_fracs, dtype=np.float32)

    emb_src_audio = audio_agc if audio_mode == "agc" else audio
    save_dict = {
        "duration_sec": np.array(dur, dtype=np.float64),
        "win_sec": np.array(win_sec, dtype=np.float32),
        "step_sec": np.array(step_sec, dtype=np.float32),
        "vad_source": np.array(vad_source),
        "vad_thr": np.array(vad_thr, dtype=np.float32),
        "audio_mode": np.array(audio_mode),
        "vad_elapsed_sec": np.array(t_vad, dtype=np.float64),
        "py_sp_raw": py_sp_raw,
        "py_ov_raw": py_ov_raw,
        "py_sp_agc": py_sp_agc,
        "py_ov_agc": py_ov_agc,
        "sil_raw": sil_raw,
        "sil_agc": sil_agc,
        "windows": np.array(windows, dtype=np.float32) if windows else np.zeros((0, 2), dtype=np.float32),
        "ov_fracs": ov_fracs_arr,
    }

    emb_times = {}
    for ek in emb_keys:
        te0 = time.perf_counter()
        embs = extract_embeddings(emb_src_audio, windows, EMB_MODELS[ek], sr)
        te = time.perf_counter() - te0
        save_dict[f"emb_{ek}"] = embs
        emb_times[ek] = round(te, 2)
        peak_mb = max(peak_mb, proc.memory_info().rss / (1024.0 * 1024.0))

    # Optional: segment-level embeddings for realistic transcriber join
    if transcript_path is not None and transcript_path.exists():
        t_segs = json.loads(transcript_path.read_text(encoding="utf-8"))
        if end_s is not None:
            t_segs = [
                {**x, "start": x["start"] - start_s, "end": x["end"] - start_s}
                for x in t_segs
                if x["end"] > start_s and x["start"] < end_s
            ]
        t_wins = [(max(0.0, float(x["start"])), min(dur, float(x["end"]))) for x in t_segs]
        for ek in emb_keys:
            # For long segments (>3s), split into 1.5s/0.75s sub-windows and average L2-normalized embs
            seg_embs = []
            extractor = sherpa_onnx.SpeakerEmbeddingExtractor(
                sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(EMB_MODELS[ek]), num_threads=4)
            )
            for s, e in t_wins:
                sub = make_sliding_windows([(s, e)], win_sec=1.5, step_sec=0.75, min_win_sec=0.1)
                if not sub:
                    sub = [(s, max(s + 0.2, e))]
                sub_vecs = []
                for ss, ee in sub:
                    chunk = emb_src_audio[max(0, int(ss * sr)) : min(len(emb_src_audio), int(ee * sr))]
                    if len(chunk) < int(0.15 * sr):
                        chunk = np.pad(chunk, (0, int(0.15 * sr) - len(chunk)))
                    st = extractor.create_stream()
                    st.accept_waveform(sample_rate=sr, waveform=chunk)
                    st.input_finished()
                    if extractor.is_ready(st):
                        v = np.asarray(extractor.compute(st), dtype=np.float32)
                        n = float(np.linalg.norm(v))
                        if n > 1e-8:
                            sub_vecs.append(v / n)
                if sub_vecs:
                    m = np.mean(sub_vecs, axis=0)
                    mn = float(np.linalg.norm(m))
                    seg_embs.append(m / mn if mn > 1e-8 else m)
                else:
                    seg_embs.append(np.zeros(extractor.dim, dtype=np.float32))
            save_dict[f"tseg_emb_{ek}"] = np.vstack(seg_embs) if seg_embs else np.zeros((0, 1), dtype=np.float32)

    total_elapsed = time.perf_counter() - t0
    save_dict["total_extract_sec"] = np.array(total_elapsed, dtype=np.float64)
    save_dict["peak_rss_mb"] = np.array(peak_mb, dtype=np.float64)

    out_path = CACHE_DIR / f"{tag}__{vad_source}_{vad_thr}__{audio_mode}__w{win_sec}_s{step_sec}.npz"
    np.savez_compressed(out_path, **save_dict)
    print(json.dumps({
        "cached": out_path.name,
        "dur_s": round(dur, 1),
        "n_win": len(windows),
        "vad_s": round(t_vad, 2),
        "emb_s": emb_times,
        "total_s": round(total_elapsed, 2),
        "peak_mb": round(peak_mb, 1),
    }), flush=True)
    return out_path


# ---------------- Evaluation (exact same metric as speakers/RESULT.md) ----------------
def segments_to_annotation(segments: list[tuple[float, float, str]]) -> Annotation:
    ann = Annotation()
    for s, e, spk in segments:
        if e > s:
            ann[Segment(float(s), float(e))] = str(spk)
    return ann


def interval_overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def optimal_mapping(ref_segs: list[tuple[float, float, str]], hyp_segs: list[tuple[float, float, str]]) -> dict[str, str]:
    ref_spks = sorted({x[2] for x in ref_segs})
    hyp_spks = sorted({x[2] for x in hyp_segs})
    if not ref_spks or not hyp_spks:
        return {}
    mat = np.zeros((len(hyp_spks), len(ref_spks)), dtype=np.float64)
    hi_map = {k: i for i, k in enumerate(hyp_spks)}
    ri_map = {k: i for i, k in enumerate(ref_spks)}
    for hs, he, hl in hyp_segs:
        hi = hi_map[hl]
        for rs, re_, rl in ref_segs:
            ov = interval_overlap(hs, he, rs, re_)
            if ov > 0:
                mat[hi, ri_map[rl]] += ov
    rows, cols = linear_sum_assignment(-mat)
    return {hyp_spks[r]: ref_spks[c] for r, c in zip(rows, cols) if mat[r, c] > 0}


def evaluate_segments(ref_segs: list[tuple[float, float, str]], hyp_segs: list[tuple[float, float, str]]) -> dict:
    ref_ann = segments_to_annotation(ref_segs)
    hyp_ann = segments_to_annotation(hyp_segs)
    der_all = DiarizationErrorRate(collar=0.25, skip_overlap=False)(ref_ann, hyp_ann, detailed=True)
    tot = max(der_all["total"], 1e-9)
    der_pct = 100.0 * (der_all["missed detection"] + der_all["false alarm"] + der_all["confusion"]) / tot
    miss_pct = 100.0 * der_all["missed detection"] / tot
    fa_pct = 100.0 * der_all["false alarm"] / tot
    conf_pct = 100.0 * der_all["confusion"] / tot
    right_spk_pct = 100.0 * der_all["correct"] / tot

    der_no_ov = DiarizationErrorRate(collar=0.25, skip_overlap=True)(ref_ann, hyp_ann, detailed=True)
    tot_no_ov = max(der_no_ov["total"], 1e-9)
    der_no_ov_pct = 100.0 * (der_no_ov["missed detection"] + der_no_ov["false alarm"] + der_no_ov["confusion"]) / tot_no_ov

    mapping = optimal_mapping(ref_segs, hyp_segs)
    short_turns = [x for x in ref_segs if (x[1] - x[0]) < 1.0]
    short_any = 0
    short_right = 0
    for rs, re_, rl in short_turns:
        rd = max(re_ - rs, 1e-9)
        best_a, best_r = 0.0, 0.0
        for hs, he, hl in hyp_segs:
            ov = interval_overlap(rs, re_, hs, he)
            if ov > best_a:
                best_a = ov
            if mapping.get(hl) == rl and ov > best_r:
                best_r = ov
        if best_a >= 0.3 * rd:
            short_any += 1
        if best_r >= 0.3 * rd:
            short_right += 1

    return {
        "ref_speakers": len(ref_ann.labels()),
        "hyp_speakers": len(hyp_ann.labels()),
        "der_pct": round(der_pct, 2),
        "der_no_overlap_pct": round(der_no_ov_pct, 2),
        "right_speech_pct": round(right_spk_pct, 2),
        "miss_pct": round(miss_pct, 2),
        "fa_pct": round(fa_pct, 2),
        "conf_pct": round(conf_pct, 2),
        "short_turn_count": len(short_turns),
        "short_turn_speech_recall_pct": round(100.0 * short_any / len(short_turns), 1) if short_turns else None,
        "short_turn_right_speaker_pct": round(100.0 * short_right / len(short_turns), 1) if short_turns else None,
        "speaker_mapping": mapping,
    }


def vad_speech_recall_and_fa(ref_segs: list[tuple[float, float, str]], probs: np.ndarray, thr: float) -> dict:
    n = len(probs)
    ref_m = np.zeros(n, dtype=bool)
    for s, e, _ in ref_segs:
        ref_m[max(0, int(s / FRAME_STEP_SEC)) : min(n, int(np.ceil(e / FRAME_STEP_SEC)))] = True
    hyp_m = probs >= thr
    tp = int((ref_m & hyp_m).sum())
    fn = int((ref_m & ~hyp_m).sum())
    fp = int((~ref_m & hyp_m).sum())
    rec = 100.0 * tp / max(tp + fn, 1)
    miss = 100.0 * fn / max(tp + fn, 1)
    fa = 100.0 * fp / max(tp + fn, 1)
    return {"recall_pct": round(rec, 1), "miss_pct": round(miss, 1), "fa_vs_speech_pct": round(fa, 1)}


def get_dataset_specs() -> dict[str, dict]:
    return {
        # Tune set
        "ko_conv": {"wav": DATA_1 / "ko_conv.wav", "rttm": DATA_1 / "ko_conv.rttm", "transcript": DATA_1 / "ko_conv_transcript.json", "split": "tune"},
        "far_voice_phone": {"wav": DATA_1 / "far_voice_phone.wav", "rttm": DATA_1 / "far_voice_phone.rttm", "split": "tune"},
        "aepyx": {"wav": DATA_1 / "aepyx.wav", "rttm": DATA_1 / "aepyx.rttm", "split": "tune"},
        "ES2004a_5m": {"wav": DATA_1 / "ES2004a.Mix-Headset.wav", "rttm": DATA_1 / "ES2004a.rttm", "start_s": 0.0, "end_s": 300.0, "split": "tune"},
        "ko_spont_m_5m": {"wav": DATA_2 / "ko_spont_m.wav", "rttm": DATA_2 / "ko_spont_m.rttm", "transcript": DATA_2 / "ko_spont_m_transcript.json", "start_s": 0.0, "end_s": 300.0, "split": "tune"},
        # Held-out judge set
        "bgvvt": {"wav": DATA_1 / "bgvvt.wav", "rttm": DATA_1 / "bgvvt.rttm", "split": "judge"},
        "ES2004a": {"wav": DATA_1 / "ES2004a.Mix-Headset.wav", "rttm": DATA_1 / "ES2004a.rttm", "split": "judge"},
        "ES2004b": {"wav": DATA_1 / "ES2004b.Mix-Headset.wav", "rttm": DATA_1 / "ES2004b.rttm", "split": "judge"},
        "auzru": {"wav": DATA_1 / "auzru.wav", "rttm": DATA_1 / "auzru.rttm", "split": "judge"},
        "ko_spont_m": {"wav": DATA_2 / "ko_spont_m.wav", "rttm": DATA_2 / "ko_spont_m.rttm", "transcript": DATA_2 / "ko_spont_m_transcript.json", "split": "judge"},
        "ko_spont_f": {"wav": DATA_2 / "ko_spont_f.wav", "rttm": DATA_2 / "ko_spont_f.rttm", "transcript": DATA_2 / "ko_spont_f_transcript.json", "split": "judge"},
        "mlov_de_00_3": {"wav": DATA_2 / "mlov_de_00_3.flac", "rttm": DATA_2 / "mlov_de_00_3.rttm", "split": "judge"},
        "mlov_de_01_4": {"wav": DATA_2 / "mlov_de_01_4.flac", "rttm": DATA_2 / "mlov_de_01_4.rttm", "split": "judge"},
        "mlov_de_02_3": {"wav": DATA_2 / "mlov_de_02_3.flac", "rttm": DATA_2 / "mlov_de_02_3.rttm", "split": "judge"},
        "mlov_de_03_4": {"wav": DATA_2 / "mlov_de_03_4.flac", "rttm": DATA_2 / "mlov_de_03_4.rttm", "split": "judge"},
    }


def main() -> None:
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--embs", nargs="+", default=["campplus", "titanet"])
    ap.add_argument("--vad-source", default="silero_agc")
    ap.add_argument("--vad-thr", type=float, default=0.4)
    ap.add_argument("--audio-mode", default="raw")
    ap.add_argument("--win-sec", type=float, default=1.5)
    ap.add_argument("--step-sec", type=float, default=0.75)
    ap.add_argument("--fast-vad", action="store_true")
    args = ap.parse_args()

    specs = get_dataset_specs()
    for tag in args.tags:
        sp = specs[tag]
        extract_feature_cache(
            tag=tag,
            wav_path=sp["wav"],
            rttm_path=sp["rttm"],
            start_s=sp.get("start_s", 0.0),
            end_s=sp.get("end_s"),
            win_sec=args.win_sec,
            step_sec=args.step_sec,
            emb_keys=args.embs,
            audio_mode=args.audio_mode,
            vad_source=args.vad_source,
            vad_thr=args.vad_thr,
            transcript_path=sp.get("transcript"),
            fast_vad=args.fast_vad,
        )


if __name__ == "__main__":
    main()
