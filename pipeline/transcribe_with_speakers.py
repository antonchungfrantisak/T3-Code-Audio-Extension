"""Prototype pipeline: turn one public audio file into a transcript with speakers and timestamps.

Runs fully locally at below-normal priority with at most 4 threads.
Supports three speaker methods (sortformer, campp, hybrid) and two joining modes
(speaker_and_pause, pause_word_times), plus an optional short-answer uncertainty mark.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import warnings
from collections import defaultdict
from pathlib import Path

warnings.filterwarnings("ignore", category=UserWarning)

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["NUMEXPR_NUM_THREADS"] = "4"

import numpy as np
import psutil
import sherpa_onnx
import soundfile as sf

# Import diarization modules bundled alongside this script.
SPEAKERS_2_DIR = Path(__file__).resolve().parent / "diarization"
sys.path.insert(0, str(SPEAKERS_2_DIR))
from extract_and_bench import (  # noqa: E402
    EMB_MODELS,
    FRAME_STEP_SEC,
    SAMPLE_RATE,
    apply_smart_agc,
    extract_embeddings,
    interval_overlap,
    make_sliding_windows,
    probs_to_speech_islands,
    run_pyannote_vad_and_overlap,
    run_silero_vad_probs,
)
from run_sortformer_onnx import FRAME_SEC as SORTFORMER_FRAME_SEC  # noqa: E402
from run_sortformer_onnx import SortformerONNX, probs_to_segments  # noqa: E402
from sweep_methods import (  # noqa: E402
    ahc_cluster,
    compute_centroids,
    fold_small_clusters,
    merge_close_centroids,
    normalize_rows,
    viterbi_smooth_windows,
    windows_to_segments,
)
from diarize_pipeline import refine_boundaries_fine  # noqa: E402

SCRIPT_DIR = Path(__file__).resolve().parent
NODE_TRANSCRIBER = SCRIPT_DIR / "transcribe_chunks.mjs"
CAMPP_MODEL_PATH = EMB_MODELS["campplus"]
CAMPP_CONFIG_PATH = SPEAKERS_2_DIR / "config_v2.json"


def load_audio_mono_16k(audio_path: Path) -> np.ndarray:
    """Load WAV, FLAC, or raw 16 kHz float32 (.f32) audio as a mono float32 array."""
    suffix = audio_path.suffix.lower()
    if suffix == ".f32":
        return np.fromfile(audio_path, dtype=np.float32)
    audio, sample_rate = sf.read(str(audio_path), dtype="float32")
    if audio.ndim > 1:
        audio = audio[:, 0]
    if sample_rate != SAMPLE_RATE:
        raise ValueError(f"Expected 16 kHz audio, got {sample_rate} Hz: {audio_path}")
    return audio.astype(np.float32)


class PeakMemoryTracker:
    """Poll current process (and optional child) RSS in a lightweight background thread."""

    def __init__(self, interval_sec: float = 0.25) -> None:
        self.interval_sec = interval_sec
        self.process = psutil.Process()
        self.peak_rss_mb = self.process.memory_info().rss / (1024 * 1024)
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop_event.wait(self.interval_sec):
            try:
                total_bytes = self.process.memory_info().rss
                for child in self.process.children(recursive=True):
                    try:
                        total_bytes += child.memory_info().rss
                    except psutil.Error:
                        pass
                rss_mb = total_bytes / (1024 * 1024)
                if rss_mb > self.peak_rss_mb:
                    self.peak_rss_mb = rss_mb
            except psutil.Error:
                pass

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> float:
        self._stop_event.set()
        self._thread.join(timeout=1.0)
        return round(self.peak_rss_mb, 1)


def run_sortformer_diarization(
    audio: np.ndarray,
    use_agc: bool = False,
    threshold: float = 0.50,
    median_kernel: int = 5,
    min_on_sec: float = 0.15,
    min_off_sec: float = 0.15,
) -> tuple[list[tuple[float, float, str]], np.ndarray, float]:
    """Run Method S (Sortformer v2 ONNX, high preset, normalize=NA)."""
    started = time.perf_counter()
    input_audio = apply_smart_agc(audio, SAMPLE_RATE) if use_agc else audio
    model = SortformerONNX(
        chunk_len=124,
        chunk_left_context=1,
        chunk_right_context=1,
        fifo_len=124,
        spkcache_len=188,
        spkcache_update_period=124,
    )
    frame_probabilities = model.infer_probs(input_audio, normalize="NA")
    segments = probs_to_segments(
        frame_probabilities,
        thr=threshold,
        median_k=median_kernel,
        min_on_sec=min_on_sec,
        min_off_sec=min_off_sec,
    )
    elapsed_sec = time.perf_counter() - started
    return segments, frame_probabilities, elapsed_sec


def run_campp_diarization(
    audio: np.ndarray,
    config: dict | None = None,
) -> tuple[list[tuple[float, float, str]], dict[int, np.ndarray], float]:
    """Run Method W (sliding-window Cam++ using speakers-2/config_v2.json)."""
    started = time.perf_counter()
    if config is None:
        config = json.loads(CAMPP_CONFIG_PATH.read_text(encoding="utf-8"))

    audio_agc = apply_smart_agc(audio, SAMPLE_RATE)
    pyannote_speech, pyannote_overlap = run_pyannote_vad_and_overlap(audio_agc, SAMPLE_RATE)
    silero_speech = run_silero_vad_probs(audio_agc, SAMPLE_RATE)
    vad_probabilities = 0.5 * (pyannote_speech + silero_speech)
    vad_threshold = float(config["vad_thr"])

    islands = probs_to_speech_islands(
        vad_probabilities,
        thr=vad_threshold,
        min_on_sec=config.get("min_on", 0.2),
        min_off_sec=config.get("min_off", 0.3),
        pad_sec=config.get("pad_sec", 0.06),
    )
    windows = make_sliding_windows(
        islands,
        win_sec=config["win_sec"],
        step_sec=config["step_sec"],
        min_win_sec=0.25,
    )
    windows_array = np.array(windows, dtype=np.float32) if windows else np.zeros((0, 2), dtype=np.float32)
    if len(windows_array) == 0:
        return [], {}, time.perf_counter() - started

    overlap_fractions = np.array(
        [
            float(
                np.mean(
                    pyannote_overlap[
                        max(0, int(start_s / FRAME_STEP_SEC)) : min(
                            len(pyannote_overlap),
                            max(int(start_s / FRAME_STEP_SEC) + 1, int(np.ceil(end_s / FRAME_STEP_SEC))),
                        )
                    ]
                )
            )
            for start_s, end_s in windows
        ],
        dtype=np.float32,
    )
    embeddings = normalize_rows(extract_embeddings(audio, windows, CAMPP_MODEL_PATH, SAMPLE_RATE).astype(np.float32))
    durations = windows_array[:, 1] - windows_array[:, 0]
    clean_mask = (durations >= 0.9) & (overlap_fractions <= 0.15)
    if clean_mask.sum() < 6:
        clean_mask = durations >= 0.5
    if clean_mask.sum() < 2:
        clean_mask = np.ones(len(windows_array), dtype=bool)

    train_embeddings = embeddings[clean_mask]
    train_durations = durations[clean_mask]
    train_labels = ahc_cluster(train_embeddings, distance_threshold=config["thr"], linkage="average")
    train_labels = fold_small_clusters(
        train_embeddings,
        train_labels,
        train_durations,
        min_sec=config.get("fold_min_sec", 3.0),
        min_share=config.get("fold_min_share", 0.04),
    )
    if config.get("merge_cos", 0.0) > 0:
        train_labels = merge_close_centroids(
            train_embeddings,
            train_labels,
            train_durations,
            merge_cos=config["merge_cos"],
        )
    centroids = compute_centroids(train_embeddings, train_labels, train_durations)
    window_labels = viterbi_smooth_windows(
        embeddings,
        windows_array,
        centroids,
        switch_penalty=config.get("switch_pen", 0.06),
    )
    segments = windows_to_segments(
        windows_array,
        window_labels,
        vad_probabilities,
        vad_threshold,
        use_weighted_vote=config.get("weighted_vote", True),
        min_on_sec=config.get("min_on", 0.2),
        min_off_sec=config.get("min_off", 0.3),
    )
    if config.get("refine_boundaries", False):
        segments, _ = refine_boundaries_fine(audio, segments, centroids, CAMPP_MODEL_PATH, SAMPLE_RATE)

    elapsed_sec = time.perf_counter() - started
    return segments, centroids, elapsed_sec


def compute_speaker_centroids_from_segments(
    audio: np.ndarray,
    segments: list[tuple[float, float, str]],
    min_pure_sec: float = 0.8,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Compute Cam++ voice prints for each speaker using pure (non-overlapping) intervals."""
    speaker_durations: dict[str, float] = defaultdict(float)
    pure_windows: list[tuple[float, float]] = []
    pure_speakers: list[str] = []

    for index, (start_s, end_s, speaker) in enumerate(segments):
        speaker_durations[speaker] += end_s - start_s
        if end_s - start_s < min_pure_sec:
            continue
        overlaps_other = any(
            other_spk != speaker and interval_overlap(start_s, end_s, os_s, oe_s) > 0.05
            for other_index, (os_s, oe_s, other_spk) in enumerate(segments)
            if other_index != index
        )
        if overlaps_other:
            continue
        sub_windows = make_sliding_windows([(start_s, end_s)], win_sec=2.0, step_sec=1.0, min_win_sec=min_pure_sec)
        for sw_s, sw_e in sub_windows:
            pure_windows.append((sw_s, sw_e))
            pure_speakers.append(speaker)

    # Fallback: if a speaker had no pure >=0.8s window, use their longest raw segments.
    present_speakers = set(pure_speakers)
    for speaker in sorted(speaker_durations):
        if speaker in present_speakers:
            continue
        longest = sorted(
            [(s, e) for s, e, spk in segments if spk == speaker and e - s >= 0.25],
            key=lambda pair: pair[1] - pair[0],
            reverse=True,
        )[:4]
        for sw_s, sw_e in longest:
            pure_windows.append((sw_s, sw_e))
            pure_speakers.append(speaker)

    if not pure_windows:
        return {}, dict(speaker_durations)

    embeddings = normalize_rows(extract_embeddings(audio, pure_windows, CAMPP_MODEL_PATH, SAMPLE_RATE).astype(np.float32))
    centroids: dict[str, np.ndarray] = {}
    for speaker in sorted(set(pure_speakers)):
        weighted_sum = np.zeros(embeddings.shape[1], dtype=np.float32)
        for (sw_s, sw_e), spk, emb in zip(pure_windows, pure_speakers, embeddings):
            if spk == speaker:
                weighted_sum += emb * float(sw_e - sw_s)
        norm = float(np.linalg.norm(weighted_sum))
        if norm > 1e-8:
            centroids[speaker] = weighted_sum / norm
    return centroids, dict(speaker_durations)


def merge_similar_sortformer_speakers(
    audio: np.ndarray,
    segments: list[tuple[float, float, str]],
    frame_probabilities: np.ndarray,
    merge_cosine_threshold: float,
    fold_tiny_sec: float = 1.5,
    fold_tiny_share: float = 0.015,
) -> tuple[list[tuple[float, float, str]], np.ndarray, dict]:
    """Merge Sortformer speakers whose Cam++ voice prints match above merge_cosine_threshold."""
    centroids, durations = compute_speaker_centroids_from_segments(audio, segments)
    speakers_before = sorted(durations.keys())
    total_dur = sum(durations.values())
    remap: dict[str, str] = {spk: spk for spk in speakers_before}
    merges: list[dict] = []
    pairwise_cosines: dict[str, float] = {}

    for i, spk_a in enumerate(speakers_before):
        for spk_b in speakers_before[i + 1 :]:
            if spk_a in centroids and spk_b in centroids:
                sim = float(np.dot(centroids[spk_a], centroids[spk_b]))
                pairwise_cosines[f"{spk_a}__{spk_b}"] = round(sim, 3)

    # First merge pairs whose Cam++ centroids exceed merge_cosine_threshold (greedily, highest cosine first).
    active_centroids = dict(centroids)
    active_durations = dict(durations)
    while len(active_centroids) > 1:
        active_spks = sorted(active_centroids.keys())
        best_pair = None
        best_sim = -1.0
        for i, spk_a in enumerate(active_spks):
            for spk_b in active_spks[i + 1 :]:
                sim = float(np.dot(active_centroids[spk_a], active_centroids[spk_b]))
                if sim > best_sim:
                    best_sim = sim
                    best_pair = (spk_a, spk_b)
        if best_pair is None or best_sim < merge_cosine_threshold:
            break
        spk_a, spk_b = best_pair
        keep, drop = (spk_a, spk_b) if active_durations[spk_a] >= active_durations[spk_b] else (spk_b, spk_a)
        for orig, mapped in list(remap.items()):
            if mapped == drop:
                remap[orig] = keep
        w_keep = active_durations[keep]
        w_drop = active_durations[drop]
        combined = active_centroids[keep] * w_keep + active_centroids[drop] * w_drop
        norm = float(np.linalg.norm(combined))
        if norm > 1e-8:
            active_centroids[keep] = combined / norm
        active_durations[keep] = w_keep + w_drop
        del active_centroids[drop]
        del active_durations[drop]
        merges.append({"dropped": drop, "kept": keep, "reason": "campp_cosine", "cosine": round(best_sim, 3)})

    # Optional fold of truly tiny stray clusters (e.g., <1.5 s AND <1.5% of total speech).
    if fold_tiny_sec > 0 and total_dur > 0:
        while len(active_durations) > 1:
            tiny = [
                spk for spk, dur in active_durations.items()
                if dur < fold_tiny_sec and dur / total_dur < fold_tiny_share
            ]
            if not tiny:
                break
            drop = min(tiny, key=lambda s: active_durations[s])
            others = [s for s in active_durations if s != drop]
            if drop in active_centroids:
                keep = max(
                    others,
                    key=lambda s: float(np.dot(active_centroids[drop], active_centroids[s])) if s in active_centroids else -1.0,
                )
                sim = float(np.dot(active_centroids[drop], active_centroids[keep])) if keep in active_centroids else None
            else:
                keep = max(others, key=lambda s: active_durations[s])
                sim = None
            for orig, mapped in list(remap.items()):
                if mapped == drop:
                    remap[orig] = keep
            active_durations[keep] += active_durations[drop]
            del active_durations[drop]
            active_centroids.pop(drop, None)
            merges.append({
                "dropped": drop,
                "kept": keep,
                "reason": "tiny_cluster",
                "duration_sec": round(durations[drop], 2),
                "cosine": round(sim, 3) if sim is not None else None,
            })

    merged_segments = sorted(
        [(start_s, end_s, remap[speaker]) for start_s, end_s, speaker in segments],
        key=lambda item: (item[0], item[1]),
    )
    # Build merged probability matrix aligned to remaining speaker IDs.
    kept_speakers = sorted(set(remap.values()))
    if len(frame_probabilities):
        merged_probs = np.zeros((frame_probabilities.shape[0], 4), dtype=np.float32)
        for orig_spk, target_spk in remap.items():
            orig_idx = int(orig_spk.split("_")[1])
            target_idx = int(target_spk.split("_")[1])
            merged_probs[:, target_idx] = np.maximum(merged_probs[:, target_idx], frame_probabilities[:, orig_idx])
    else:
        merged_probs = frame_probabilities

    diagnostics = {
        "speakers_before_merge": speakers_before,
        "speakers_after_merge": kept_speakers,
        "pairwise_campp_cosines": pairwise_cosines,
        "merges": merges,
        "remap": remap,
    }
    return merged_segments, merged_probs, diagnostics


def run_speaker_diarization(
    audio: np.ndarray,
    speaker_method: str,
    hybrid_merge_cos: float = 0.68,
    use_sortformer_agc: bool = False,
) -> tuple[list[tuple[float, float, str]], np.ndarray | None, dict]:
    """Run the selected speaker method: sortformer (S), campp (W), or hybrid (H)."""
    if speaker_method == "sortformer":
        segments, frame_probs, elapsed = run_sortformer_diarization(audio, use_agc=use_sortformer_agc)
        return segments, frame_probs, {
            "chosen_method": "sortformer",
            "diarize_seconds": round(elapsed, 2),
        }

    if speaker_method == "campp":
        segments, _, elapsed = run_campp_diarization(audio)
        return segments, None, {
            "chosen_method": "campp",
            "diarize_seconds": round(elapsed, 2),
        }

    if speaker_method == "hybrid":
        s_segments, s_probs, s_elapsed = run_sortformer_diarization(audio, use_agc=use_sortformer_agc)
        raw_s_speakers = sorted({spk for _, _, spk in s_segments})
        total_elapsed = s_elapsed
        diagnostics: dict = {
            "sortformer_seconds": round(s_elapsed, 2),
            "sortformer_raw_speakers": len(raw_s_speakers),
            "hybrid_merge_cos": hybrid_merge_cos,
        }

        # If Sortformer hits its hard 4-speaker ceiling, check Method W to catch 5+ speakers.
        if len(raw_s_speakers) >= 4:
            w_segments, _, w_elapsed = run_campp_diarization(audio)
            total_elapsed += w_elapsed
            w_speakers = sorted({spk for _, _, spk in w_segments})
            diagnostics["campp_check_seconds"] = round(w_elapsed, 2)
            diagnostics["campp_check_speakers"] = len(w_speakers)
            if len(w_speakers) >= 5:
                diagnostics["chosen_method"] = "hybrid->campp(5+)"
                diagnostics["diarize_seconds"] = round(total_elapsed, 2)
                return w_segments, None, diagnostics

        # Otherwise keep Sortformer, merging duplicate speakers whose Cam++ voice prints match.
        merge_started = time.perf_counter()
        merged_segments, merged_probs, merge_diag = merge_similar_sortformer_speakers(
            audio,
            s_segments,
            s_probs,
            merge_cosine_threshold=hybrid_merge_cos,
        )
        total_elapsed += time.perf_counter() - merge_started
        diagnostics.update(merge_diag)
        diagnostics["chosen_method"] = "hybrid->sortformer_merged" if merge_diag["merges"] else "hybrid->sortformer"
        diagnostics["diarize_seconds"] = round(total_elapsed, 2)
        return merged_segments, merged_probs, diagnostics

    raise ValueError(f"Unknown speaker method: {speaker_method}")


def build_non_overlapping_speaker_chunks(
    segments: list[tuple[float, float, str]],
    frame_probabilities: np.ndarray | None,
    audio_duration_sec: float,
    min_gap_merge_sec: float = 0.25,
    min_piece_sec: float = 0.25,
) -> list[dict]:
    """Partition the diarized timeline into non-overlapping speaker-bounded intervals for Method A.

    Merges adjacent same-speaker chunks separated by short pauses, resolves overlaps by higher
    Sortformer probability (when available) or midpoint split, and absorbs tiny slivers.
    """
    if not segments:
        return [{"startSec": 0.0, "endSec": audio_duration_sec, "speaker": "SPK_0"}]

    # Build a 20 ms winner-take-all timeline so no audio moment is transcribed twice.
    grid_step = 0.02
    n_frames = int(np.ceil(audio_duration_sec / grid_step))
    speakers = sorted({spk for _, _, spk in segments})
    spk_to_idx = {spk: idx for idx, spk in enumerate(speakers)}
    active_matrix = np.zeros((n_frames, len(speakers)), dtype=np.float32)

    for start_s, end_s, speaker in segments:
        i0 = max(0, int(start_s / grid_step))
        i1 = min(n_frames, max(i0 + 1, int(np.ceil(end_s / grid_step))))
        idx = spk_to_idx[speaker]
        if frame_probabilities is not None and speaker.startswith("SPK_"):
            sf_idx = int(speaker.split("_")[1])
            for fi in range(i0, i1):
                sf_frame = min(len(frame_probabilities) - 1, int((fi + 0.5) * grid_step / SORTFORMER_FRAME_SEC))
                active_matrix[fi, idx] = max(active_matrix[fi, idx], float(frame_probabilities[sf_frame, sf_idx]))
        else:
            active_matrix[i0:i1, idx] = 1.0

    assigned = np.full(n_frames, -1, dtype=np.int32)
    has_speaker = active_matrix.max(axis=1) > 0
    assigned[has_speaker] = np.argmax(active_matrix[has_speaker], axis=1)

    runs: list[list] = []
    cur_spk = -1
    cur_start = 0
    for fi in range(n_frames):
        label = int(assigned[fi])
        if label != cur_spk:
            if cur_spk >= 0:
                runs.append([cur_start * grid_step, fi * grid_step, speakers[cur_spk]])
            cur_spk = label
            cur_start = fi
    if cur_spk >= 0:
        runs.append([cur_start * grid_step, n_frames * grid_step, speakers[cur_spk]])

    # Merge short same-speaker gaps so natural breathing pauses stay in one piece (max 8s split later).
    merged: list[list] = []
    for start_s, end_s, speaker in runs:
        if merged and merged[-1][2] == speaker and start_s - merged[-1][1] <= min_gap_merge_sec:
            merged[-1][1] = end_s
        else:
            merged.append([start_s, end_s, speaker])

    # Keep small speech snippets (>= min_piece_sec); absorb ultra-tiny slivers into neighbor if abutting.
    cleaned: list[list] = []
    for start_s, end_s, speaker in merged:
        if end_s - start_s < min_piece_sec and cleaned and start_s - cleaned[-1][1] <= 0.10:
            cleaned[-1][1] = end_s
        else:
            cleaned.append([start_s, end_s, speaker])

    return [
        {"startSec": round(s, 3), "endSec": round(e, 3), "speaker": spk}
        for s, e, spk in cleaned
        if e - s >= 0.08
    ]


def assign_speaker_to_word(
    t0_sec: float,
    t1_sec: float,
    segments: list[tuple[float, float, str]],
    frame_probabilities: np.ndarray | None,
) -> dict:
    """Assign a single word [t0_sec, t1_sec] to a speaker, with overlap and confidence info."""
    if not segments:
        return {"speaker": "SPK_0", "overlap": False, "margin": None, "nearest_switch_sec": None}

    if t1_sec <= t0_sec:
        t1_sec = t0_sec + 0.08
    midpoint = 0.5 * (t0_sec + t1_sec)

    overlap_by_speaker: dict[str, float] = defaultdict(float)
    for seg_start, seg_end, speaker in segments:
        ov = interval_overlap(t0_sec, t1_sec, seg_start, seg_end)
        if ov > 0:
            overlap_by_speaker[speaker] += ov

    active_speakers = len([s for s, d in overlap_by_speaker.items() if d >= 0.03])
    is_overlap = active_speakers >= 2
    margin = None

    if frame_probabilities is not None and len(frame_probabilities):
        f0 = max(0, int(t0_sec / SORTFORMER_FRAME_SEC))
        f1 = min(len(frame_probabilities), max(f0 + 1, int(np.ceil(t1_sec / SORTFORMER_FRAME_SEC))))
        mean_probs = frame_probabilities[f0:f1].mean(axis=0)
        sorted_probs = np.sort(mean_probs)[::-1]
        margin = round(float(sorted_probs[0] - sorted_probs[1]), 3) if len(sorted_probs) >= 2 else 1.0

    if overlap_by_speaker:
        if is_overlap and frame_probabilities is not None and len(frame_probabilities):
            # Tie-break overlapping words using mean Sortformer probability on the active speakers.
            f0 = max(0, int(t0_sec / SORTFORMER_FRAME_SEC))
            f1 = min(len(frame_probabilities), max(f0 + 1, int(np.ceil(t1_sec / SORTFORMER_FRAME_SEC))))
            mean_probs = frame_probabilities[f0:f1].mean(axis=0)
            chosen = max(
                overlap_by_speaker.keys(),
                key=lambda spk: float(mean_probs[int(spk.split("_")[1])]) if spk.startswith("SPK_") else overlap_by_speaker[spk],
            )
        else:
            chosen = max(overlap_by_speaker.items(), key=lambda pair: pair[1])[0]
    else:
        # Word fell in a diarization silence gap: pick the nearest segment boundary.
        chosen = min(segments, key=lambda seg: min(abs(midpoint - seg[0]), abs(midpoint - seg[1])))[2]

    # Distance in seconds to the nearest boundary of a DIFFERENT speaker.
    nearest_switch = None
    for seg_start, seg_end, speaker in segments:
        if speaker == chosen:
            continue
        dist = 0.0 if interval_overlap(t0_sec, t1_sec, seg_start, seg_end) > 0 else min(
            abs(t0_sec - seg_end), abs(seg_start - t1_sec)
        )
        if nearest_switch is None or dist < nearest_switch:
            nearest_switch = dist

    return {
        "speaker": chosen,
        "overlap": is_overlap,
        "margin": margin,
        "nearest_switch_sec": round(nearest_switch, 3) if nearest_switch is not None else None,
    }


def join_words_into_turns(
    words: list[dict],
    segments: list[tuple[float, float, str]],
    frame_probabilities: np.ndarray | None,
    join_mode: str,
    short_answer_mode: str = "none",
    short_duration_sec: float = 1.0,
    short_switch_distance_sec: float = 0.35,
    short_margin_threshold: float = 0.25,
) -> list[dict]:
    """Attach a speaker to every word and group consecutive same-speaker words into turns."""
    labeled_words: list[dict] = []
    for word in words:
        text = str(word.get("text", "")).strip()
        if not text:
            continue
        t0_sec = float(word["t0Sec"])
        t1_sec = float(word["t1Sec"])
        if join_mode == "speaker_and_pause" and word.get("pieceSpeaker"):
            info = assign_speaker_to_word(t0_sec, t1_sec, segments, frame_probabilities)
            assigned_speaker = word["pieceSpeaker"]
        else:
            info = assign_speaker_to_word(t0_sec, t1_sec, segments, frame_probabilities)
            assigned_speaker = info["speaker"]
        labeled_words.append({
            "t0Sec": t0_sec,
            "t1Sec": t1_sec,
            "text": text,
            "speaker": assigned_speaker,
            "overlap": info["overlap"],
            "margin": info["margin"],
            "nearest_switch_sec": info["nearest_switch_sec"],
            "pieceId": word.get("pieceId"),
        })

    # Re-number speakers cleanly in order of first appearance: Speaker 1, Speaker 2, ...
    speaker_order: dict[str, int] = {}
    turns: list[dict] = []
    for item in labeled_words:
        raw_spk = item["speaker"]
        if raw_spk not in speaker_order:
            speaker_order[raw_spk] = len(speaker_order) + 1
        if not turns or turns[-1]["rawSpeaker"] != raw_spk:
            turns.append({
                "rawSpeaker": raw_spk,
                "speakerNumber": speaker_order[raw_spk],
                "startSec": item["t0Sec"],
                "endSec": item["t1Sec"],
                "words": [item],
            })
        else:
            turns[-1]["endSec"] = max(turns[-1]["endSec"], item["t1Sec"])
            turns[-1]["words"].append(item)

    formatted_turns: list[dict] = []
    for turn in turns:
        raw_tokens = [w["text"] for w in turn["words"]]
        text = "".join(raw_tokens) if all(len(t) == 1 for t in raw_tokens) else " ".join(raw_tokens)
        # Clean common spacing around punctuation emitted by word-token models
        for punct in (".", ",", "?", "!", ":", ";"):
            text = text.replace(f" {punct}", punct)
        text = text.strip()
        duration_sec = max(0.0, turn["endSec"] - turn["startSec"])
        non_space_chars = len(text.replace(" ", ""))
        has_overlap = any(w["overlap"] for w in turn["words"])
        margins = [w["margin"] for w in turn["words"] if w["margin"] is not None]
        min_margin = min(margins) if margins else None
        switch_dists = [w["nearest_switch_sec"] for w in turn["words"] if w["nearest_switch_sec"] is not None]
        min_switch_dist = min(switch_dists) if switch_dists else None

        is_short = duration_sec < short_duration_sec or non_space_chars <= 4 or len(text.split()) <= 1
        reasons: list[str] = []
        if is_short:
            if short_answer_mode == "mark_all_short":
                reasons.append("short")
            elif short_answer_mode == "mark_risky_short":
                if has_overlap:
                    reasons.append("overlap")
                if min_switch_dist is not None and min_switch_dist <= short_switch_distance_sec:
                    reasons.append("near_switch")
                if min_margin is not None and min_margin < short_margin_threshold:
                    reasons.append("low_margin")
        formatted_turns.append({
            "speaker": f"Speaker {turn['speakerNumber']}",
            "rawSpeaker": turn["rawSpeaker"],
            "startSec": round(turn["startSec"], 3),
            "endSec": round(turn["endSec"], 3),
            "durationSec": round(duration_sec, 3),
            "text": text,
            "wordCount": len(turn["words"]),
            "uncertain": len(reasons) > 0,
            "uncertainReasons": reasons,
            "overlap": has_overlap,
            "minMargin": round(min_margin, 3) if min_margin is not None else None,
            "nearestSwitchSec": round(min_switch_dist, 3) if min_switch_dist is not None else None,
        })
    return formatted_turns


def format_timestamp_mmss(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def format_transcript_text(audio_duration_sec: float, turns: list[dict]) -> str:
    """Format exact output: header then Speaker N, MM:SS: text lines."""
    minutes_text = f"{round(audio_duration_sec / 60)}"
    unique_speakers = {t["speaker"] for t in turns}
    lines = [f"Recording, {minutes_text} min, {len(unique_speakers)} speakers"]
    for turn in turns:
        label = f"{turn['speaker']} (uncertain)" if turn.get("uncertain") else turn["speaker"]
        lines.append(f"{label}, {format_timestamp_mmss(turn['startSec'])}: {turn['text']}")
    return "\n".join(lines) + "\n"


def run_transcription_subprocess(
    audio_path: Path,
    model_name: str,
    backend: str,
    join_mode: str,
    max_piece_sec: float,
    pad_silence_sec: float,
    chunks: list[dict] | None,
    audio_array: np.ndarray | None = None,
) -> dict:
    """Call transcribe_chunks.mjs once to load Cohere Transcribe 2 (or Nano) and transcribe all pieces."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        transcribe_audio_path = audio_path
        if audio_path.suffix.lower() not in (".wav", ".f32"):
            temp_f32 = tmp_path / "audio_16k.f32"
            pcm = audio_array if audio_array is not None else load_audio_mono_16k(audio_path)
            pcm.astype(np.float32).tofile(temp_f32)
            transcribe_audio_path = temp_f32
        req_path = tmp_path / "request.json"
        out_path = tmp_path / "response.json"
        payload = {
            "audioPath": str(transcribe_audio_path),
            "model": model_name,
            "backend": backend,
            "threads": 4,
            "mode": "explicit_chunks" if join_mode == "speaker_and_pause" else "pause_cuts",
            "maxPieceSec": max_piece_sec,
            "padSilenceSec": pad_silence_sec,
            "wantTimes": True,
            "chunks": chunks if join_mode == "speaker_and_pause" else None,
        }
        req_path.write_text(json.dumps(payload), encoding="utf-8")
        proc = subprocess.run(
            ["node", str(NODE_TRANSCRIBER), str(req_path), str(out_path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        if not out_path.exists():
            raise RuntimeError(f"transcribe_chunks.mjs failed (rc={proc.returncode}): {proc.stderr or proc.stdout}")
        return json.loads(out_path.read_text(encoding="utf-8"))


def run_pipeline(
    audio_path: Path,
    speaker_method: str = "hybrid",
    join_mode: str = "pause_word_times",
    model_name: str = "cohere2",
    backend: str = "auto",
    max_piece_sec: float = 8.0,
    pad_silence_sec: float = 0.0,
    hybrid_merge_cos: float = 0.68,
    short_answer_mode: str = "none",
    use_sortformer_agc: bool = False,
) -> dict:
    """Execute the full local diarization + transcription pipeline and return structured output."""
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    mem_tracker = PeakMemoryTracker()
    mem_tracker.start()
    total_started = time.perf_counter()

    audio = load_audio_mono_16k(audio_path)
    audio_duration_sec = len(audio) / float(SAMPLE_RATE)

    segments, frame_probs, diarize_diag = run_speaker_diarization(
        audio,
        speaker_method=speaker_method,
        hybrid_merge_cos=hybrid_merge_cos,
        use_sortformer_agc=use_sortformer_agc,
    )

    chunks = None
    if join_mode == "speaker_and_pause":
        chunks = build_non_overlapping_speaker_chunks(
            segments,
            frame_probs,
            audio_duration_sec,
            min_gap_merge_sec=0.25,
            min_piece_sec=0.25,
        )

    transcribe_result = run_transcription_subprocess(
        audio_path=audio_path,
        model_name=model_name,
        backend=backend,
        join_mode=join_mode,
        max_piece_sec=max_piece_sec,
        pad_silence_sec=pad_silence_sec,
        chunks=chunks,
    )

    # Preserve exact piece text when a piece returns no word timestamps (fallback guard).
    words = transcribe_result.get("words", [])
    if not words and transcribe_result.get("pieces"):
        for piece in transcribe_result["pieces"]:
            if piece.get("text", "").strip():
                words.append({
                    "t0Sec": piece["startSec"],
                    "t1Sec": piece["endSec"],
                    "text": piece["text"].strip(),
                    "pieceId": piece["id"],
                    "pieceSpeaker": piece.get("speaker"),
                })

    turns = join_words_into_turns(
        words=words,
        segments=segments,
        frame_probabilities=frame_probs,
        join_mode=join_mode,
        short_answer_mode=short_answer_mode,
    )
    context_seconds = 0.0
    if join_mode == "speaker_and_pause" and model_name == "cohere2" and backend == "auto" and not transcribe_result.get("errors"):
        from repair import decode, windows
        from restore import restore
        recording = dict(audioPath=str(audio_path), pieces=transcribe_result["pieces"], turns=turns)
        if any(windows(recording)):
            with tempfile.TemporaryDirectory() as directory:
                context_path = Path(directory) / "context.json"
                decode(recording, context_path)
                restore(recording, context_path)
                context_seconds = recording["contextSeconds"]
    transcript_text = format_transcript_text(audio_duration_sec, turns)
    total_elapsed_sec = time.perf_counter() - total_started
    peak_rss_mb = mem_tracker.stop()

    return {
        "audioPath": str(audio_path),
        "audioDurationSec": round(audio_duration_sec, 2),
        "settings": {
            "speakerMethod": speaker_method,
            "joinMode": join_mode,
            "model": model_name,
            "requestedBackend": backend,
            "maxPieceSec": max_piece_sec,
            "padSilenceSec": pad_silence_sec,
            "hybridMergeCos": hybrid_merge_cos,
            "shortAnswerMode": short_answer_mode,
            "sortformerAgc": use_sortformer_agc,
        },
        "timings": {
            "diarizeSeconds": diarize_diag.get("diarize_seconds"),
            "transcribeLoadSeconds": transcribe_result.get("loadSeconds"),
            "transcribeVadSeconds": transcribe_result.get("vadSeconds"),
            "transcribeRunSeconds": transcribe_result.get("transcribeSeconds"),
            "contextSeconds": context_seconds,
            "transcribeTotalSeconds": transcribe_result.get("totalSeconds"),
            "totalSeconds": round(total_elapsed_sec, 2),
            "secondsPerAudioMinute": round(total_elapsed_sec / max(audio_duration_sec / 60.0, 1e-6), 2),
        },
        "memory": {
            "peakCombinedRssMiB": peak_rss_mb,
            "nodePeakRssMiB": transcribe_result.get("rssPeakMiB"),
            "gpuBefore": transcribe_result.get("gpuBefore"),
            "gpuPeakUsedMiB": transcribe_result.get("gpuPeakUsedMiB"),
            "gpuDeltaMiB": transcribe_result.get("gpuDeltaMiB"),
        },
        "backend": {
            "chosenBackend": transcribe_result.get("chosenBackend"),
            "actualBackend": transcribe_result.get("actualBackend"),
            "modelFile": transcribe_result.get("modelFile"),
        },
        "diarizationDiagnostics": diarize_diag,
        "speakerCount": len({t["speaker"] for t in turns}),
        "diarizationSpeakerCount": len({spk for _, _, spk in segments}),
        "transcriptionErrors": transcribe_result.get("errors", []),
        "diarizationSegments": [[round(s, 3), round(e, 3), spk] for s, e, spk in segments],
        "pieces": transcribe_result.get("pieces", []),
        "turns": turns,
        "transcriptText": transcript_text,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Transcribe an audio file locally with speaker labels and times.")
    parser.add_argument("audio", type=Path, help="Path to 16 kHz mono WAV, FLAC, or raw float32 (.f32) audio file.")
    parser.add_argument("--out-txt", type=Path, default=None, help="Output transcript text path.")
    parser.add_argument("--out-json", type=Path, default=None, help="Output raw run JSON path.")
    parser.add_argument("--speaker-method", choices=["sortformer", "campp", "hybrid"], default="hybrid")
    parser.add_argument("--join-mode", choices=["speaker_and_pause", "pause_word_times"], default="speaker_and_pause")
    parser.add_argument("--model", choices=["cohere2", "nano"], default="cohere2")
    parser.add_argument("--backend", choices=["auto", "vulkan", "cpu"], default="auto")
    parser.add_argument("--max-piece-sec", type=float, default=8.0)
    parser.add_argument("--pad-silence-sec", type=float, default=0.0)
    parser.add_argument("--hybrid-merge-cos", type=float, default=0.65)
    parser.add_argument("--short-answer-mode", choices=["none", "mark_all_short", "mark_risky_short"], default="mark_risky_short")
    parser.add_argument("--sortformer-agc", action="store_true")
    args = parser.parse_args()

    result = run_pipeline(
        audio_path=args.audio,
        speaker_method=args.speaker_method,
        join_mode=args.join_mode,
        model_name=args.model,
        backend=args.backend,
        max_piece_sec=args.max_piece_sec,
        pad_silence_sec=args.pad_silence_sec,
        hybrid_merge_cos=args.hybrid_merge_cos,
        short_answer_mode=args.short_answer_mode,
        use_sortformer_agc=args.sortformer_agc,
    )
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.out_txt is not None:
        args.out_txt.parent.mkdir(parents=True, exist_ok=True)
        args.out_txt.write_text(result["transcriptText"], encoding="utf-8")
    else:
        print(result["transcriptText"], end="")

    summary = {
        "audio": Path(result["audioPath"]).name,
        "durationSec": result["audioDurationSec"],
        "speakerMethod": result["settings"]["speakerMethod"],
        "chosenMethod": result["diarizationDiagnostics"].get("chosen_method"),
        "joinMode": result["settings"]["joinMode"],
        "backend": result["backend"]["actualBackend"],
        "speakers": result["speakerCount"],
        "turns": len(result["turns"]),
        "totalSec": result["timings"]["totalSeconds"],
        "secPerMin": result["timings"]["secondsPerAudioMinute"],
        "peakRssMiB": result["memory"]["peakCombinedRssMiB"],
        "gpuDeltaMiB": result["memory"]["gpuDeltaMiB"],
        "errors": len(result["transcriptionErrors"]),
    }
    print(json.dumps(summary, ensure_ascii=False), file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
