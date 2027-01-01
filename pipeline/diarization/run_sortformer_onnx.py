import argparse
import json
import math
import os
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np
import onnxruntime as ort
import psutil
import soundfile as sf
from scipy.ndimage import median_filter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_and_bench import (
    SPEAKERS_2_DIR,
    apply_smart_agc,
    evaluate_segments,
    get_dataset_specs,
    interval_overlap,
    load_rttm_segments,
)

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

MODEL_DIR = Path(os.environ.get("T3_AUDIO_SORTFORMER_MODEL_DIR", str(Path(os.environ.get("T3_AUDIO_MODELS_DIR", str(SPEAKERS_2_DIR.parents[1] / "models"))) / "sortformer-v2")))
ONNX_PATH = MODEL_DIR / "sortformer-v2.onnx"
MEL_FB_PATH = MODEL_DIR / "mel_fb.npy"
MEL_WIN_PATH = MODEL_DIR / "mel_window.npy"
SAMPLE_RATE = 16000
FRAME_SEC = 0.08  # 80ms after 8x subsampling of 10ms mel frames


def compute_log_mel_nemo(
    audio: np.ndarray,
    mel_fb: np.ndarray,
    mel_window: np.ndarray,
    preemph: float = 0.97,
    hop_length: int = 160,
    n_fft: int = 512,
    log_zero_guard: float = 2.0 ** -24,
    normalize: str = "NA",
) -> np.ndarray:
    """Exact NumPy port of NeMo AudioToMelSpectrogramPreprocessor (center=True, constant pad)."""
    x = audio.astype(np.float32)
    if preemph > 0.0 and len(x) > 1:
        x = np.concatenate([x[:1], x[1:] - preemph * x[:-1]])
    pad_len = n_fft // 2
    x_pad = np.pad(x, (pad_len, pad_len), mode="constant")
    # Match torch.stft(center=True, n_fft=512, hop_length=160, win_length=400)
    win_len = len(mel_window)
    pad_w_left = (n_fft - win_len) // 2
    pad_w_right = n_fft - win_len - pad_w_left
    win_padded = np.pad(mel_window.astype(np.float32), (pad_w_left, pad_w_right), mode="constant")

    n_frames = 1 + (len(x_pad) - n_fft) // hop_length
    # Frame indices
    strides = (x_pad.strides[0] * hop_length, x_pad.strides[0])
    frames = np.lib.stride_tricks.as_strided(x_pad, shape=(n_frames, n_fft), strides=strides)
    windowed = frames * win_padded[None, :]
    spec = np.fft.rfft(windowed, n=n_fft, axis=1)
    power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)  # (T, 257)
    # Apply mel filterbank (128, 257) -> (128, T)
    mel = mel_fb.astype(np.float32) @ power.T
    log_mel = np.log(mel + log_zero_guard).astype(np.float32)
    if normalize == "per_feature":
        mu = log_mel.mean(axis=1, keepdims=True)
        sd = log_mel.std(axis=1, keepdims=True) + 1e-5
        log_mel = (log_mel - mu) / sd
    # NeMo drops last frame to match length = floor(len(audio)/hop_length)? Keep exact n_frames - 1
    valid_len = len(audio) // hop_length
    return log_mel[:, :valid_len]  # (128, T)


class SortformerStreamingState:
    def __init__(self, emb_dim: int = 512, num_spks: int = 4):
        self.spkcache = np.zeros((1, 0, emb_dim), dtype=np.float32)
        self.spkcache_preds = np.zeros((1, 0, num_spks), dtype=np.float32)
        self.spkcache_compressed = False
        self.fifo = np.zeros((1, 0, emb_dim), dtype=np.float32)
        self.fifo_preds = np.zeros((1, 0, num_spks), dtype=np.float32)
        self.mean_sil_emb = np.zeros((1, emb_dim), dtype=np.float32)
        self.n_sil_frames = np.zeros((1,), dtype=np.float32)


class SortformerONNX:
    def __init__(
        self,
        chunk_len: int = 124,
        chunk_left_context: int = 1,
        chunk_right_context: int = 1,
        fifo_len: int = 124,
        spkcache_len: int = 188,
        spkcache_update_period: int = 124,
        spkcache_sil_frames_per_spk: int = 3,
        pred_score_threshold: float = 0.25,
        scores_boost_latest: float = 0.05,
        sil_threshold: float = 0.2,
        strong_boost_rate: float = 0.75,
        weak_boost_rate: float = 1.5,
        min_pos_scores_rate: float = 0.5,
        max_index: int = 99999,
        subsampling_factor: int = 8,
        num_spks: int = 4,
        emb_dim: int = 512,
    ):
        self.chunk_len = chunk_len
        self.lc = chunk_left_context
        self.rc = chunk_right_context
        self.fifo_len = fifo_len
        self.spkcache_len = spkcache_len
        self.spkcache_update_period = spkcache_update_period
        self.spkcache_sil_frames_per_spk = spkcache_sil_frames_per_spk
        self.pred_score_threshold = pred_score_threshold
        self.scores_boost_latest = scores_boost_latest
        self.sil_threshold = sil_threshold
        self.strong_boost_rate = strong_boost_rate
        self.weak_boost_rate = weak_boost_rate
        self.min_pos_scores_rate = min_pos_scores_rate
        self.max_index = max_index
        self.sub = subsampling_factor
        self.n_spk = num_spks
        self.emb_dim = emb_dim

        so = ort.SessionOptions()
        so.intra_op_num_threads = 4
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(ONNX_PATH), sess_options=so, providers=["CPUExecutionProvider"])
        self.mel_fb = np.load(MEL_FB_PATH)
        self.mel_win = np.load(MEL_WIN_PATH)

    def _get_silence_profile(self, mean_sil_emb, n_sil_frames, emb_seq, preds):
        is_sil = preds.sum(axis=2) < self.sil_threshold  # (1, T)
        sil_count = is_sil.sum(axis=1)  # (1,)
        if int(sil_count.max()) == 0:
            return mean_sil_emb, n_sil_frames
        sil_emb_sum = np.sum(emb_seq * is_sil[:, :, None], axis=1)
        upd_n = n_sil_frames + sil_count.astype(np.float32)
        total_sum = mean_sil_emb * n_sil_frames[:, None] + sil_emb_sum
        upd_mean = total_sum / np.maximum(upd_n[:, None], 1.0)
        return upd_mean.astype(np.float32), upd_n.astype(np.float32)

    def _get_log_pred_scores(self, preds: np.ndarray) -> np.ndarray:
        log_p = np.log(np.clip(preds, self.pred_score_threshold, None))
        log_1p = np.log(np.clip(1.0 - preds, self.pred_score_threshold, None))
        log_1p_sum = log_1p.sum(axis=2, keepdims=True)
        return log_p - log_1p + log_1p_sum - math.log(0.5)

    def _disable_low_scores(self, preds: np.ndarray, scores: np.ndarray, min_pos: int) -> np.ndarray:
        is_speech = preds > 0.5
        scores = np.where(is_speech, scores, -np.inf)
        is_pos = scores > 0.0
        pos_cnt = is_pos.sum(axis=1, keepdims=True)
        is_nonpos_replace = (~is_pos) & is_speech & (pos_cnt >= min_pos)
        scores = np.where(is_nonpos_replace, -np.inf, scores)
        return scores

    def _boost_topk_scores(self, scores: np.ndarray, n_boost: int, scale_factor: float = 1.0, offset: float = 0.5) -> np.ndarray:
        if n_boost <= 0:
            return scores
        _, n_frames, n_spk = scores.shape
        k = min(n_boost, n_frames)
        for spk in range(n_spk):
            col = scores[0, :, spk]
            idx = np.argpartition(-col, kth=k - 1)[:k]
            scores[0, idx, spk] -= scale_factor * math.log(offset)
        return scores

    def _compress_spkcache(self, emb_seq: np.ndarray, preds: np.ndarray, mean_sil_emb: np.ndarray):
        _, n_frames, n_spk = preds.shape
        per_spk = self.spkcache_len // n_spk - self.spkcache_sil_frames_per_spk
        strong_b = math.floor(per_spk * self.strong_boost_rate)
        weak_b = math.floor(per_spk * self.weak_boost_rate)
        min_pos = math.floor(per_spk * self.min_pos_scores_rate)

        scores = self._get_log_pred_scores(preds)
        scores = self._disable_low_scores(preds, scores, min_pos)

        if self.scores_boost_latest > 0.0 and n_frames > self.spkcache_len:
            scores[:, self.spkcache_len :, :] += self.scores_boost_latest

        scores = self._boost_topk_scores(scores, strong_b, scale_factor=2.0)
        scores = self._boost_topk_scores(scores, weak_b, scale_factor=1.0)

        if self.spkcache_sil_frames_per_spk > 0:
            pad = np.full((1, self.spkcache_sil_frames_per_spk, n_spk), np.inf, dtype=scores.dtype)
            scores = np.concatenate([scores, pad], axis=1)

        n_tot = scores.shape[1]
        n_no_sil = n_tot - self.spkcache_sil_frames_per_spk
        flat = scores.transpose(0, 2, 1).reshape(1, -1)[0]
        k = self.spkcache_len
        topk_idx = np.argpartition(-flat, kth=k - 1)[:k]
        valid = flat[topk_idx] != -np.inf
        topk_idx = np.where(valid, topk_idx, self.max_index)
        topk_sorted = np.sort(topk_idx)
        is_disabled = topk_sorted == self.max_index
        frame_idx = topk_sorted % n_tot
        is_disabled = is_disabled | (frame_idx >= n_no_sil)
        frame_idx = np.where(is_disabled, 0, frame_idx)

        emb_g = emb_seq[:, frame_idx, :]
        sil_exp = np.broadcast_to(mean_sil_emb[:, None, :], emb_g.shape)
        emb_g = np.where(is_disabled[None, :, None], sil_exp, emb_g)

        pred_g = preds[:, frame_idx, :]
        pred_g = np.where(is_disabled[None, :, None], 0.0, pred_g)
        return emb_g.astype(np.float32), pred_g.astype(np.float32)

    def _streaming_update(self, state: SortformerStreamingState, chunk_embs: np.ndarray, preds: np.ndarray, lc_f: int, rc_f: int):
        sc_len = state.spkcache.shape[1]
        fi_len = state.fifo.shape[1]
        ch_len = chunk_embs.shape[1] - lc_f - rc_f

        state.fifo_preds = preds[:, sc_len : sc_len + fi_len, :]
        ch_core = chunk_embs[:, lc_f : lc_f + ch_len, :]
        ch_preds = preds[:, sc_len + fi_len + lc_f : sc_len + fi_len + lc_f + ch_len, :]

        state.fifo = np.concatenate([state.fifo, ch_core], axis=1)
        state.fifo_preds = np.concatenate([state.fifo_preds, ch_preds], axis=1)

        if fi_len + ch_len > self.fifo_len:
            pop = max(self.spkcache_update_period, ch_len - self.fifo_len + fi_len)
            pop = min(pop, fi_len + ch_len)
            pop_embs = state.fifo[:, :pop, :]
            pop_preds = state.fifo_preds[:, :pop, :]
            state.mean_sil_emb, state.n_sil_frames = self._get_silence_profile(
                state.mean_sil_emb, state.n_sil_frames, pop_embs, pop_preds
            )
            state.fifo = state.fifo[:, pop:, :]
            state.fifo_preds = state.fifo_preds[:, pop:, :]

            state.spkcache = np.concatenate([state.spkcache, pop_embs], axis=1)
            if state.spkcache_compressed:
                state.spkcache_preds = np.concatenate([state.spkcache_preds, pop_preds], axis=1)
            else:
                state.spkcache_preds = np.concatenate([preds[:, :sc_len, :], pop_preds], axis=1)

            if state.spkcache.shape[1] > self.spkcache_len:
                state.spkcache, state.spkcache_preds = self._compress_spkcache(
                    state.spkcache, state.spkcache_preds, state.mean_sil_emb
                )
                state.spkcache_compressed = True

        return ch_preds

    def infer_probs(self, audio: np.ndarray, normalize: str = "NA") -> np.ndarray:
        """Return per-80ms-frame speaker probabilities of shape (T, 4)."""
        feats = compute_log_mel_nemo(audio, self.mel_fb, self.mel_win, normalize=normalize)  # (128, F)
        feat_len = feats.shape[1]
        state = SortformerStreamingState(self.emb_dim, self.n_spk)
        all_preds = []

        stt = 0
        end = 0
        while end < feat_len:
            left_off = min(self.lc * self.sub, stt)
            end = min(stt + self.chunk_len * self.sub, feat_len)
            right_off = min(self.rc * self.sub, feat_len - end)
            chunk = feats[:, stt - left_off : end + right_off].T[None, :, :].astype(np.float32)  # (1, t, 128)
            chunk_len_arr = np.array([chunk.shape[1]], dtype=np.int64)
            sc_len_arr = np.array([state.spkcache.shape[1]], dtype=np.int64)
            fi_len_arr = np.array([state.fifo.shape[1]], dtype=np.int64)

            preds, ch_embs, _ = self.sess.run(None, {
                "chunk": chunk,
                "chunk_lengths": chunk_len_arr,
                "spkcache": state.spkcache,
                "spkcache_lengths": sc_len_arr,
                "fifo": state.fifo,
                "fifo_lengths": fi_len_arr,
            })
            # Convert context offsets in mel frames -> 80ms subsampled frames
            lc_f = round(left_off / self.sub)
            rc_f = round(right_off / self.sub)
            ch_preds = self._streaming_update(state, ch_embs, preds, lc_f, rc_f)
            all_preds.append(ch_preds[0])
            stt = end

        return np.vstack(all_preds) if all_preds else np.zeros((0, self.n_spk), dtype=np.float32)


def probs_to_segments(
    probs: np.ndarray,
    thr: float = 0.50,
    median_k: int = 11,
    min_on_sec: float = 0.20,
    min_off_sec: float = 0.20,
) -> list[tuple[float, float, str]]:
    if len(probs) == 0:
        return []
    out: list[tuple[float, float, str]] = []
    for spk in range(probs.shape[1]):
        p = probs[:, spk]
        if median_k > 1 and len(p) >= median_k:
            p = median_filter(p, size=median_k)
        active = p >= thr
        runs: list[list[float]] = []
        s = None
        for i, v in enumerate(active):
            if v and s is None:
                s = i
            elif not v and s is not None:
                runs.append([s * FRAME_SEC, i * FRAME_SEC])
                s = None
        if s is not None:
            runs.append([s * FRAME_SEC, len(active) * FRAME_SEC])
        merged: list[list[float]] = []
        for rs, re in runs:
            if merged and rs - merged[-1][1] <= min_off_sec:
                merged[-1][1] = max(merged[-1][1], re)
            else:
                merged.append([rs, re])
        for rs, re in merged:
            if re - rs >= min_on_sec:
                out.append((rs, re, f"SPK_{spk}"))
    out.sort(key=lambda x: (x[0], x[1]))
    return out


def run_tags(tags: list[str], out_path: Path, use_agc: bool, normalize: str, thr: float, preset: str, save_samples: list[str] | None = None) -> None:
    if save_samples is None:
        save_samples = []
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    if preset == "high":
        model = SortformerONNX(chunk_len=124, chunk_left_context=1, chunk_right_context=1, fifo_len=124, spkcache_len=188, spkcache_update_period=124)
    elif preset == "vhigh":
        model = SortformerONNX(chunk_len=340, chunk_left_context=1, chunk_right_context=40, fifo_len=40, spkcache_len=188, spkcache_update_period=300)
    else:
        raise ValueError(preset)

    specs = get_dataset_specs()
    existing = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else []
    done = {(r["preset"], r["tag"]) for r in existing}
    run_key = f"{preset}_agc{int(use_agc)}_{normalize}_t{thr}"

    for tag in tags:
        if (run_key, tag) in done:
            print(f"SKIP {tag} ({run_key})", flush=True)
            continue
        sp = specs[tag]
        proc = psutil.Process()
        peak_mb = proc.memory_info().rss / (1024.0 * 1024.0)
        t0 = time.perf_counter()
        audio, sr = sf.read(sp["wav"], dtype="float32")
        if audio.ndim > 1:
            audio = audio[:, 0]
        start_s = sp.get("start_s", 0.0)
        end_s = sp.get("end_s")
        if end_s is not None:
            audio = audio[int(start_s * sr) : int(end_s * sr)]
        dur = len(audio) / float(sr)
        if use_agc:
            audio = apply_smart_agc(audio, sr)
        probs = model.infer_probs(audio, normalize=normalize)
        peak_mb = max(peak_mb, proc.memory_info().rss / (1024.0 * 1024.0))
        hyp = probs_to_segments(probs, thr=thr, median_k=5, min_on_sec=0.15, min_off_sec=0.15)
        elapsed = time.perf_counter() - t0
        ref = load_rttm_segments(sp["rttm"], start_s, end_s)
        m = evaluate_segments(ref, hyp)

        # Optional transcript join
        join_m = None
        tp = sp.get("transcript")
        if tp is not None and tp.exists():
            t_segs = json.loads(tp.read_text(encoding="utf-8"))
            if end_s is not None:
                t_segs = [{**x, "start": x["start"] - start_s, "end": x["end"] - start_s} for x in t_segs if x["end"] > start_s and x["start"] < end_s]
            ok = 0
            for item in t_segs:
                ts, te = float(item["start"]), float(item["end"])
                tm = 0.5 * (ts + te)
                ov_by = {}
                for hs, he, hspk in hyp:
                    ov = interval_overlap(ts, te, hs, he)
                    if ov > 0:
                        ov_by[hspk] = ov_by.get(hspk, 0.0) + ov
                pred = max(ov_by.items(), key=lambda p: p[1])[0] if ov_by else (
                    min(hyp, key=lambda h: min(abs(tm - h[0]), abs(tm - h[1])))[2] if hyp else "UNKNOWN"
                )
                if m["speaker_mapping"].get(pred) == item["speaker"]:
                    ok += 1
            join_m = {"n_turns": len(t_segs), "overlap_join_correct": ok, "overlap_join_pct": round(100.0 * ok / max(len(t_segs), 1), 1)}

        if tag in save_samples:
            sample_p = SPEAKERS_2_DIR / f"sample_sf_{run_key}_{tag}.json"
            sample_p.write_text(json.dumps({
                "mapping": m["speaker_mapping"],
                "reference": [[round(s, 2), round(e, 2), spk] for s, e, spk in ref[:40]],
                "hypothesis": [[round(s, 2), round(e, 2), spk] for s, e, spk in hyp[:40]],
            }, ensure_ascii=False, indent=2), encoding="utf-8")

        row = {
            "route": "sortformer-v2-onnx",
            "preset": run_key,
            "tag": tag,
            "duration_sec": round(dur, 1),
            "elapsed_sec": round(elapsed, 2),
            "rtf": round(elapsed / max(dur, 1e-6), 3),
            "peak_rss_mb": round(peak_mb, 1),
            "prob_max": round(float(probs.max()) if len(probs) else 0.0, 3),
            **m,
            "join": join_m,
        }
        existing.append(row)
        out_path.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({k: v for k, v in row.items() if k != "speaker_mapping"}), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--out", default=str(SPEAKERS_2_DIR / "results_sortformer_v2.json"))
    ap.add_argument("--agc", action="store_true")
    ap.add_argument("--normalize", choices=["NA", "per_feature"], default="NA")
    ap.add_argument("--thr", type=float, default=0.50)
    ap.add_argument("--preset", choices=["high", "vhigh"], default="high")
    ap.add_argument("--save-samples", nargs="*", default=[])
    args = ap.parse_args()
    run_tags(args.tags, Path(args.out), args.agc, args.normalize, args.thr, args.preset, args.save_samples)


if __name__ == "__main__":
    main()
