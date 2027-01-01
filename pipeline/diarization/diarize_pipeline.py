import argparse
import json
import os
import time
import warnings
from collections import defaultdict
from pathlib import Path

warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np
import psutil
import sherpa_onnx
import soundfile as sf
from scipy.optimize import linear_sum_assignment

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_and_bench import (
    CACHE_DIR,
    DATA_1,
    DATA_2,
    EMB_MODELS,
    FRAME_STEP_SEC,
    SAMPLE_RATE,
    SPEAKERS_2_DIR,
    apply_smart_agc,
    evaluate_segments,
    extract_embeddings,
    get_dataset_specs,
    interval_overlap,
    load_rttm_segments,
    make_sliding_windows,
    optimal_mapping,
    probs_to_speech_islands,
    run_pyannote_vad_and_overlap,
    run_silero_vad_probs,
)
from sweep_methods import (
    ahc_cluster,
    ahc_silhouette_cluster,
    compute_centroids,
    fold_small_clusters,
    merge_close_centroids,
    normalize_rows,
    score_transcript_join,
    spectral_eigengap_cluster,
    viterbi_smooth_windows,
    windows_to_segments,
)

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["NUMEXPR_NUM_THREADS"] = "4"


def refine_boundaries_fine(
    audio: np.ndarray,
    segments: list[tuple[float, float, str]],
    centroids: dict[int, np.ndarray],
    emb_model_path: Path,
    sr: int = SAMPLE_RATE,
    sub_win_sec: float = 0.70,
    sub_step_sec: float = 0.12,
    search_radius_sec: float = 0.65,
    max_gap_sec: float = 0.60,
) -> tuple[list[tuple[float, float, str]], float]:
    """Refine speaker-switch boundaries by scoring short centered windows around each transition."""
    t0 = time.perf_counter()
    if len(segments) < 2 or len(centroids) < 2:
        return segments, time.perf_counter() - t0

    segs = [list(s) for s in sorted(segments, key=lambda x: (x[0], x[1]))]
    extractor = sherpa_onnx.SpeakerEmbeddingExtractor(
        sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(emb_model_path), num_threads=4)
    )
    dur = len(audio) / float(sr)

    def embed_window(t_center: float) -> np.ndarray | None:
        hs = 0.5 * sub_win_sec
        si = max(0, int(round((t_center - hs) * sr)))
        ei = min(len(audio), int(round((t_center + hs) * sr)))
        chunk = audio[si:ei]
        if len(chunk) < int(0.2 * sr):
            return None
        st = extractor.create_stream()
        st.accept_waveform(sample_rate=sr, waveform=chunk)
        st.input_finished()
        if not extractor.is_ready(st):
            return None
        v = np.asarray(extractor.compute(st), dtype=np.float32)
        n = float(np.linalg.norm(v))
        return v / n if n > 1e-8 else None

    for i in range(len(segs) - 1):
        s1, e1, spk1 = segs[i]
        s2, e2, spk2 = segs[i + 1]
        if spk1 == spk2:
            continue
        gap = s2 - e1
        if gap > max_gap_sec or gap < -0.2:
            continue
        c1 = centroids.get(int(spk1.split("_")[1]))
        c2 = centroids.get(int(spk2.split("_")[1]))
        if c1 is None or c2 is None:
            continue
        t_mid = 0.5 * (e1 + s2)
        lo = max(s1 + 0.15, t_mid - search_radius_sec)
        hi = min(e2 - 0.15, t_mid + search_radius_sec)
        if hi - lo < 0.25:
            continue
        centers = np.arange(lo, hi + 1e-6, sub_step_sec)
        diffs = []
        valid_ts = []
        for tc in centers:
            if tc < 0.1 or tc > dur - 0.1:
                continue
            v = embed_window(float(tc))
            if v is None:
                continue
            # Positive => speaker 1, Negative => speaker 2
            diffs.append(float(np.dot(v, c1) - np.dot(v, c2)))
            valid_ts.append(float(tc))
        if len(diffs) < 3:
            continue
        diffs_arr = np.array(diffs, dtype=np.float64)
        # Find split index maximizing sum(left) - sum(right)
        best_split = None
        best_score = -1e18
        total_sum = float(diffs_arr.sum())
        prefix = 0.0
        for idx in range(len(diffs_arr) - 1):
            prefix += float(diffs_arr[idx])
            score = prefix - (total_sum - prefix)
            if score > best_score:
                best_score = score
                best_split = idx
        if best_split is None:
            continue
        t_new = 0.5 * (valid_ts[best_split] + valid_ts[best_split + 1])
        # Move boundary preserving tiny gap or direct abut
        if gap <= 0.08:
            segs[i][1] = t_new
            segs[i + 1][0] = t_new
        else:
            half_g = 0.5 * gap
            segs[i][1] = max(s1 + 0.15, t_new - half_g)
            segs[i + 1][0] = min(e2 - 0.15, t_new + half_g)

    out = [(float(s), float(e), spk) for s, e, spk in segs if e - s >= 0.15]
    return out, time.perf_counter() - t0


def run_end_to_end_file(
    tag: str,
    cfg: dict,
    save_sample: bool = False,
) -> dict:
    """Run the complete pipeline end-to-end (no cached shortcuts) measuring true time and peak RAM."""
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    specs = get_dataset_specs()
    sp = specs[tag]
    wav_path = sp["wav"]
    rttm_path = sp["rttm"]
    start_s = sp.get("start_s", 0.0)
    end_s = sp.get("end_s")

    proc = psutil.Process()
    peak_mb = proc.memory_info().rss / (1024.0 * 1024.0)
    t_total0 = time.perf_counter()

    audio, sr = sf.read(wav_path, dtype="float32")
    if audio.ndim > 1:
        audio = audio[:, 0]
    if end_s is not None:
        audio = audio[int(start_s * sr) : int(end_s * sr)]
    elif start_s > 0:
        audio = audio[int(start_s * sr) :]
    dur = len(audio) / float(sr)

    # Step 1: Smart AGC for VAD (and optionally embeddings)
    t_vad0 = time.perf_counter()
    audio_agc = apply_smart_agc(audio, sr)
    vad_src = cfg["vad_source"]
    vad_thr = cfg["vad_thr"]
    if vad_src in ("union_agc", "avg_agc", "py_agc"):
        py_sp_agc, py_ov_agc = run_pyannote_vad_and_overlap(audio_agc, sr)
    else:
        py_sp_agc, py_ov_agc = run_pyannote_vad_and_overlap(audio, sr)
    if vad_src in ("union_agc", "avg_agc", "silero_agc"):
        sil_agc = run_silero_vad_probs(audio_agc, sr)
    else:
        sil_agc = None
    t_vad = time.perf_counter() - t_vad0
    peak_mb = max(peak_mb, proc.memory_info().rss / (1024.0 * 1024.0))

    if vad_src == "union_agc":
        vad_probs = np.maximum(py_sp_agc, sil_agc)
    elif vad_src == "avg_agc":
        vad_probs = 0.5 * (py_sp_agc + sil_agc)
    elif vad_src == "py_agc":
        vad_probs = py_sp_agc
    elif vad_src == "py_raw":
        vad_probs = py_sp_agc
    else:
        vad_probs = sil_agc

    # Step 2: Cut speech into overlapping windows
    islands = probs_to_speech_islands(
        vad_probs, thr=vad_thr,
        min_on_sec=cfg.get("min_on", 0.2),
        min_off_sec=cfg.get("min_off", 0.3),
        pad_sec=cfg.get("pad_sec", 0.06),
    )
    windows = make_sliding_windows(
        islands,
        win_sec=cfg["win_sec"],
        step_sec=cfg["step_sec"],
        min_win_sec=0.25,
    )
    windows_arr = np.array(windows, dtype=np.float32) if windows else np.zeros((0, 2), dtype=np.float32)
    ov_fracs = np.array([
        float(np.mean(py_ov_agc[max(0, int(s / FRAME_STEP_SEC)) : min(len(py_ov_agc), max(int(s / FRAME_STEP_SEC) + 1, int(np.ceil(e / FRAME_STEP_SEC))))]))
        for s, e in windows
    ], dtype=np.float32)

    # Step 3: Extract embeddings (one per window)
    emb_audio = audio_agc if cfg.get("audio_mode", "raw") == "agc" else audio
    emb_path = EMB_MODELS[cfg["emb"]]
    t_emb0 = time.perf_counter()
    embs = normalize_rows(extract_embeddings(emb_audio, windows, emb_path, sr).astype(np.float32))
    t_emb = time.perf_counter() - t_emb0
    peak_mb = max(peak_mb, proc.memory_info().rss / (1024.0 * 1024.0))

    # Step 4: Cluster clean single-speaker windows + fold small clusters + merge close centroids
    t_cl0 = time.perf_counter()
    if len(windows_arr) == 0:
        hyp_segs = []
        centroids = {}
        t_cl = 0.0
        t_ref = 0.0
    else:
        durations = windows_arr[:, 1] - windows_arr[:, 0]
        clean_mask = (durations >= cfg.get("min_train_win", 0.9)) & (ov_fracs <= cfg.get("max_ov_frac", 0.15))
        if clean_mask.sum() < 6:
            clean_mask = durations >= 0.5
        if clean_mask.sum() < 2:
            clean_mask = np.ones(len(windows_arr), dtype=bool)
        train_embs = embs[clean_mask]
        train_durs = durations[clean_mask]

        method = cfg["method"]
        if method == "ahc":
            t_lbl = ahc_cluster(train_embs, distance_threshold=cfg["thr"], linkage="average")
        elif method == "ahc_sil":
            t_lbl = ahc_silhouette_cluster(train_embs, max_k=cfg.get("max_k", 10), single_spk_sim=cfg.get("single_sim", 0.55))
        elif method == "spectral":
            t_lbl, _ = spectral_eigengap_cluster(
                train_embs, max_k=cfg.get("max_k", 10),
                p_frac=cfg.get("p_frac", 0.15), mode="fixed",
                single_spk_sim=cfg.get("single_sim", 0.55),
                binarize=cfg.get("binarize", False),
            )
        elif method == "nme_sc":
            t_lbl, _ = spectral_eigengap_cluster(
                train_embs, max_k=cfg.get("max_k", 10),
                mode="nme", single_spk_sim=cfg.get("single_sim", 0.55),
                binarize=cfg.get("binarize", True),
            )
        else:
            raise ValueError(method)

        t_lbl = fold_small_clusters(
            train_embs, t_lbl, train_durs,
            min_sec=cfg.get("fold_min_sec", 3.0),
            min_share=cfg.get("fold_min_share", 0.04),
        )
        if cfg.get("merge_cos", 0.0) > 0:
            t_lbl = merge_close_centroids(train_embs, t_lbl, train_durs, merge_cos=cfg["merge_cos"])

        centroids = compute_centroids(train_embs, t_lbl, train_durs)
        win_labels = viterbi_smooth_windows(embs, windows_arr, centroids, switch_penalty=cfg.get("switch_pen", 0.06))
        hyp_segs = windows_to_segments(
            windows_arr, win_labels, vad_probs, vad_thr,
            use_weighted_vote=cfg.get("weighted_vote", True),
            min_on_sec=cfg.get("min_on", 0.2),
            min_off_sec=cfg.get("min_off", 0.3),
        )
        t_cl = time.perf_counter() - t_cl0

        # Step 5: Optional fine boundary refinement
        if cfg.get("refine_boundaries", False):
            hyp_segs, t_ref = refine_boundaries_fine(emb_audio, hyp_segs, centroids, emb_path, sr)
        else:
            t_ref = 0.0

    peak_mb = max(peak_mb, proc.memory_info().rss / (1024.0 * 1024.0))
    t_total = time.perf_counter() - t_total0

    ref_segs = load_rttm_segments(rttm_path, start_s, end_s)
    metrics = evaluate_segments(ref_segs, hyp_segs)

    # Optional transcript join
    join_metrics = None
    tp = sp.get("transcript")
    if tp is not None and tp.exists():
        t_segs = json.loads(tp.read_text(encoding="utf-8"))
        if end_s is not None:
            t_segs = [
                {**x, "start": x["start"] - start_s, "end": x["end"] - start_s}
                for x in t_segs if x["end"] > start_s and x["start"] < end_s
            ]
        # Compute segment embeddings directly on transcriber segments
        extractor = sherpa_onnx.SpeakerEmbeddingExtractor(
            sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(emb_path), num_threads=4)
        )
        seg_embs = []
        for x in t_segs:
            s_t, e_t = max(0.0, float(x["start"])), min(dur, float(x["end"]))
            sub = make_sliding_windows([(s_t, e_t)], win_sec=1.5, step_sec=0.75, min_win_sec=0.1) or [(s_t, max(s_t + 0.2, e_t))]
            sv = []
            for ss, ee in sub:
                ch = emb_audio[max(0, int(ss * sr)) : min(len(emb_audio), int(ee * sr))]
                if len(ch) < int(0.15 * sr):
                    ch = np.pad(ch, (0, int(0.15 * sr) - len(ch)))
                st = extractor.create_stream()
                st.accept_waveform(sample_rate=sr, waveform=ch)
                st.input_finished()
                if extractor.is_ready(st):
                    v = np.asarray(extractor.compute(st), dtype=np.float32)
                    n = float(np.linalg.norm(v))
                    if n > 1e-8:
                        sv.append(v / n)
            if sv:
                m = np.mean(sv, axis=0)
                mn = float(np.linalg.norm(m))
                seg_embs.append(m / mn if mn > 1e-8 else m)
            else:
                seg_embs.append(np.zeros(extractor.dim, dtype=np.float32))
        tseg_arr = np.vstack(seg_embs) if seg_embs else None
        join_metrics = score_transcript_join(tp, hyp_segs, centroids, tseg_arr, metrics["speaker_mapping"], start_s, end_s)

        if save_sample:
            # Build per-turn sample lines for RESULT.md
            lines = []
            cids = sorted(centroids.keys())
            C = np.vstack([centroids[c] for c in cids]) if cids else None
            E = normalize_rows(tseg_arr.astype(np.float32)) if tseg_arr is not None else None
            for idx, item in enumerate(t_segs):
                ts, te = float(item["start"]), float(item["end"])
                tm = 0.5 * (ts + te)
                ov_by = defaultdict(float)
                for hs, he, hspk in hyp_segs:
                    ov = interval_overlap(ts, te, hs, he)
                    if ov > 0:
                        ov_by[hspk] += ov
                pred_ov = max(ov_by.items(), key=lambda p: p[1])[0] if ov_by else (
                    min(hyp_segs, key=lambda h: min(abs(tm - h[0]), abs(tm - h[1])))[2] if hyp_segs else "UNKNOWN"
                )
                pred_emb = f"SPK_{cids[int(np.argmax(E[idx] @ C.T))]}" if (E is not None and C is not None) else "UNKNOWN"
                lines.append({
                    "start": round(ts, 2), "end": round(te, 2),
                    "ref": item["speaker"],
                    "pred_ov": pred_ov, "mapped_ov": metrics["speaker_mapping"].get(pred_ov, "?"),
                    "pred_emb": pred_emb, "mapped_emb": metrics["speaker_mapping"].get(pred_emb, "?"),
                    "text": item["text"],
                })
            sample_p = SPEAKERS_2_DIR / f"sample_{tag}.json"
            sample_p.write_text(json.dumps({"mapping": metrics["speaker_mapping"], "lines": lines}, ensure_ascii=False, indent=2), encoding="utf-8")

    if save_sample and tp is None:
        sample_p = SPEAKERS_2_DIR / f"sample_{tag}.json"
        sample_p.write_text(json.dumps({
            "mapping": metrics["speaker_mapping"],
            "reference": [[round(s, 2), round(e, 2), spk] for s, e, spk in ref_segs[:40]],
            "hypothesis": [[round(s, 2), round(e, 2), spk] for s, e, spk in hyp_segs[:40]],
        }, indent=2), encoding="utf-8")

    row = {
        "tag": tag,
        "split": sp.get("split", "judge"),
        "duration_sec": round(dur, 1),
        "n_windows": len(windows_arr),
        "vad_sec": round(t_vad, 2),
        "emb_sec": round(t_emb, 2),
        "cluster_sec": round(t_cl, 2),
        "refine_sec": round(t_ref, 2),
        "elapsed_sec": round(t_total, 2),
        "rtf": round(t_total / max(dur, 1e-6), 3),
        "peak_rss_mb": round(peak_mb, 1),
        "config": cfg["name"],
        **metrics,
        "join": join_metrics,
    }
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config-json", default=None)
    ap.add_argument("--config-file", default=None)
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--save-samples", nargs="*", default=[])
    args = ap.parse_args()

    if args.config_file:
        cfg = json.loads(Path(args.config_file).read_text(encoding="utf-8"))
    elif args.config_json:
        cfg = json.loads(args.config_json)
    else:
        raise SystemExit("Provide --config-file or --config-json")
    out_path = Path(args.out)
    existing = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else []
    done_keys = {(r["config"], r["tag"]) for r in existing}

    for tag in args.tags:
        if (cfg["name"], tag) in done_keys:
            print(f"SKIP {tag} (already in {out_path.name})", flush=True)
            continue
        row = run_end_to_end_file(tag, cfg, save_sample=(tag in args.save_samples))
        existing.append(row)
        out_path.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")
        brief = {k: v for k, v in row.items() if k != "speaker_mapping"}
        print(json.dumps(brief, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
