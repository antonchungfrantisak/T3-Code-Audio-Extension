import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.sparse.csgraph import laplacian
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import silhouette_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_and_bench import (
    CACHE_DIR,
    FRAME_STEP_SEC,
    evaluate_segments,
    get_dataset_specs,
    interval_overlap,
    load_rttm_segments,
    optimal_mapping,
    probs_to_speech_islands,
    vad_speech_recall_and_fa,
)


def normalize_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, 1e-8)


def compute_centroids(embs: np.ndarray, labels: np.ndarray, weights: np.ndarray | None = None) -> dict[int, np.ndarray]:
    centroids: dict[int, np.ndarray] = {}
    for cid in sorted(set(int(c) for c in labels if c >= 0)):
        mask = labels == cid
        if weights is not None:
            w = weights[mask, None]
            c = (embs[mask] * w).sum(axis=0)
        else:
            c = embs[mask].mean(axis=0)
        n = float(np.linalg.norm(c))
        if n > 1e-8:
            centroids[cid] = c / n
    return centroids


def fold_small_clusters(
    embs: np.ndarray,
    labels: np.ndarray,
    durations: np.ndarray,
    min_sec: float = 3.0,
    min_share: float = 0.04,
) -> np.ndarray:
    """Iteratively fold clusters below min_sec or min_share of total speech into nearest big cluster."""
    labels = labels.copy()
    total_dur = float(durations.sum())
    if total_dur <= 0:
        return labels
    thresh_dur = max(min_sec, min_share * total_dur)
    while True:
        cids = sorted(set(int(c) for c in labels))
        if len(cids) <= 1:
            break
        dur_by_c = {c: float(durations[labels == c].sum()) for c in cids}
        small = [c for c in cids if dur_by_c[c] < thresh_dur]
        if not small:
            break
        # Fold the smallest cluster into the nearest remaining cluster
        c_small = min(small, key=lambda c: dur_by_c[c])
        others = [c for c in cids if c != c_small]
        if not others:
            break
        cents = compute_centroids(embs, labels, durations)
        if c_small not in cents:
            labels[labels == c_small] = others[0]
            continue
        best_other = max(
            others,
            key=lambda c: float(np.dot(cents[c_small], cents[c])) if c in cents else -1.0,
        )
        labels[labels == c_small] = best_other
    # Relabel contiguously 0..K-1
    uniq = sorted(set(int(c) for c in labels))
    remap = {c: i for i, c in enumerate(uniq)}
    return np.array([remap[int(c)] for c in labels], dtype=np.int32)


def merge_close_centroids(
    embs: np.ndarray,
    labels: np.ndarray,
    durations: np.ndarray,
    merge_cos: float = 0.65,
) -> np.ndarray:
    labels = labels.copy()
    while True:
        cids = sorted(set(int(c) for c in labels))
        if len(cids) <= 1:
            break
        cents = compute_centroids(embs, labels, durations)
        best_pair = None
        best_sim = -1.0
        for i, c1 in enumerate(cids):
            for c2 in cids[i + 1 :]:
                if c1 in cents and c2 in cents:
                    sim = float(np.dot(cents[c1], cents[c2]))
                    if sim > best_sim:
                        best_sim = sim
                        best_pair = (c1, c2)
        if best_pair is None or best_sim < merge_cos:
            break
        # Keep the larger cluster id
        c1, c2 = best_pair
        d1 = float(durations[labels == c1].sum())
        d2 = float(durations[labels == c2].sum())
        keep, drop = (c1, c2) if d1 >= d2 else (c2, c1)
        labels[labels == drop] = keep
    uniq = sorted(set(int(c) for c in labels))
    remap = {c: i for i, c in enumerate(uniq)}
    return np.array([remap[int(c)] for c in labels], dtype=np.int32)


def ahc_cluster(embs: np.ndarray, distance_threshold: float, linkage: str = "average") -> np.ndarray:
    if len(embs) <= 1:
        return np.zeros(len(embs), dtype=np.int32)
    return AgglomerativeClustering(
        n_clusters=None,
        distance_threshold=distance_threshold,
        metric="cosine",
        linkage=linkage,
    ).fit_predict(embs).astype(np.int32)


def ahc_silhouette_cluster(embs: np.ndarray, max_k: int = 8, single_spk_sim: float = 0.55) -> np.ndarray:
    n = len(embs)
    if n <= 2:
        return np.zeros(n, dtype=np.int32)
    sim = embs @ embs.T
    # Single-speaker guard: if 10th percentile similarity is already high
    triu = sim[np.triu_indices(n, k=1)]
    if float(np.percentile(triu, 15)) >= single_spk_sim:
        return np.zeros(n, dtype=np.int32)
    dist = np.clip(1.0 - sim, 0.0, 2.0)
    np.fill_diagonal(dist, 0.0)
    best_k = 2
    best_score = -1.0
    best_labels = np.zeros(n, dtype=np.int32)
    upper = min(max_k, n - 1)
    for k in range(2, upper + 1):
        lbl = AgglomerativeClustering(n_clusters=k, metric="precomputed", linkage="average").fit_predict(dist)
        if len(set(lbl)) < 2:
            continue
        sc = float(silhouette_score(dist, lbl, metric="precomputed"))
        if sc > best_score:
            best_score = sc
            best_k = k
            best_labels = lbl
    if best_score < 0.08:
        return np.zeros(n, dtype=np.int32)
    return best_labels.astype(np.int32)


def prune_and_symmetrize_affinity(sim: np.ndarray, p_neighbors: int) -> np.ndarray:
    """Row-wise keep top-p similarities (scaled 0..1), binarize or keep values, symmetrize."""
    n = sim.shape[0]
    A = np.zeros_like(sim, dtype=np.float64)
    p = max(1, min(p_neighbors, n))
    # Keep top-p per row (including self)
    idx = np.argpartition(-sim, kth=p - 1, axis=1)[:, :p]
    rows = np.arange(n)[:, None]
    A[rows, idx] = np.clip(sim[rows, idx], 0.0, 1.0)
    # Symmetrize
    A = 0.5 * (A + A.T)
    return A


def spectral_eigengap_cluster(
    embs: np.ndarray,
    max_k: int = 8,
    p_frac: float = 0.15,
    mode: str = "fixed",  # "fixed" or "nme"
    single_spk_sim: float = 0.55,
    binarize: bool = False,
) -> tuple[np.ndarray, int]:
    """Normalized-Laplacian spectral clustering with eigengap (fixed-p or NME-SC auto-p)."""
    n = len(embs)
    if n <= 3:
        return np.zeros(n, dtype=np.int32), 1
    sim = np.clip(embs @ embs.T, -1.0, 1.0)
    triu = sim[np.triu_indices(n, k=1)]
    if float(np.percentile(triu, 15)) >= single_spk_sim:
        return np.zeros(n, dtype=np.int32), 1

    # Cosine affinity shifted to [0, 1] for pruning
    sim_pos = 0.5 * (sim + 1.0)

    def build_lap_eigs(p_val: int):
        if binarize:
            A = np.zeros((n, n), dtype=np.float64)
            p_c = max(1, min(p_val, n))
            idx = np.argpartition(-sim_pos, kth=p_c - 1, axis=1)[:, :p_c]
            A[np.arange(n)[:, None], idx] = 1.0
            A = 0.5 * (A + A.T)
        else:
            A = prune_and_symmetrize_affinity(sim_pos, p_val)
        np.fill_diagonal(A, 0.0)
        # Check degree
        L = laplacian(A, normed=True)
        k_eig = min(max_k + 2, n)
        vals, vecs = eigh(L, subset_by_index=[0, k_eig - 1])
        return vals, vecs

    if mode == "nme":
        # Park et al. 2019 Auto-Tuning Spectral Clustering
        max_p = max(2, min(int(round(0.35 * n)), 60))
        min_p = max(2, min(4, max_p))
        step = max(1, (max_p - min_p) // 16)
        p_cands = list(range(min_p, max_p + 1, step))
        best_r = float("inf")
        best_k = 2
        best_vecs = None
        for p_val in p_cands:
            vals, vecs = build_lap_eigs(p_val)
            # Eigengaps for k = 1..max_k (gap between lambda_{k} and lambda_{k-1})
            max_idx = min(max_k, len(vals) - 1)
            if max_idx < 1:
                continue
            gaps = np.diff(vals[: max_idx + 1])
            # Ignore trivial k=1 gap? Keep k>=1 so 1-speaker is possible if gap[0] dominates
            best_g_idx = int(np.argmax(gaps))
            g_max = float(gaps[best_g_idx])
            if g_max < 1e-6:
                continue
            ratio = (p_val / float(n)) / g_max
            if ratio < best_r:
                best_r = ratio
                best_k = best_g_idx + 1
                best_vecs = vecs
        if best_vecs is None:
            return np.zeros(n, dtype=np.int32), 1
        k_sel = max(1, min(best_k, max_k))
        vecs_use = best_vecs[:, :k_sel]
    else:
        p_val = max(3, min(int(round(p_frac * n)), 80))
        vals, vecs = build_lap_eigs(p_val)
        max_idx = min(max_k, len(vals) - 1)
        gaps = np.diff(vals[: max_idx + 1])
        k_sel = int(np.argmax(gaps)) + 1
        k_sel = max(1, min(k_sel, max_k))
        vecs_use = vecs[:, :k_sel]

    if k_sel == 1:
        return np.zeros(n, dtype=np.int32), 1
    # Row-normalize spectral embeddings and run KMeans
    U = normalize_rows(vecs_use)
    km = KMeans(n_clusters=k_sel, n_init=10, random_state=42)
    labels = km.fit_predict(U).astype(np.int32)
    return labels, k_sel


def viterbi_smooth_windows(
    embs: np.ndarray,
    windows: np.ndarray,
    centroids: dict[int, np.ndarray],
    switch_penalty: float = 0.08,
    max_gap_sec: float = 1.0,
) -> np.ndarray:
    """Assign each window to a cluster using cosine similarity + soft self-transition bonus."""
    cids = sorted(centroids.keys())
    K = len(cids)
    N = len(windows)
    if N == 0 or K == 0:
        return np.zeros(N, dtype=np.int32)
    if K == 1:
        return np.zeros(N, dtype=np.int32)
    C = np.vstack([centroids[c] for c in cids])  # (K, D)
    sims = embs @ C.T  # (N, K)
    if switch_penalty <= 0.0:
        return np.array([cids[i] for i in np.argmax(sims, axis=1)], dtype=np.int32)

    dp = np.zeros((N, K), dtype=np.float64)
    back = np.zeros((N, K), dtype=np.int32)
    dp[0] = sims[0]
    for i in range(1, N):
        gap = float(windows[i, 0] - windows[i - 1, 1])
        pen = switch_penalty if gap <= max_gap_sec else 0.0
        prev = dp[i - 1]
        best_prev_idx = int(np.argmax(prev))
        best_prev_val = float(prev[best_prev_idx])
        for k in range(K):
            stay_score = prev[k]
            sw_score = best_prev_val - pen
            if stay_score >= sw_score:
                dp[i, k] = stay_score + sims[i, k]
                back[i, k] = k
            else:
                dp[i, k] = sw_score + sims[i, k]
                back[i, k] = best_prev_idx
    path = np.zeros(N, dtype=np.int32)
    path[N - 1] = int(np.argmax(dp[N - 1]))
    for i in range(N - 2, -1, -1):
        path[i] = back[i + 1, path[i + 1]]
    return np.array([cids[i] for i in path], dtype=np.int32)


def windows_to_segments(
    windows: np.ndarray,
    win_labels: np.ndarray,
    vad_probs: np.ndarray,
    vad_thr: float,
    use_weighted_vote: bool = True,
    min_on_sec: float = 0.2,
    min_off_sec: float = 0.3,
    vad_mask_pad: float = 0.04,
) -> list[tuple[float, float, str]]:
    """Project overlapping window labels onto 20ms frame grid with Hann weights, masked by VAD."""
    if len(windows) == 0:
        return []
    n_frames = len(vad_probs)
    cids = sorted(set(int(c) for c in win_labels))
    cid_to_idx = {c: i for i, c in enumerate(cids)}
    K = len(cids)
    votes = np.zeros((n_frames, K), dtype=np.float32)

    for (s, e), cid in zip(windows, win_labels):
        i0 = max(0, int(s / FRAME_STEP_SEC))
        i1 = min(n_frames, max(i0 + 1, int(np.ceil(e / FRAME_STEP_SEC))))
        ln = i1 - i0
        if use_weighted_vote and ln >= 3:
            # Raised cosine (emphasize window center where identity is purest, avoid edge bleed)
            w = np.hanning(ln + 2)[1:-1].astype(np.float32)
            w = np.maximum(w, 0.15)
        else:
            w = np.ones(ln, dtype=np.float32)
        votes[i0:i1, cid_to_idx[int(cid)]] += w

    # Build speech mask from VAD islands
    islands = probs_to_speech_islands(vad_probs, thr=vad_thr, min_on_sec=0.2, min_off_sec=0.3, pad_sec=vad_mask_pad)
    speech_mask = np.zeros(n_frames, dtype=bool)
    for s, e in islands:
        speech_mask[max(0, int(s / FRAME_STEP_SEC)) : min(n_frames, int(np.ceil(e / FRAME_STEP_SEC)))] = True

    assigned = np.full(n_frames, -1, dtype=np.int32)
    has_vote = votes.sum(axis=1) > 0
    valid = speech_mask & has_vote
    assigned[valid] = np.argmax(votes[valid], axis=1)

    # Convert frame runs -> raw segments
    raw: list[tuple[float, float, str]] = []
    cur_c = -1
    cur_s = 0
    for i in range(n_frames):
        c = int(assigned[i])
        if c != cur_c:
            if cur_c >= 0:
                raw.append((cur_s * FRAME_STEP_SEC, i * FRAME_STEP_SEC, f"SPK_{cids[cur_c]}"))
            cur_c = c
            cur_s = i
    if cur_c >= 0:
        raw.append((cur_s * FRAME_STEP_SEC, n_frames * FRAME_STEP_SEC, f"SPK_{cids[cur_c]}"))

    # Merge short same-speaker gaps & drop tiny blips
    by_spk: dict[str, list[list[float]]] = defaultdict(list)
    for s, e, spk in raw:
        lst = by_spk[spk]
        if lst and s - lst[-1][1] <= min_off_sec:
            lst[-1][1] = max(lst[-1][1], e)
        else:
            lst.append([s, e])
    out: list[tuple[float, float, str]] = []
    for spk, lst in by_spk.items():
        for s, e in lst:
            if e - s >= min_on_sec:
                out.append((s, e, spk))
    out.sort(key=lambda x: (x[0], x[1]))
    return out


def run_config_on_cache(npz_path: Path, ref_segs: list[tuple[float, float, str]], cfg: dict) -> tuple[dict, list[tuple[float, float, str]], dict[int, np.ndarray]]:
    data = np.load(npz_path, allow_pickle=True)
    windows = data["windows"]
    embs = normalize_rows(data[f"emb_{cfg['emb']}"].astype(np.float32))
    ov_fracs = data["ov_fracs"]
    vad_source = str(data["vad_source"])
    vad_thr = float(data["vad_thr"])
    vad_key_map = {
        "silero_agc": "sil_agc",
        "silero_raw": "sil_raw",
        "py_agc": "py_sp_agc",
        "py_raw": "py_sp_raw",
    }
    if vad_source == "union_agc":
        vad_probs = np.maximum(data["sil_agc"], data["py_sp_agc"])
    else:
        vad_probs = data[vad_key_map[vad_source]]

    if len(windows) == 0:
        return evaluate_segments(ref_segs, []), [], {}

    durations = windows[:, 1] - windows[:, 0]

    # Select clean windows for clustering (exclude overlap & very short windows)
    clean_mask = (durations >= cfg.get("min_train_win", 0.9)) & (ov_fracs <= cfg.get("max_ov_frac", 0.15))
    if clean_mask.sum() < 6:
        clean_mask = durations >= 0.5
    if clean_mask.sum() < 2:
        clean_mask = np.ones(len(windows), dtype=bool)

    train_embs = embs[clean_mask]
    train_durs = durations[clean_mask]

    method = cfg["method"]
    if method == "ahc":
        t_lbl = ahc_cluster(train_embs, distance_threshold=cfg["thr"], linkage="average")
    elif method == "ahc_sil":
        t_lbl = ahc_silhouette_cluster(train_embs, max_k=cfg.get("max_k", 8), single_spk_sim=cfg.get("single_sim", 0.55))
    elif method == "spectral":
        t_lbl, _ = spectral_eigengap_cluster(
            train_embs,
            max_k=cfg.get("max_k", 8),
            p_frac=cfg.get("p_frac", 0.15),
            mode="fixed",
            single_spk_sim=cfg.get("single_sim", 0.55),
            binarize=cfg.get("binarize", False),
        )
    elif method == "nme_sc":
        t_lbl, _ = spectral_eigengap_cluster(
            train_embs,
            max_k=cfg.get("max_k", 8),
            mode="nme",
            single_spk_sim=cfg.get("single_sim", 0.55),
            binarize=cfg.get("binarize", True),
        )
    else:
        raise ValueError(method)

    # Fold small clusters into nearest big cluster
    t_lbl = fold_small_clusters(
        train_embs, t_lbl, train_durs,
        min_sec=cfg.get("fold_min_sec", 3.0),
        min_share=cfg.get("fold_min_share", 0.04),
    )
    # Optional centroid merge
    if cfg.get("merge_cos", 0.0) > 0:
        t_lbl = merge_close_centroids(train_embs, t_lbl, train_durs, merge_cos=cfg["merge_cos"])

    # Compute speaker centroids from clean clustered windows
    centroids = compute_centroids(train_embs, t_lbl, train_durs)

    # Re-assign ALL windows (clean + short + overlap) to centroids (optionally with Viterbi smoothing)
    win_labels = viterbi_smooth_windows(
        embs, windows, centroids,
        switch_penalty=cfg.get("switch_pen", 0.0),
    )
    # Fold again if any cluster vanished in re-assignment (safe no-op otherwise)
    seg_out = windows_to_segments(
        windows, win_labels, vad_probs, vad_thr,
        use_weighted_vote=cfg.get("weighted_vote", True),
        min_on_sec=cfg.get("min_on", 0.2),
        min_off_sec=cfg.get("min_off", 0.3),
    )
    metrics = evaluate_segments(ref_segs, seg_out)
    return metrics, seg_out, centroids


def score_transcript_join(
    transcript_path: Path,
    hyp_segs: list[tuple[float, float, str]],
    centroids: dict[int, np.ndarray],
    tseg_embs: np.ndarray | None,
    mapping: dict[str, str],
    start_s: float = 0.0,
    end_s: float | None = None,
) -> dict:
    t_segs = json.loads(transcript_path.read_text(encoding="utf-8"))
    if end_s is not None:
        t_segs = [
            {**x, "start": x["start"] - start_s, "end": x["end"] - start_s}
            for x in t_segs
            if x["end"] > start_s and x["start"] < end_s
        ]
    # 1. Overlap join
    ov_correct = 0
    for item in t_segs:
        ts, te = float(item["start"]), float(item["end"])
        tm = 0.5 * (ts + te)
        ov_by = defaultdict(float)
        for hs, he, hspk in hyp_segs:
            ov = interval_overlap(ts, te, hs, he)
            if ov > 0:
                ov_by[hspk] += ov
        if ov_by:
            pred = max(ov_by.items(), key=lambda p: p[1])[0]
        elif hyp_segs:
            pred = min(hyp_segs, key=lambda h: min(abs(tm - h[0]), abs(tm - h[1])))[2]
        else:
            pred = "UNKNOWN"
        if mapping.get(pred) == item["speaker"]:
            ov_correct += 1

    # 2. Direct segment-embedding join
    emb_correct = None
    if tseg_embs is not None and len(tseg_embs) == len(t_segs) and centroids:
        cids = sorted(centroids.keys())
        C = np.vstack([centroids[c] for c in cids])
        E = normalize_rows(tseg_embs.astype(np.float32))
        preds_idx = np.argmax(E @ C.T, axis=1)
        emb_correct = sum(
            1 for item, pi in zip(t_segs, preds_idx)
            if mapping.get(f"SPK_{cids[int(pi)]}") == item["speaker"]
        )

    n = max(len(t_segs), 1)
    return {
        "n_turns": len(t_segs),
        "overlap_join_correct": ov_correct,
        "overlap_join_pct": round(100.0 * ov_correct / n, 1),
        "embed_join_correct": emb_correct,
        "embed_join_pct": round(100.0 * emb_correct / n, 1) if emb_correct is not None else None,
    }


def cmd_vad_report(tags: list[str]) -> None:
    specs = get_dataset_specs()
    print("=== VAD Comparison (Recall% / Miss% / FA_vs_speech%) ===")
    for tag in tags:
        matches = sorted(CACHE_DIR.glob(f"{tag}__*.npz"))
        if not matches:
            continue
        d = np.load(matches[0], allow_pickle=True)
        sp = specs[tag]
        ref = load_rttm_segments(sp["rttm"], sp.get("start_s", 0.0), sp.get("end_s"))
        print(f"\n[{tag}]")
        for key in ("py_sp_raw", "py_sp_agc", "sil_raw", "sil_agc"):
            arr = d[key]
            row = []
            for thr in (0.25, 0.35, 0.45, 0.55):
                m = vad_speech_recall_and_fa(ref, arr, thr)
                row.append(f"t={thr}:R{m['recall_pct']}/M{m['miss_pct']}/F{m['fa_vs_speech_pct']}")
            print(f"  {key:10s}: " + " | ".join(row))


def cmd_sweep(tags: list[str]) -> None:
    specs = get_dataset_specs()
    caches = {}
    refs = {}
    for tag in tags:
        matches = sorted(CACHE_DIR.glob(f"{tag}__*.npz"))
        if not matches:
            raise FileNotFoundError(f"No cache for {tag}")
        caches[tag] = matches[0]
        sp = specs[tag]
        refs[tag] = load_rttm_segments(sp["rttm"], sp.get("start_s", 0.0), sp.get("end_s"))

    configs = []
    for emb in ("campplus", "titanet"):
        # AHC threshold sweep + fold + merge
        for thr in (0.45, 0.50, 0.55, 0.60, 0.65, 0.70):
            for merge_cos in (0.0, 0.60):
                configs.append({
                    "name": f"{emb}|ahc_t{thr}_m{merge_cos}",
                    "emb": emb, "method": "ahc", "thr": thr,
                    "fold_min_sec": 3.0, "fold_min_share": 0.04,
                    "merge_cos": merge_cos, "switch_pen": 0.06,
                })
        # Spectral eigengap fixed-p
        for p_frac in (0.10, 0.15, 0.20):
            for merge_cos in (0.0, 0.55, 0.62):
                configs.append({
                    "name": f"{emb}|spec_p{p_frac}_m{merge_cos}",
                    "emb": emb, "method": "spectral", "p_frac": p_frac,
                    "fold_min_sec": 3.0, "fold_min_share": 0.04,
                    "merge_cos": merge_cos, "switch_pen": 0.06,
                })
        # Auto-tuning NME-SC
        for merge_cos in (0.0, 0.55, 0.62):
            configs.append({
                "name": f"{emb}|nmesc_m{merge_cos}",
                "emb": emb, "method": "nme_sc",
                "fold_min_sec": 3.0, "fold_min_share": 0.04,
                "merge_cos": merge_cos, "switch_pen": 0.06, "binarize": True,
            })
        # Silhouette AHC
        for merge_cos in (0.0, 0.55):
            configs.append({
                "name": f"{emb}|ahcsil_m{merge_cos}",
                "emb": emb, "method": "ahc_sil",
                "fold_min_sec": 3.0, "fold_min_share": 0.04,
                "merge_cos": merge_cos, "switch_pen": 0.06,
            })

    summary = []
    for cfg in configs:
        ders = []
        per_file = {}
        spk_errs = []
        for tag in tags:
            m, _, _ = run_config_on_cache(caches[tag], refs[tag], cfg)
            ders.append(m["der_pct"])
            spk_errs.append(abs(m["hyp_speakers"] - m["ref_speakers"]))
            per_file[tag] = f"{m['der_pct']:.1f}({m['hyp_speakers']}/{m['ref_speakers']})"
        mean_der = float(np.mean(ders))
        max_der = float(np.max(ders))
        mean_spk_err = float(np.mean(spk_errs))
        summary.append((mean_der, max_der, mean_spk_err, cfg["name"], per_file, cfg))

    summary.sort(key=lambda x: (x[0], x[2]))
    print(f"\n=== TOP 15 CONFIGS (avg DER across {len(tags)} tune files) ===")
    for mean_der, max_der, spk_err, name, pf, _ in summary[:15]:
        pf_str = "  ".join(f"{k}:{v}" for k, v in pf.items())
        print(f"avg={mean_der:5.2f}% max={max_der:5.2f}% spk_err={spk_err:.2f} | {name:28s} | {pf_str}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["vad", "sweep"])
    ap.add_argument("--tags", nargs="+", required=True)
    args = ap.parse_args()
    if args.cmd == "vad":
        cmd_vad_report(args.tags)
    elif args.cmd == "sweep":
        cmd_sweep(args.tags)


if __name__ == "__main__":
    main()
