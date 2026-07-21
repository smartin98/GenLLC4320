from glob import glob
import numpy as np
import matplotlib.pyplot as plt

import numpy as np
from typing import Literal


def _integral3d(x: np.ndarray) -> np.ndarray:
    """Cumulative sum along all three axes → integral image."""
    return x.cumsum(axis=0).cumsum(axis=1).cumsum(axis=2)


def _patch_means(integral: np.ndarray, T: int, H: int, W: int) -> np.ndarray:
    """
    Exact mean over every valid (T,H,W) patch using the integral image.
    Returns shape (n_t-T+1, nh-H+1, nw-W+1).
    """
    # Pad a zero-plane on each axis so we can index [t-1] without special cases
    p = np.pad(integral, ((1, 0), (1, 0), (1, 0)), mode="constant")
    t2, h2, w2 = integral.shape
    nt_s = t2 - T + 1
    nh_s = h2 - H + 1
    nw_s = w2 - W + 1

    # Inclusion-exclusion on the padded array
    t0, h0, w0 = np.arange(nt_s), np.arange(nh_s), np.arange(nw_s)
    ta, ha, wa = t0[:, None, None], h0[None, :, None], w0[None, None, :]
    tb, hb, wb = ta + T, ha + H, wa + W  # exclusive end → inclusive index in p

    sums = (
        p[tb, hb, wb]
      - p[ta, hb, wb]
      - p[tb, ha, wb]
      - p[tb, hb, wa]
      + p[ta, ha, wb]
      + p[ta, hb, wa]
      + p[tb, ha, wa]
      - p[ta, ha, wa]
    )
    return sums / (T * H * W)


def extract_best_windows(
    mask: np.ndarray,
    patch_size: tuple[int, int, int],
    M: int,
    overlap_mode: Literal["min_stride", "max_overlap", "nms"] = "max_overlap",
    max_overlap_frac: float = 0.5,
    min_time_gap: int = 0,
    min_var_coverage: dict[int, float] | None = None,
) -> list[tuple[int, int, int]]:
    T, H, W = patch_size
    n_t, n_var, h_full, w_full = mask.shape

    nt_s = n_t - T + 1
    nh_s = h_full - H + 1
    nw_s = w_full - W + 1

    if nt_s <= 0 or nh_s <= 0 or nw_s <= 0:
        raise ValueError(f"patch_size {patch_size} exceeds mask dims ({n_t}, {h_full}, {w_full})")

    # ── 1. Score map: exact mean over all vars ────────────────────────────────
    avg = mask.mean(axis=1).astype(np.float32)  # (n_t, h_full, w_full)
    scores = _patch_means(_integral3d(avg), T, H, W)

    # ── 2. Per-variable coverage maps: exact ─────────────────────────────────
    var_coverage = {}
    if min_var_coverage:
        for var_idx, threshold in min_var_coverage.items():
            v = mask[:, var_idx, :, :].astype(np.float32)
            var_coverage[var_idx] = (_patch_means(_integral3d(v), T, H, W), threshold)

    # ── 3. Sort descending ────────────────────────────────────────────────────
    flat_order = np.argsort(scores.ravel())[::-1]
    coords = np.stack(np.unravel_index(flat_order, scores.shape), axis=1)

    # ── 4. Greedy selection ───────────────────────────────────────────────────
    patch_vol = T * H * W
    selected = []
    sel_arr = np.empty((M, 3), dtype=np.int32)

    for t, h, w in coords:
        if len(selected) >= M:
            break

        # Per-variable threshold — exact now, so this is trustworthy
        if var_coverage:
            if any(cov_map[t, h, w] < thresh for cov_map, thresh in var_coverage.values()):
                continue

        if selected:
            s = sel_arr[:len(selected)]

            if min_time_gap > 0:
                t_inter = np.maximum(0, np.minimum(t + T, s[:, 0] + T) - np.maximum(t, s[:, 0]))
                if np.any(t_inter > max(0, T - min_time_gap)):
                    continue

            dt = np.maximum(0, np.minimum(t + T, s[:, 0] + T) - np.maximum(t, s[:, 0]))
            dh = np.maximum(0, np.minimum(h + H, s[:, 1] + H) - np.maximum(h, s[:, 1]))
            dw = np.maximum(0, np.minimum(w + W, s[:, 2] + W) - np.maximum(w, s[:, 2]))
            inter = dt * dh * dw

            if overlap_mode == "min_stride":
                if np.any(inter > 0):
                    continue
            elif overlap_mode == "max_overlap":
                if np.any(inter / patch_vol > max_overlap_frac):
                    continue
            elif overlap_mode == "nms":
                if np.any(inter / (2 * patch_vol - inter) > max_overlap_frac):
                    continue

        sel_arr[len(selected)] = (t, h, w)
        selected.append((int(t), int(h), int(w)))

    return selected


ring_path = True

if ring_path:
    mask_files = sorted(glob('input_data/obs_coverage/ringpath_i10_j10_H700_W700_T20/mask_*.npy'))
    obs_frac = np.zeros((len(mask_files) * 20, 2, 700, 700))
else:
    mask_files = sorted(glob('input_data/obs_coverage/i1050_j740_H740_W740_T20/mask_*.npy'))
    obs_frac = np.zeros((len(mask_files) * 20, 2, 740, 740))

for i in range(len(mask_files)):
    obs_frac[20*i:20*(i+1),] = np.load(mask_files[i])[:,:2,]

time = np.array([np.datetime64('2024-01-01T06:00:00.000000000') + np.timedelta64(12 * t, 'h') for t in range(obs_frac.shape[0])])

n = 720
chunk = n // 4

M = 96

windows = [
    extract_best_windows(
        obs_frac[i*chunk:(i+1)*chunk],
        patch_size=[5, 256, 256],
        M=M,
        min_time_gap=1,
        min_var_coverage={0: 0.15, 1: 0.3},
        max_overlap_frac=0.25,
    )
    for i in range(4)
]

t0, j0, i0 = zip(*[
    (t + i*chunk, h, w)
    for i, wins in enumerate(windows)
    for t, h, w in wins
])

t0, i0, j0 = list(t0), list(i0), list(j0)

t0, i0, j0 = zip(*sorted(zip(t0, i0, j0)))
t0, i0, j0 = list(t0), list(i0), list(j0)

selected_dates = time[t0]

if ring_path:
    np.save('input_data/single_patch_ring_path_selected_dates.npy', np.array(selected_dates))
    np.save('input_data/single_patch_ring_path_selected_i0.npy', np.array(i0))
    np.save('input_data/single_patch_ring_path_selected_j0.npy', np.array(j0))
else:
    np.save('input_data/single_patch_arc_selected_dates.npy', np.array(selected_dates))
    np.save('input_data/single_patch_arc_selected_i0.npy', np.array(i0))
    np.save('input_data/single_patch_arc_selected_j0.npy', np.array(j0))
