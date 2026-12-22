"""Adaptive guitar fretboard detection, 12-TET fret grid geometry, and Optical Flow tracking."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


def twelve_tet_ratio(fret: float, ref_fret: int = 12) -> float:
    """Normalized physical distance along scale length from nut (0) to ref_fret (1.0)."""
    if fret <= 0:
        return 0.0
    d_ref = 1.0 - (2.0 ** (-ref_fret / 12.0))
    d_n = 1.0 - (2.0 ** (-fret / 12.0))
    return float(d_n / max(1e-6, d_ref))


def build_grid_from_quad(
    quad: List[List[float]],
    ref_fret: int = 12,
    max_frets: int = 20,
) -> Dict[str, Any]:
    """Given 4 corners [nut_lowE, ref_lowE, ref_highE, nut_highE], compute fret & string polylines + Homography."""
    dst = np.array(quad, dtype=np.float32)
    # Canonical normalized fretboard coordinates:
    # u in [0.0 (nut), 1.0 (ref_fret)] -> extends up to max_frets
    # v in [0.0 (string 6 / Low E top edge), 1.0 (string 1 / High E bottom edge)]
    src = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32)
    H_norm_to_img = cv2.getPerspectiveTransform(src, dst)
    H_img_to_norm = cv2.getPerspectiveTransform(dst, src)

    fret_lines: List[List[List[float]]] = []
    for f in range(0, max_frets + 1):
        u = twelve_tet_ratio(float(f), ref_fret=ref_fret)
        pts = np.array([[[u, 0.0], [u, 1.0]]], dtype=np.float32)
        mapped = cv2.perspectiveTransform(pts, H_norm_to_img)[0]
        fret_lines.append([[round(float(mapped[0][0]), 1), round(float(mapped[0][1]), 1)],
                           [round(float(mapped[1][0]), 1), round(float(mapped[1][1]), 1)]])

    max_u = twelve_tet_ratio(float(max_frets), ref_fret=ref_fret)
    string_lines: List[List[List[float]]] = []
    # Keep string 6 at v=0, string 1 at v=1
    for s in range(6, 0, -1):
        v = (6 - s) / 5.0
        pts = np.array([[[0.0, v], [max_u, v]]], dtype=np.float32)
        mapped = cv2.perspectiveTransform(pts, H_norm_to_img)[0]
        string_lines.append([[round(float(mapped[0][0]), 1), round(float(mapped[0][1]), 1)],
                             [round(float(mapped[1][0]), 1), round(float(mapped[1][1]), 1)]])

    return {
        "H_norm_to_img": H_norm_to_img,
        "H_img_to_norm": H_img_to_norm,
        "fret_lines": fret_lines,
        "string_lines": string_lines,
    }


def project_point_to_fretboard(
    pt_xy: Tuple[float, float],
    H_img_to_norm: np.ndarray,
    ref_fret: int = 12,
    is_partial: bool = False,
    partial_fret_slots: int = 9,
) -> Optional[Tuple[float, float]]:
    """Map an image pixel coordinate (x, y) into (string_num [1..6], fret_num [0..24])."""
    pts = np.array([[[float(pt_xy[0]), float(pt_xy[1])]]], dtype=np.float32)
    uv = cv2.perspectiveTransform(pts, H_img_to_norm)[0][0]
    u, v = float(uv[0]), float(uv[1])

    if v < -0.35 or v > 1.35 or u < -0.15 or u > 1.75:
        return None

    v_clamped = min(1.0, max(0.0, v))
    # v=0 -> string 6, v=1 -> string 1
    string_f = 6.0 - v_clamped * 5.0

    if is_partial:
        # Relative slot index across visible crop (0 .. partial_fret_slots)
        fret_f = max(0.0, u * float(partial_fret_slots))
        return string_f, fret_f

    # Inverse 12-TET: u * d_ref = 1 - 2^(-f/12) => f = -12 * log2(1 - u * d_ref)
    d_ref = 1.0 - (2.0 ** (-ref_fret / 12.0))
    d = min(0.92, max(0.0, u * d_ref))
    fret_f = -12.0 * np.log2(max(1e-4, 1.0 - d))
    return string_f, float(fret_f)


def _transform_points(pts: List[List[float]], M: np.ndarray) -> List[List[float]]:
    arr = np.array([pts], dtype=np.float32)
    out = cv2.transform(arr, M)[0]
    return [[float(p[0]), float(p[1])] for p in out]


def _fret_profile(strip: np.ndarray) -> np.ndarray:
    f32 = strip.astype(np.float32)
    bg = cv2.GaussianBlur(f32, (31, 5), 0)
    hp = np.clip(f32 - bg, 0.0, None)
    med = np.median(hp, axis=0).astype(np.float32).reshape(1, -1)
    return cv2.GaussianBlur(med, (5, 1), 0).ravel()


def _find_neck_strip(
    gray: np.ndarray,
    hand_hint_ys: Optional[List[float]] = None,
    hand_hint_pts: Optional[List[Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Locate the tight parallel guitar string bundle and rotate it horizontal."""
    h, w = gray.shape[:2]
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 40, 130)
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180.0,
        threshold=40,
        minLineLength=max(32, int(w * 0.12)),
        maxLineGap=22,
    )
    if lines is None or len(lines) == 0:
        return None

    x_mid = 0.5 * w
    segs: List[Dict[str, float]] = []
    for ln in np.asarray(lines).reshape(-1, 4):
        x1, y1, x2, y2 = [float(v) for v in ln]
        if x2 < x1:
            x1, y1, x2, y2 = x2, y2, x1, y1
        dx = x2 - x1
        dy = y2 - y1
        length = float(np.hypot(dx, dy))
        ang = float(np.degrees(np.arctan2(dy, max(1e-6, dx))))
        if abs(ang) <= 40.0 and length >= w * 0.12:
            y_mid = y1 + (dy / max(1.0, dx)) * (x_mid - x1)
            segs.append({
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "len": length, "ang": ang, "y_mid": y_mid,
            })

    if len(segs) < 3:
        return None

    best_cand: Optional[Dict[str, Any]] = None
    best_score = -1.0
    seen_keys: set[Tuple[int, int]] = set()
    gap_thresh = h * 0.11

    for ref in segs:
        parallel = [s for s in segs if abs(s["ang"] - ref["ang"]) <= 2.4]
        if len(parallel) < 3:
            continue
        parallel.sort(key=lambda s: s["y_mid"])

        # Split into 1D gap-connected vertical clusters
        clusters: List[List[Dict[str, float]]] = [[parallel[0]]]
        for seg in parallel[1:]:
            if seg["y_mid"] - clusters[-1][-1]["y_mid"] > gap_thresh:
                clusters.append([seg])
            else:
                clusters[-1].append(seg)

        for cl in clusters:
            if len(cl) < 3:
                continue
            lens = np.array([c["len"] for c in cl], dtype=np.float32)
            angs = np.array([c["ang"] for c in cl], dtype=np.float32)
            mean_ang = float(np.sum(lens * angs) / max(1e-6, float(np.sum(lens))))
            std_ang = float(np.std(angs))
            mean_ymid = float(np.mean([c["y_mid"] for c in cl]))

            key = (int(round(mean_ang * 2.0)), int(round(mean_ymid / 12.0)))
            if key in seen_keys:
                continue
            seen_keys.add(key)

            M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), mean_ang, 1.0)
            M_inv = cv2.invertAffineTransform(M)
            ep_pts: List[List[float]] = []
            for c in cl:
                ep_pts.append([c["x1"], c["y1"]])
                ep_pts.append([c["x2"], c["y2"]])
            rot_ep = _transform_points(ep_pts, M)

            rys: List[float] = []
            rx_mins: List[float] = []
            rx_maxs: List[float] = []
            for i in range(0, len(rot_ep), 2):
                p1, p2 = rot_ep[i], rot_ep[i + 1]
                rys.extend([p1[1], p2[1]])
                rx_mins.append(min(p1[0], p2[0]))
                rx_maxs.append(max(p1[0], p2[0]))

            y_top = float(np.clip(np.percentile(rys, 4), 0.0, h - 1.0))
            y_bot = float(np.clip(np.percentile(rys, 96), y_top + 1.0, float(h)))
            span_y = y_bot - y_top
            x_left = float(np.clip(np.percentile(rx_mins, 10), 0.0, w - 1.0))
            x_right = float(np.clip(np.percentile(rx_maxs, 90), x_left + 1.0, float(w)))
            span_x = x_right - x_left

            if span_x < w * 0.28 or span_y < h * 0.045:
                continue
            if not (span_y <= h * 0.28 or (span_y <= h * 0.52 and span_x >= w * 0.86)):
                continue

            rot_gray = cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            sy0 = max(0, int(y_top) + 2)
            sy1 = min(h, int(y_bot) - 2)
            if sy1 - sy0 < 8:
                sy0 = max(0, int(y_top))
                sy1 = min(h, int(y_bot))
            if sy1 - sy0 < 4:
                continue

            strip = rot_gray[sy0:sy1, :]
            prof = _fret_profile(strip)
            sx0 = max(0, int(x_left))
            sx1 = min(w, int(x_right))
            prof_slice = prof[sx0:sx1]
            if len(prof_slice) < 10:
                continue

            base_score = (len(cl) * float(np.sum(lens))) / (0.35 + std_ang)
            hp_energy = float(np.percentile(prof_slice, 90))
            score = base_score * (1.0 + 0.25 * min(12.0, hp_energy))

            dy_hand: Optional[float] = None
            if hand_hint_pts:
                # Support either nested per-hand groups [[(x, y), ...], ...] or flat [(x, y), ...]
                first_item = hand_hint_pts[0]
                if isinstance(first_item, (list, tuple)) and len(first_item) > 0 and isinstance(first_item[0], (list, tuple)):
                    groups = hand_hint_pts
                else:
                    groups = [hand_hint_pts]
                dists: List[float] = []
                for grp in groups:
                    if not grp:
                        continue
                    pts_list = [[float(p[0]), float(p[1])] for p in grp]
                    rot_pts = _transform_points(pts_list, M)
                    hand_ry = float(np.median([rp[1] for rp in rot_pts]))
                    dists.append(max(0.0, y_top - hand_ry, hand_ry - y_bot))
                if dists:
                    dy_hand = min(dists)
            elif hand_hint_ys:
                hand_y_med = float(np.median(hand_hint_ys))
                hand_ry = _transform_points([[w * 0.5, hand_y_med]], M)[0][1]
                dy_hand = max(0.0, y_top - hand_ry, hand_ry - y_bot)

            if dy_hand is not None:
                if dy_hand <= h * 0.08:
                    score *= 3.5
                elif dy_hand <= h * 0.16:
                    score *= 1.4
                else:
                    score *= 0.15

            if score > best_score:
                best_score = score
                best_cand = {
                    "M": M,
                    "M_inv": M_inv,
                    "rot_gray": rot_gray,
                    "strip": strip,
                    "prof": prof,
                    "y_top": y_top,
                    "y_bot": y_bot,
                    "x_left": x_left,
                    "x_right": x_right,
                    "span_x": span_x,
                    "span_y": span_y,
                }

    return best_cand


def detect_fretboard_frame(
    frame_bgr: np.ndarray,
    hand_hint_ys: Optional[List[float]] = None,
    force_nut_on_right: Optional[bool] = None,
    hand_hint_pts: Optional[List[Any]] = None,
) -> Dict[str, Any]:
    """Detect fretboard neck quad & classify visibility as 'full', 'partial', or 'none'."""
    h, w = frame_bgr.shape[:2]
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    cand = _find_neck_strip(gray, hand_hint_ys=hand_hint_ys, hand_hint_pts=hand_hint_pts)
    if cand is None:
        return {"visibility": "none", "partial_12tet": False, "quad": None, "fretwire_ratios": [], "nut_on_right": False}

    M_inv = cand["M_inv"]
    strip = cand["strip"]
    prof = cand["prof"]
    y_top = cand["y_top"]
    y_bot = cand["y_bot"]
    x_left = cand["x_left"]
    x_right = cand["x_right"]
    span_x = cand["span_x"]
    span_y = cand["span_y"]

    # Detect fretwire peaks inside tight neck strip
    col_med = np.median(strip, axis=0)
    search_x0 = max(6, int(x_left - 25))
    search_x1 = min(w - 6, int(x_right + 25))
    if search_x1 - search_x0 < 20:
        return {"visibility": "none", "partial_12tet": False, "quad": None, "fretwire_ratios": [], "nut_on_right": False}

    interior = prof[max(0, int(x_left)) : min(w, int(x_right))]
    thresh = max(2.0, float(np.percentile(interior, 65)) * 1.12) if len(interior) else 2.0
    min_sep = max(10, int(w * 0.009))

    raw_peaks: List[int] = []
    for px in range(search_x0 + 1, search_x1 - 1):
        if prof[px] < thresh or prof[px] < prof[px - 1] or prof[px] < prof[px + 1]:
            continue
        # Reject bright background/slotted-headstock openings where BOTH neighbors are bright
        left_bg = float(np.median(col_med[max(0, px - 16) : max(1, px - 4)]))
        right_bg = float(np.median(col_med[min(w - 1, px + 4) : min(w, px + 16)]))
        if min(left_bg, right_bg) > 148.0:
            continue
        if not raw_peaks or (px - raw_peaks[-1]) >= min_sep:
            raw_peaks.append(px)
        elif prof[px] > prof[raw_peaks[-1]]:
            raw_peaks[-1] = px

    if len(raw_peaks) < 3:
        return {"visibility": "none", "partial_12tet": False, "quad": None, "fretwire_ratios": [], "nut_on_right": False}

    touches_left = x_left <= w * 0.035
    touches_right = x_right >= w * 0.965
    both_edges = (touches_left and touches_right) or (
        x_left <= w * 0.03 and span_x > w * 0.88 and span_y > h * 0.30
    )

    if both_edges:
        raw_gaps = [float(raw_peaks[k] - raw_peaks[k - 1]) for k in range(1, len(raw_peaks))]
        mid_rg = max(1, len(raw_gaps) // 2)
        rg_L = float(np.median(raw_gaps[:mid_rg])) if raw_gaps else 1.0
        rg_R = float(np.median(raw_gaps[mid_rg:])) if raw_gaps else 1.0
        taper_ratio = rg_R / max(1.0, rg_L)
        if len(raw_peaks) < 4 or (0.91 <= taper_ratio <= 1.10):
            rot_quad = [[0.0, y_top], [float(w), y_top], [float(w), y_bot], [0.0, y_bot]]
            quad = _transform_points(rot_quad, M_inv)
            ratios = [round((fx - x_left) / max(1.0, span_x), 3) for fx in raw_peaks]
            return {"visibility": "partial", "partial_12tet": False, "quad": quad, "fretwire_ratios": ratios, "nut_on_right": False}

    # Split into contiguous fretwire chains (allow wider gaps for zoomed headless crops)
    chains: List[List[int]] = [[raw_peaks[0]]]
    max_chain_gap = w * 0.22 if both_edges else (w * 0.16 if span_x > w * 0.80 else w * 0.11)
    for px in raw_peaks[1:]:
        if (px - chains[-1][-1]) > max_chain_gap:
            chains.append([px])
        else:
            chains[-1].append(px)
    chain = max(chains, key=len)
    if len(chain) < 4:
        return {"visibility": "none", "partial_12tet": False, "quad": None, "fretwire_ratios": [], "nut_on_right": False}

    # Vote nut_on_right from fret spacing gradient (nut side has wider fret gaps)
    gaps = [float(chain[k] - chain[k - 1]) for k in range(1, len(chain))]
    norm_gaps = list(gaps)
    for k, g in enumerate(gaps):
        nb = gaps[k - 1] if k > 0 else gaps[k + 1]
        if 1.72 <= (g / max(1.0, nb)) <= 2.45:
            norm_gaps[k] = 0.5 * g

    mid_g = max(1, len(norm_gaps) // 2)
    med_L = float(np.median(norm_gaps[:mid_g]))
    med_R = float(np.median(norm_gaps[mid_g:]))

    if force_nut_on_right is not None:
        nut_on_right = bool(force_nut_on_right)
    elif med_R > med_L * 1.08:
        nut_on_right = True
    elif med_L > med_R * 1.08:
        nut_on_right = False
    else:
        # Secondary cue: check wider dark wood / soundhole region on left vs right of chain
        rot_gray = cand["rot_gray"]
        y0_i, y1_i = max(0, int(y_top)), min(h, int(y_bot))
        l_x0, l_x1 = max(0, chain[0] - int(w * 0.12)), max(0, chain[0] - 8)
        r_x0, r_x1 = min(w, chain[-1] + 8), min(w, chain[-1] + int(w * 0.12))
        l_dark = float(np.mean(rot_gray[y0_i:y1_i, l_x0:l_x1] < 55)) if l_x1 > l_x0 else 0.0
        r_dark = float(np.mean(rot_gray[y0_i:y1_i, r_x0:r_x1] < 55)) if r_x1 > r_x0 else 0.0
        nut_on_right = l_dark > r_dark + 0.12

    nut_cutoff = (
        both_edges
        or (nut_on_right and (x_right >= w * 0.965 or chain[-1] >= w * 0.945))
        or ((not nut_on_right) and (x_left <= w * 0.035 or chain[0] <= w * 0.055))
    )

    ordered = list(reversed(chain)) if nut_on_right else list(chain)
    dir_sign = -1.0 if nut_on_right else 1.0

    # Trim an isolated leading headstock tuning-roller peak only when nut is inside the frame
    if not nut_cutoff and len(ordered) >= 5:
        g01 = abs(ordered[1] - ordered[0])
        g12 = max(1.0, float(abs(ordered[2] - ordered[1])))
        if g01 > 1.34 * g12 or g01 < 0.72 * g12:
            ordered = ordered[1:]

    # Assign occlusion-aware fret indices along the ordered chain (relative virtual nut k=0 if nut_cutoff)
    fret_pairs: List[Tuple[int, float]] = [(0, float(ordered[0]))]
    expected_gap = max(8.0, float(abs(ordered[1] - ordered[0])))
    cur_fret = 0
    for k in range(1, len(ordered)):
        g = float(abs(ordered[k] - ordered[k - 1]))
        step_frets = max(1, min(3, int(round(g / max(8.0, expected_gap)))))
        cur_fret += step_frets
        fret_pairs.append((cur_fret, float(ordered[k])))
        expected_gap = (g / step_frets) / 1.059463

    # Fit 12-TET linear-in-ratio model (exact relative grid even for headless cutoffs by exponential invariance)
    fit_pairs = [(f, x) for f, x in fret_pairs if f <= 14]
    if len(fit_pairs) >= 5 and cur_fret >= 7:
        rs = np.array([twelve_tet_ratio(float(f), 12) for f, _x in fit_pairs], dtype=np.float64)
        xs = np.array([x for _f, x in fit_pairs], dtype=np.float64)
        slope, intercept = np.polyfit(rs, xs, 1)
        nut_x_rot = float(intercept)
        ref12_x_rot = float(intercept + slope)
    else:
        nut_x_rot = float(ordered[0])
        span_obs = float(abs(ordered[-1] - ordered[0]))
        est_span12 = max(w * 0.25, span_obs / max(0.35, twelve_tet_ratio(float(cur_fret), 12)))
        ref12_x_rot = nut_x_rot + dir_sign * est_span12

    rot_quad = [
        [nut_x_rot, y_top],
        [ref12_x_rot, y_top],
        [ref12_x_rot, y_bot],
        [nut_x_rot, y_bot],
    ]
    quad = _transform_points(rot_quad, M_inv)
    denom = ref12_x_rot - nut_x_rot
    if abs(denom) < 1.0:
        denom = dir_sign
    ratios = [round((float(fx) - nut_x_rot) / denom, 3) for fx in ordered]
    return {
        "visibility": "partial" if nut_cutoff else "full",
        "partial_12tet": bool(nut_cutoff),
        "quad": quad,
        "fretwire_ratios": ratios,
        "nut_on_right": nut_on_right,
    }


class FretboardTracker:
    """Tracks the fretboard quad across shots using Optical Flow + per-shot consensus re-detection."""

    def __init__(
        self,
        manual_quad: Optional[List[List[float]]] = None,
        ref_fret: int = 12,
    ) -> None:
        self.manual_quad = manual_quad
        self.ref_fret = ref_fret
        self.active_quad: Optional[List[List[float]]] = manual_quad
        self.visibility: str = "full" if manual_quad is not None else "none"
        self.partial_12tet: bool = False
        self.shot_id: int = 0
        self.prev_gray: Optional[np.ndarray] = None
        self.prev_small_gray: Optional[np.ndarray] = None
        self.prev_pts: Optional[np.ndarray] = None
        self.prev_hist: Optional[np.ndarray] = None
        self.locked_nut_on_right: Optional[bool] = None
        self.baseline_edge_energy: Optional[float] = None
        self.consensus_span12: Optional[float] = None
        self.consensus_quad: Optional[List[List[float]]] = None
        self._shot_spans: List[float] = []
        self._shot_votes: List[bool] = []
        self.prev_mean_gray: float = 0.0
        self._frame_idx: int = 0

    @staticmethod
    def _quad_dims(quad: List[List[float]]) -> Tuple[float, float]:
        w0 = float(np.hypot(quad[1][0] - quad[0][0], quad[1][1] - quad[0][1]))
        h0 = float(np.hypot(quad[3][0] - quad[0][0], quad[3][1] - quad[0][1]))
        return w0, h0

    @staticmethod
    def _normalize_span(quad: List[List[float]], target_span12: float) -> List[List[float]]:
        """Preserve nut anchor (corners 0 & 3) and rescale vector to ref12 (1 & 2) to target_span12."""
        p0 = np.array(quad[0], dtype=np.float32)
        p1 = np.array(quad[1], dtype=np.float32)
        p2 = np.array(quad[2], dtype=np.float32)
        p3 = np.array(quad[3], dtype=np.float32)
        v_top = p1 - p0
        v_bot = p2 - p3
        n_top = float(np.linalg.norm(v_top))
        n_bot = float(np.linalg.norm(v_bot))
        if n_top < 1e-3 or n_bot < 1e-3:
            return quad
        new_p1 = p0 + (v_top / n_top) * target_span12
        new_p2 = p3 + (v_bot / n_bot) * target_span12
        return [
            [float(p0[0]), float(p0[1])],
            [float(new_p1[0]), float(new_p1[1])],
            [float(new_p2[0]), float(new_p2[1])],
            [float(p3[0]), float(p3[1])],
        ]

    @staticmethod
    def _quad_edge_energy(gray: np.ndarray, quad: List[List[float]]) -> float:
        mask = np.zeros_like(gray)
        poly = np.array(quad, dtype=np.int32)
        cv2.fillConvexPoly(mask, poly, 255)
        pixels = mask > 0
        if not np.any(pixels):
            return 0.0
        sob_y = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
        return float(np.mean(sob_y[pixels]))

    def _reset_shot_state(self) -> None:
        self.active_quad = None
        self.prev_pts = None
        self.baseline_edge_energy = None
        self.locked_nut_on_right = None
        self.consensus_span12 = None
        self.consensus_quad = None
        self.partial_12tet = False
        self._shot_spans = []
        self._shot_votes = []

    def _record_shot_detection(self, det: Dict[str, Any]) -> None:
        det_quad = det.get("quad")
        if det_quad is None:
            return
        if det["visibility"] == "full" or det.get("partial_12tet", False):
            self._shot_votes.append(bool(det.get("nut_on_right", False)))
            if self.locked_nut_on_right is None and len(self._shot_votes) >= 3:
                self.locked_nut_on_right = sum(1 for v in self._shot_votes if v) > (len(self._shot_votes) / 2.0)
            w_d, _ = self._quad_dims(det_quad)
            if w_d > 10.0:
                self._shot_spans.append(w_d)
                if self.consensus_span12 is None and len(self._shot_spans) >= 3:
                    self.consensus_span12 = float(np.percentile(self._shot_spans, 65))

    def initialize_consensus(
        self,
        frames_and_hints: List[Tuple[Any, ...]],
    ) -> None:
        """Vote Shot 0 global orientation (nut_on_right) and initialize consensus quad, stopping at first cut."""
        if self.manual_quad is not None or not frames_and_hints:
            return
        dets: List[Dict[str, Any]] = []
        votes: List[bool] = []
        prev_hist: Optional[np.ndarray] = None
        prev_small: Optional[np.ndarray] = None
        prev_mean = 0.0

        for item in frames_and_hints:
            frame_bgr = item[0]
            hints = item[1] if len(item) > 1 else None
            hint_pts = item[2] if len(item) > 2 else None
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            mean_g = float(np.mean(gray))
            if mean_g < 12.0:
                continue

            hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
            cv2.normalize(hist, hist)
            small_g = cv2.resize(gray, (64, 36)).astype(np.float32)

            if prev_hist is not None and prev_small is not None and prev_mean >= 18.0 and mean_g >= 18.0:
                corr = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL))
                spatial_diff = float(np.mean(np.abs((small_g - mean_g) - (prev_small - prev_mean))))
                if corr < 0.48 or spatial_diff > 24.0:
                    # Stop Shot 0 consensus before later camera angles pollute geometry
                    break
            prev_hist = hist
            prev_small = small_g
            prev_mean = mean_g

            det = detect_fretboard_frame(frame_bgr, hand_hint_ys=hints, hand_hint_pts=hint_pts)
            if (det["visibility"] == "full" or det.get("partial_12tet", False)) and det["quad"] is not None:
                dets.append(det)
                votes.append(bool(det.get("nut_on_right", False)))

        if votes:
            right_votes = sum(1 for v in votes if v)
            self.locked_nut_on_right = right_votes > (len(votes) / 2.0)
            matching = [
                d for d in dets if bool(d.get("nut_on_right", False)) == self.locked_nut_on_right
            ]
            if matching:
                matching_quads = [np.array(d["quad"], dtype=np.float32) for d in matching]
                spans = [self._quad_dims(q.tolist())[0] for q in matching_quads]
                self.consensus_span12 = float(np.percentile(spans, 65))
                med_quad = np.median(np.stack(matching_quads, axis=0), axis=0)
                self.consensus_quad = self._normalize_span(
                    [[float(p[0]), float(p[1])] for p in med_quad],
                    self.consensus_span12,
                )
                self.active_quad = [list(pt) for pt in self.consensus_quad]
                partial_votes = sum(1 for d in matching if d.get("partial_12tet", False))
                self.partial_12tet = partial_votes > (len(matching) / 2.0)
                self.visibility = "partial" if self.partial_12tet else "full"

    def update(
        self,
        frame_bgr: np.ndarray,
        hand_hint_ys: Optional[List[float]] = None,
        hand_hint_pts: Optional[List[Any]] = None,
    ) -> Dict[str, Any]:
        self._frame_idx += 1
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        mean_g = float(np.mean(gray))
        small_g = cv2.resize(gray, (64, 36)).astype(np.float32)
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist)

        is_cut = False
        if (
            self.prev_hist is not None
            and self.prev_small_gray is not None
            and self.prev_mean_gray >= 18.0
            and mean_g >= 18.0
        ):
            corr = float(cv2.compareHist(self.prev_hist, hist, cv2.HISTCMP_CORREL))
            spatial_diff = float(np.mean(np.abs((small_g - mean_g) - (self.prev_small_gray - self.prev_mean_gray))))
            if corr < 0.48 or spatial_diff > 24.0:
                is_cut = True
        self.prev_hist = hist
        self.prev_small_gray = small_g
        self.prev_mean_gray = mean_g

        if mean_g < 12.0 and self.manual_quad is None:
            self.prev_gray = gray
            return {
                "visibility": "none",
                "partial_12tet": False,
                "shot_id": self.shot_id,
                "is_cut": False,
                "quad": None,
                "grid": None,
            }

        if self.manual_quad is not None and self.active_quad is None:
            self.active_quad = self.manual_quad
            self.visibility = "full"

        if is_cut:
            self.shot_id += 1
            if self.manual_quad is None:
                self._reset_shot_state()

        # Optical flow warp on active quad
        flow_ok = False
        if (
            not is_cut
            and self.active_quad is not None
            and self.prev_gray is not None
            and self.prev_pts is not None
            and len(self.prev_pts) >= 8
        ):
            nxt_pts, status, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, self.prev_pts, None)
            if nxt_pts is not None and status is not None:
                good_old = self.prev_pts[status.flatten() == 1]
                good_new = nxt_pts[status.flatten() == 1]
                if len(good_old) >= 6:
                    H_delta, _ = cv2.findHomography(good_old, good_new, cv2.RANSAC, 4.0)
                    if H_delta is not None:
                        q_arr = np.array([self.active_quad], dtype=np.float32)
                        warped = cv2.perspectiveTransform(q_arr, H_delta)[0]
                        warped_list = [[float(p[0]), float(p[1])] for p in warped]
                        h, w = gray.shape
                        old_w, old_h = self._quad_dims(self.active_quad)
                        new_w, new_h = self._quad_dims(warped_list)
                        if (
                            np.all(np.isfinite(warped))
                            and np.max(np.abs(warped)) < max(w, h) * 1.8
                            and 0.72 * max(1.0, old_w) <= new_w <= 1.35 * max(1.0, old_w)
                            and 0.65 * max(1.0, old_h) <= new_h <= 1.50 * max(1.0, old_h)
                        ):
                            self.active_quad = warped_list
                            flow_ok = True

        if self.manual_quad is None:
            need_redetect = (
                self.active_quad is None
                or is_cut
                or not flow_ok
                or (self._frame_idx % 3 == 0)
            )
            if self.active_quad is None:
                det = detect_fretboard_frame(
                    frame_bgr,
                    hand_hint_ys=hand_hint_ys,
                    force_nut_on_right=self.locked_nut_on_right,
                    hand_hint_pts=hand_hint_pts,
                )
                self.visibility = det["visibility"]
                self.partial_12tet = bool(det.get("partial_12tet", False))
                det_quad = det["quad"]
                if det_quad is not None and (det["visibility"] == "full" or self.partial_12tet):
                    self._record_shot_detection(det)
                    if self.consensus_span12 is not None:
                        det_w, _ = self._quad_dims(det_quad)
                        if abs(det_w - self.consensus_span12) > 0.16 * self.consensus_span12:
                            det_quad = self._normalize_span(det_quad, self.consensus_span12)
                elif det_quad is None and self.consensus_quad is not None and not is_cut and self.shot_id == 0:
                    det_quad = [list(pt) for pt in self.consensus_quad]
                    self.visibility = "partial" if self.partial_12tet else "full"
                self.active_quad = det_quad
            else:
                cur_energy = self._quad_edge_energy(gray, self.active_quad)
                if self.baseline_edge_energy is None and cur_energy > 2.0:
                    self.baseline_edge_energy = cur_energy
                energy_ok = (
                    self.baseline_edge_energy is None
                    or cur_energy >= 0.30 * self.baseline_edge_energy
                )

                if not energy_ok or is_cut:
                    det = detect_fretboard_frame(
                        frame_bgr,
                        hand_hint_ys=hand_hint_ys,
                        force_nut_on_right=self.locked_nut_on_right,
                        hand_hint_pts=hand_hint_pts,
                    )
                    if det["visibility"] == "none":
                        self.visibility = "none"
                        self.partial_12tet = False
                        self.active_quad = None
                    else:
                        self.visibility = det["visibility"]
                        self.partial_12tet = bool(det.get("partial_12tet", False))
                        self._record_shot_detection(det)
                        if det["quad"] is not None:
                            self.active_quad = (
                                self._normalize_span(det["quad"], self.consensus_span12)
                                if ((det["visibility"] == "full" or self.partial_12tet) and self.consensus_span12 is not None)
                                else det["quad"]
                            )
                elif need_redetect:
                    det = detect_fretboard_frame(
                        frame_bgr,
                        hand_hint_ys=hand_hint_ys,
                        force_nut_on_right=self.locked_nut_on_right,
                        hand_hint_pts=hand_hint_pts,
                    )
                    det_p12 = bool(det.get("partial_12tet", False))
                    if det["visibility"] == "partial" and not det_p12:
                        self.visibility = "partial"
                        self.partial_12tet = False
                        if self.prev_gray is None and det["quad"] is not None:
                            self.active_quad = det["quad"]
                    elif (det["visibility"] == "full" or det_p12) and det["quad"] is not None:
                        self.visibility = det["visibility"]
                        self.partial_12tet = det_p12
                        self._record_shot_detection(det)
                        det_quad = det["quad"]
                        det_w, _ = self._quad_dims(det_quad)
                        span_ok = (
                            self.consensus_span12 is None
                            or abs(det_w - self.consensus_span12) <= 0.16 * self.consensus_span12
                        )
                        cur_right = self.active_quad[0][0] > self.active_quad[1][0]
                        det_right = det_quad[0][0] > det_quad[1][0]
                        if cur_right == det_right and span_ok:
                            self.active_quad = [
                                [0.72 * a[0] + 0.28 * b[0], 0.72 * a[1] + 0.28 * b[1]]
                                for a, b in zip(self.active_quad, det_quad)
                            ]

        # Refresh tracking keypoints inside active quad
        self.prev_gray = gray
        if self.active_quad is not None:
            mask = np.zeros_like(gray)
            poly = np.array(self.active_quad, dtype=np.int32)
            cv2.fillConvexPoly(mask, poly, 255)
            self.prev_pts = cv2.goodFeaturesToTrack(gray, maxCorners=40, qualityLevel=0.02, minDistance=8, mask=mask)
            if self.baseline_edge_energy is None:
                e = self._quad_edge_energy(gray, self.active_quad)
                if e > 2.0:
                    self.baseline_edge_energy = e
        else:
            self.prev_pts = None

        grid = None
        if self.active_quad is not None:
            grid = build_grid_from_quad(self.active_quad, ref_fret=self.ref_fret)

        return {
            "visibility": self.visibility,
            "partial_12tet": self.partial_12tet,
            "shot_id": self.shot_id,
            "is_cut": is_cut,
            "quad": self.active_quad,
            "grid": grid,
        }
