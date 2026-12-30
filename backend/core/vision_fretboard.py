"""Adaptive guitar fretboard detection, ±78° Hand-Axis + Neural CLIPSeg fusion,
12-TET projective RANSAC fitting, and 8-state Kalman + Optical Flow tracking.
"""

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
    max_u_end: Optional[float] = None,
) -> Dict[str, Any]:
    """4개 지판 모서리 [nut_lowE, ref_lowE, ref_highE, nut_highE]로부터
    프렛선/현선 폴리라인과 원근 호모그래피(Homography) 행렬을 계산한다.

    Args:
        quad: 정규화 기준 4모서리 픽셀 좌표 (u=0: 상현주, u=1: ref_fret).
        ref_fret: 기준 프렛 번호 (기본 12프렛).
        max_frets: 최대 생성 프렛 번호 (기본 20프렛).
        max_u_end: 실제 지판 목재가 끝나는 정규화 u 좌표 (None이면 기존과 동일하게 max_frets까지 생성).
                   지정되면 픽업이나 사운드홀 위로 격자가 넘어가지 않도록 해당 위치에서 프렛/현 선을 클리핑한다.
    """
    dst = np.array(quad, dtype=np.float32)
    src = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32)
    H_norm_to_img = cv2.getPerspectiveTransform(src, dst)
    H_img_to_norm = cv2.getPerspectiveTransform(dst, src)

    # max_u_end가 주어지면 실제 지판 끝 위치까지만 격자를 제한(클리핑)한다.
    default_max_u = twelve_tet_ratio(float(max_frets), ref_fret=ref_fret)
    u_limit = (
        float(np.clip(max_u_end, 1.0, max(default_max_u, 1.498)))
        if max_u_end is not None
        else default_max_u
    )

    fret_lines: List[List[List[float]]] = []
    # max_u_end가 20F를 초과하는 21~24F 일렉기타 지판도 지원하기 위해 상한 프렛을 24까지 탐색
    upper_f = max(max_frets, 24) if max_u_end is not None else max_frets
    for f in range(0, upper_f + 1):
        u = twelve_tet_ratio(float(f), ref_fret=ref_fret)
        # 지판 끝 경계(u_limit)를 유의미하게 넘어가는 프렛선은 그리지 않는다.
        if max_u_end is not None and u > u_limit + 0.015:
            break
        pts = np.array([[[u, 0.0], [u, 1.0]]], dtype=np.float32)
        mapped = cv2.perspectiveTransform(pts, H_norm_to_img)[0]
        fret_lines.append([[round(float(mapped[0][0]), 1), round(float(mapped[0][1]), 1)],
                           [round(float(mapped[1][0]), 1), round(float(mapped[1][1]), 1)]])

    string_lines: List[List[List[float]]] = []
    for s in range(6, 0, -1):
        v = (6 - s) / 5.0
        pts = np.array([[[0.0, v], [u_limit, v]]], dtype=np.float32)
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
    string_f = 6.0 - v_clamped * 5.0

    if is_partial:
        fret_f = max(0.0, u * float(partial_fret_slots))
        return string_f, fret_f

    d_ref = 1.0 - (2.0 ** (-ref_fret / 12.0))
    d = min(0.92, max(0.0, u * d_ref))
    fret_f = -12.0 * np.log2(max(1e-4, 1.0 - d))
    return string_f, float(fret_f)


def _transform_points(pts: List[List[float]], M: np.ndarray) -> List[List[float]]:
    arr = np.array([pts], dtype=np.float32)
    out = cv2.transform(arr, M)[0]
    return [[float(p[0]), float(p[1])] for p in out]


def _fold_angle_deg(ang: float) -> float:
    """Fold any orientation angle into (-85, +85] degrees."""
    a = ((ang + 90.0) % 180.0) - 90.0
    return float(np.clip(a, -85.0, 85.0))


def _folded_angle_diff(a: float, b: float) -> float:
    d = abs(a - b) % 180.0
    return float(min(d, 180.0 - d))


def _fret_profile(strip: np.ndarray) -> np.ndarray:
    f32 = strip.astype(np.float32)
    bg = cv2.GaussianBlur(f32, (31, 5), 0)
    hp = np.clip(f32 - bg, 0.0, None)
    med = np.median(hp, axis=0).astype(np.float32).reshape(1, -1)
    return cv2.GaussianBlur(med, (5, 1), 0).ravel()


def _refine_strip_y_bounds(
    rot_gray: np.ndarray,
    y_center: float,
    x0: int,
    x1: int,
    min_thick: float,
    max_thick: float,
    default_half_h: float,
) -> Tuple[float, float]:
    """Refine rotated neck top/bottom boundaries via horizontal edge energy |Sobel_y|."""
    h, w = rot_gray.shape[:2]
    sx0 = max(0, min(w - 2, x0))
    sx1 = max(sx0 + 2, min(w, x1))
    win_half = max(min_thick * 0.9, min(max_thick * 0.95, h * 0.14))
    y0 = max(2, int(y_center - win_half))
    y1 = min(h - 2, int(y_center + win_half))
    if y1 - y0 < 12:
        yt = float(np.clip(y_center - default_half_h, 0.0, h - 2.0))
        yb = float(np.clip(y_center + default_half_h, yt + 4.0, float(h)))
        return yt, yb

    roi = rot_gray[y0:y1, sx0:sx1]
    soby = np.abs(cv2.Sobel(roi, cv2.CV_32F, 0, 1, ksize=3))
    row_e = np.mean(soby, axis=1)
    row_e = cv2.GaussianBlur(row_e.reshape(-1, 1), (1, 5), 0).ravel()

    rel_c = int(np.clip(round(y_center - y0), 2, len(row_e) - 3))
    top_search = row_e[max(0, rel_c - int(max_thick * 0.68)) : max(1, rel_c - int(min_thick * 0.30))]
    bot_search = row_e[min(len(row_e) - 1, rel_c + int(min_thick * 0.30)) : min(len(row_e), rel_c + int(max_thick * 0.68))]

    if len(top_search) >= 3 and len(bot_search) >= 3:
        t_off = int(np.argmax(top_search))
        b_off = int(np.argmax(bot_search))
        yt = float(y0 + max(0, rel_c - int(max_thick * 0.68)) + t_off)
        yb = float(y0 + min(len(row_e) - 1, rel_c + int(min_thick * 0.30)) + b_off)
        thick = yb - yt
        if min_thick <= thick <= max_thick:
            return yt, yb

    yt = float(np.clip(y_center - default_half_h, 0.0, h - 2.0))
    yb = float(np.clip(y_center + default_half_h, yt + 4.0, float(h)))
    return yt, yb


def _score_and_build_cand(
    gray: np.ndarray,
    ang_deg: float,
    y_top: float,
    y_bot: float,
    x_left: float,
    x_right: float,
    base_score: float,
    source: str,
    hand_hint_ys: Optional[List[float]] = None,
    hand_hint_pts: Optional[List[Any]] = None,
    fretting_hand_xy: Optional[Tuple[float, float]] = None,
    picking_hand_xy: Optional[Tuple[float, float]] = None,
    neural_prior: Optional[Dict[str, Any]] = None,
    prior_quad: Optional[List[List[float]]] = None,
    M: Optional[np.ndarray] = None,
    rot_gray: Optional[np.ndarray] = None,
) -> Optional[Dict[str, Any]]:
    h, w = gray.shape[:2]
    span_x = x_right - x_left
    span_y = y_bot - y_top
    if span_x < w * 0.16 or span_y < h * 0.028:
        return None
    if not (span_y <= h * 0.28 or (span_y <= h * 0.52 and span_x >= w * 0.84)):
        return None

    if M is None:
        M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), ang_deg, 1.0)
    M_inv = cv2.invertAffineTransform(M)
    if rot_gray is None:
        rot_gray = cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    sy0 = max(0, int(y_top) + 2)
    sy1 = min(h, int(y_bot) - 2)
    if sy1 - sy0 < 8:
        sy0, sy1 = max(0, int(y_top)), min(h, int(y_bot))
    if sy1 - sy0 < 4:
        return None

    strip = rot_gray[sy0:sy1, :]
    prof = _fret_profile(strip)
    sx0 = max(0, int(x_left))
    sx1 = min(w, int(x_right))
    if sx1 - sx0 < 12:
        return None
    prof_slice = prof[sx0:sx1]
    hp_energy = float(np.percentile(prof_slice, 90))
    score = base_score * (1.0 + 0.22 * min(12.0, hp_energy))

    pf_rot: Optional[List[float]] = None
    pp_rot: Optional[List[float]] = None
    axis_ang_deg: Optional[float] = None
    if fretting_hand_xy is not None:
        pf_rot = _transform_points([[float(fretting_hand_xy[0]), float(fretting_hand_xy[1])]], M)[0]
    if picking_hand_xy is not None:
        pp_rot = _transform_points([[float(picking_hand_xy[0]), float(picking_hand_xy[1])]], M)[0]

    # Hand-Axis Gate: when both fretting & picking hands are known, the neck MUST run along their axis!
    if fretting_hand_xy is not None and picking_hand_xy is not None:
        dx_hp = float(fretting_hand_xy[0] - picking_hand_xy[0])
        dy_hp = float(fretting_hand_xy[1] - picking_hand_xy[1])
        if np.hypot(dx_hp, dy_hp) >= w * 0.09:
            axis_ang_deg = _fold_angle_deg(float(np.degrees(np.arctan2(dy_hp, dx_hp))))
            d_ang = _folded_angle_diff(ang_deg, axis_ang_deg)
            if d_ang <= 16.0:
                score *= 3.8
            elif d_ang <= 25.0:
                score *= 0.85
            else:
                score *= 0.02

            assert pf_rot is not None and pp_rot is not None
            dy_f = max(0.0, y_top - pf_rot[1], pf_rot[1] - y_bot)
            dy_p = max(0.0, y_top - pp_rot[1], pp_rot[1] - y_bot)
            if dy_f <= span_y * 0.95 and dy_p <= span_y * 2.8:
                score *= 2.0
            else:
                score *= 0.08
    elif pf_rot is not None:
        dy_f = max(0.0, y_top - pf_rot[1], pf_rot[1] - y_bot)
        if dy_f <= h * 0.075:
            score *= 3.2
        elif dy_f <= h * 0.14:
            score *= 1.3
        else:
            score *= 0.12
    elif hand_hint_pts:
        first_item = hand_hint_pts[0]
        if isinstance(first_item, (list, tuple)) and len(first_item) > 0 and isinstance(first_item[0], (list, tuple)):
            groups = hand_hint_pts
        else:
            groups = [hand_hint_pts]
        dists = []
        for grp in groups:
            if not grp:
                continue
            rot_pts = _transform_points([[float(p[0]), float(p[1])] for p in grp], M)
            hand_ry = float(np.median([rp[1] for rp in rot_pts]))
            dists.append(max(0.0, y_top - hand_ry, hand_ry - y_bot))
        if dists:
            dy_hand = min(dists)
            if dy_hand <= h * 0.08:
                score *= 3.2
            elif dy_hand <= h * 0.16:
                score *= 1.3
            else:
                score *= 0.15
    elif hand_hint_ys:
        hand_y_med = float(np.median(hand_hint_ys))
        hand_ry = _transform_points([[w * 0.5, hand_y_med]], M)[0][1]
        dy_hand = max(0.0, y_top - hand_ry, hand_ry - y_bot)
        if dy_hand <= h * 0.08:
            score *= 3.2
        elif dy_hand <= h * 0.16:
            score *= 1.3
        else:
            score *= 0.15

    # Neural CLIPSeg Mask Gate
    mean_m_neck = 0.0
    if neural_prior is not None and neural_prior.get("confident") and neural_prior.get("neck_mask") is not None:
        rot_mask = cv2.warpAffine(
            neural_prior["neck_mask"].astype(np.float32),
            M,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )
        m_patch = rot_mask[sy0:sy1, sx0:sx1]
        if m_patch.size > 0:
            mean_m_neck = float(np.mean(m_patch))
            score *= (0.20 + 4.2 * mean_m_neck)
            if mean_m_neck < 0.07:
                score *= 0.05

    # Local ROI Spatio-Temporal Prior Gate (Solution 1: prevent jumping to background clutter)
    if prior_quad is not None and len(prior_quad) == 4:
        p_cx, p_cy, p_th, _p_l12, p_hn, p_h12, _p_ns = decompose_rigid_quad(prior_quad)
        p_ang = _fold_angle_deg(float(np.degrees(p_th)))
        d_ang_p = _folded_angle_diff(ang_deg, p_ang)
        p_rot = _transform_points([[p_cx, p_cy]], M)[0]
        dy_p = max(0.0, y_top - p_rot[1], p_rot[1] - y_bot)
        p_h = max(12.0, 0.5 * (p_hn + p_h12))
        if d_ang_p <= 8.0 and dy_p <= max(h * 0.05, p_h * 1.1):
            score *= 2.8
        elif d_ang_p > 10.0 or dy_p > max(h * 0.09, p_h * 1.8):
            score *= 0.03

    return {
        "M": M,
        "M_inv": M_inv,
        "ang_deg": float(ang_deg),
        "axis_ang_deg": axis_ang_deg,
        "rot_gray": rot_gray,
        "strip": strip,
        "prof": prof,
        "y_top": float(y_top),
        "y_bot": float(y_bot),
        "x_left": float(x_left),
        "x_right": float(x_right),
        "span_x": float(span_x),
        "span_y": float(span_y),
        "pf_rot": pf_rot,
        "pp_rot": pp_rot,
        "mean_m_neck": mean_m_neck,
        "source": source,
        "score": float(score),
    }


def _find_neck_candidates(
    gray: np.ndarray,
    hand_hint_ys: Optional[List[float]] = None,
    hand_hint_pts: Optional[List[Any]] = None,
    fretting_hand_xy: Optional[Tuple[float, float]] = None,
    picking_hand_xy: Optional[Tuple[float, float]] = None,
    neural_prior: Optional[Dict[str, Any]] = None,
    prior_quad: Optional[List[List[float]]] = None,
    max_candidates: int = 4,
) -> List[Dict[str, Any]]:
    """Multi-proposal neck strip generator combining local ROI, ±78° Hough bundles, Hand-Axis, and CLIPSeg."""
    h, w = gray.shape[:2]
    cands: List[Dict[str, Any]] = []
    seen_keys: set[Tuple[int, int, str]] = set()

    # Source 0: Local ROI Corridor around prior_quad (Solution 1)
    if prior_quad is not None and len(prior_quad) == 4:
        p_cx, p_cy, p_th, p_l12, p_hn, p_h12, _p_ns = decompose_rigid_quad(prior_quad)
        p_ang = _fold_angle_deg(float(np.degrees(p_th)))
        p_h = max(12.0, 0.5 * (p_hn + p_h12))
        for delta in (-4.0, -2.0, 0.0, 2.0, 4.0):
            ang = _fold_angle_deg(p_ang + delta)
            M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), ang, 1.0)
            rot_gray = cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            pc_r = _transform_points([[p_cx, p_cy]], M)[0]
            half_len = max(w * 0.16, p_l12 * 0.65)
            xl = max(0.0, pc_r[0] - half_len)
            xr = min(float(w), pc_r[0] + half_len)
            yt, yb = _refine_strip_y_bounds(
                rot_gray, pc_r[1], int(xl), int(xr),
                min_thick=max(h * 0.030, p_h * 0.65),
                max_thick=min(h * 0.24, max(h * 0.09, p_h * 1.45)),
                default_half_h=p_h * 0.5,
            )
            cand = _score_and_build_cand(
                gray, ang, yt, yb, xl, xr, base_score=2800.0, source="local_roi",
                hand_hint_ys=hand_hint_ys, hand_hint_pts=hand_hint_pts,
                fretting_hand_xy=fretting_hand_xy, picking_hand_xy=picking_hand_xy,
                neural_prior=neural_prior, prior_quad=prior_quad, M=M, rot_gray=rot_gray,
            )
            if cand is not None:
                cands.append(cand)

    # Source A: ±78° Parallel Hough String/Edge Line Bundles (perpendicular distance clustering)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 38, 125)
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180.0,
        threshold=36,
        minLineLength=max(28, int(w * 0.11)),
        maxLineGap=22,
    )
    if lines is not None and len(lines) > 0:
        segs: List[Dict[str, float]] = []
        for ln in np.asarray(lines).reshape(-1, 4):
            x1, y1, x2, y2 = [float(v) for v in ln]
            if x2 < x1:
                x1, y1, x2, y2 = x2, y2, x1, y1
            dx, dy = x2 - x1, y2 - y1
            length = float(np.hypot(dx, dy))
            ang = float(np.degrees(np.arctan2(dy, max(1e-6, dx))))
            if abs(ang) <= 78.0 and length >= w * 0.11:
                rad = float(np.radians(ang))
                mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
                r_perp = -mx * np.sin(rad) + my * np.cos(rad)
                segs.append({
                    "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                    "len": length, "ang": ang, "r_perp": r_perp,
                })

        gap_thresh = h * 0.11
        for ref in segs:
            parallel = [s for s in segs if _folded_angle_diff(s["ang"], ref["ang"]) <= 2.8]
            if len(parallel) < 3:
                continue
            parallel.sort(key=lambda s: s["r_perp"])
            clusters: List[List[Dict[str, float]]] = [[parallel[0]]]
            for seg in parallel[1:]:
                if seg["r_perp"] - clusters[-1][-1]["r_perp"] > gap_thresh:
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
                mean_r = float(np.mean([c["r_perp"] for c in cl]))
                key = (int(round(mean_ang * 0.5)), int(round(mean_r / 14.0)), "hough")
                if key in seen_keys:
                    continue
                seen_keys.add(key)

                M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), mean_ang, 1.0)
                ep_pts: List[List[float]] = []
                for c in cl:
                    ep_pts.append([c["x1"], c["y1"]])
                    ep_pts.append([c["x2"], c["y2"]])
                rot_ep = _transform_points(ep_pts, M)
                rys = [p[1] for p in rot_ep]
                rx_mins = [min(rot_ep[i][0], rot_ep[i + 1][0]) for i in range(0, len(rot_ep), 2)]
                rx_maxs = [max(rot_ep[i][0], rot_ep[i + 1][0]) for i in range(0, len(rot_ep), 2)]
                y_top = float(np.clip(np.percentile(rys, 4), 0.0, h - 1.0))
                y_bot = float(np.clip(np.percentile(rys, 96), y_top + 1.0, float(h)))
                x_left = float(np.clip(np.percentile(rx_mins, 10), 0.0, w - 1.0))
                x_right = float(np.clip(np.percentile(rx_maxs, 90), x_left + 1.0, float(w)))
                if x_right - x_left < w * 0.25:
                    continue

                base_sc = (len(cl) * float(np.sum(lens))) / (0.35 + std_ang)
                cand = _score_and_build_cand(
                    gray, mean_ang, y_top, y_bot, x_left, x_right, base_sc, "hough",
                    hand_hint_ys=hand_hint_ys, hand_hint_pts=hand_hint_pts,
                    fretting_hand_xy=fretting_hand_xy, picking_hand_xy=picking_hand_xy,
                    neural_prior=neural_prior, prior_quad=prior_quad, M=M,
                )
                if cand is not None:
                    cands.append(cand)

    # Source B: Hand-Axis Corridor Proposals (sweep ang_axis ± 8°)
    if fretting_hand_xy is not None and picking_hand_xy is not None:
        dx_hp = float(fretting_hand_xy[0] - picking_hand_xy[0])
        dy_hp = float(fretting_hand_xy[1] - picking_hand_xy[1])
        dist_hp = float(np.hypot(dx_hp, dy_hp))
        if dist_hp >= w * 0.09:
            ang_axis = _fold_angle_deg(float(np.degrees(np.arctan2(dy_hp, dx_hp))))
            for delta in (-8.0, -4.0, 0.0, 4.0, 8.0):
                ang = _fold_angle_deg(ang_axis + delta)
                M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), ang, 1.0)
                rot_gray = cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                pf_r, pp_r = _transform_points([list(fretting_hand_xy), list(picking_hand_xy)], M)
                span_hp = max(w * 0.16, abs(pf_r[0] - pp_r[0]))
                if pf_r[0] >= pp_r[0]:
                    # 운지 손(상현주 측)이 오른쪽인 경우: 넓은 바디(피킹 손) 쪽은 제외하고 넥 구간만 두께 측정
                    xl = max(0.0, pp_r[0] - span_hp * 0.10)
                    xr = min(float(w), pf_r[0] + span_hp * 0.85)
                    neck_sx0 = int(max(xl, pf_r[0] - span_hp * 0.35))
                    neck_sx1 = int(min(xr, pf_r[0] + span_hp * 0.45))
                else:
                    # 운지 손이 왼쪽인 경우(왼손잡이 등): 동일한 방식으로 넥 중앙 구간만 두께 측정
                    xl = max(0.0, pf_r[0] - span_hp * 0.85)
                    xr = min(float(w), pp_r[0] + span_hp * 0.10)
                    neck_sx0 = int(max(xl, pf_r[0] - span_hp * 0.45))
                    neck_sx1 = int(min(xr, pf_r[0] + span_hp * 0.35))
                if neck_sx1 - neck_sx0 < 16:
                    neck_sx0, neck_sx1 = int(xl), int(xr)
                # 바디 상단 혼/픽가드에 스냅되지 않도록 max_thick 상한을 h*0.145로 강화한다.
                yt, yb = _refine_strip_y_bounds(
                    rot_gray, pf_r[1], neck_sx0, neck_sx1,
                    min_thick=h * 0.032, max_thick=h * 0.145, default_half_h=h * 0.048,
                )
                cand = _score_and_build_cand(
                    gray, ang, yt, yb, xl, xr, base_score=1800.0, source="hand_axis",
                    hand_hint_ys=hand_hint_ys, hand_hint_pts=hand_hint_pts,
                    fretting_hand_xy=fretting_hand_xy, picking_hand_xy=picking_hand_xy,
                    neural_prior=neural_prior, prior_quad=prior_quad, M=M, rot_gray=rot_gray,
                )
                if cand is not None:
                    cands.append(cand)

    # Source C: Neural CLIPSeg Oriented Mask Proposals
    if neural_prior is not None and neural_prior.get("confident") and neural_prior.get("neck_mask") is not None:
        n_ang = float(neural_prior["angle_deg"])
        n_mask = neural_prior["neck_mask"].astype(np.float32)
        n_thick = float(neural_prior["thickness_px"])
        for delta in (-4.0, 0.0, 4.0):
            ang = _fold_angle_deg(n_ang + delta)
            M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), ang, 1.0)
            rot_gray = cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            rot_mask = cv2.warpAffine(n_mask, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
            m_thr = max(0.24, float(np.percentile(rot_mask, 97.5)) * 0.52)
            ys, xs = np.nonzero(rot_mask >= m_thr)
            if len(xs) < 40:
                continue
            xl = float(np.clip(np.percentile(xs, 2), 0.0, w - 2.0))
            xr = float(np.clip(np.percentile(xs, 98), xl + 20.0, float(w)))
            yc = float(np.median(ys))
            yt, yb = _refine_strip_y_bounds(
                rot_gray, yc, int(xl), int(xr),
                min_thick=max(h * 0.032, n_thick * 0.45),
                max_thick=min(h * 0.22, max(h * 0.09, n_thick * 1.15)),
                default_half_h=float(np.clip(n_thick * 0.42, h * 0.035, h * 0.085)),
            )
            cand = _score_and_build_cand(
                gray, ang, yt, yb, xl, xr, base_score=2400.0, source="neural_clipseg",
                hand_hint_ys=hand_hint_ys, hand_hint_pts=hand_hint_pts,
                fretting_hand_xy=fretting_hand_xy, picking_hand_xy=picking_hand_xy,
                neural_prior=neural_prior, prior_quad=prior_quad, M=M, rot_gray=rot_gray,
            )
            if cand is not None:
                cands.append(cand)

    cands.sort(key=lambda c: c["score"], reverse=True)
    return cands[:max_candidates]


def _ransac_fit_12tet(
    peaks: List[int],
    dir_sign: float,
    x_left: float,
    x_right: float,
    span_y: float,
    w: int,
    both_edges: bool,
    pf_rot: Optional[List[float]] = None,
    pp_rot: Optional[List[float]] = None,
) -> Optional[Dict[str, Any]]:
    """1D projective RANSAC fitting x(f) = x_nut + dir_sign * span12 * twelve_tet_ratio(f, 12)."""
    if len(peaks) < 4:
        return None
    pts = np.array([float(p) for p in peaks], dtype=np.float64)
    if dir_sign < 0:
        pts = pts[::-1]  # ordered from nut side -> body side

    min_span12 = w * 0.18
    max_span12 = w * 1.75
    # 전체 샷(both_edges=False)에서 바디/픽가드가 섞인 과도한 박스(aspect > 0.30)를 기각한다.
    # (실제 기타 지판은 이미 YOLO 4점 포즈가 aspect <= 0.175로 엄격히 차단하므로,
    #  폴백 RANSAC에서는 합성/근접 샷 넥까지 수용하는 0.30 상한을 유지한다.)
    max_aspect = 0.56 if both_edges else 0.30
    tol_px = max(4.5, min(14.0, (x_right - x_left) * 0.022))

    # Precompute 12-TET ratios for frets 0..18
    ratios = np.array([twelve_tet_ratio(float(f), 12) for f in range(19)], dtype=np.float64)

    best_inliers: Optional[np.ndarray] = None
    best_inlier_frets: Optional[np.ndarray] = None
    best_score = -1.0
    best_nut = 0.0
    best_ref12 = 0.0

    # Limit combinatorial explosion while checking all plausible early/mid pairs
    max_idx = min(len(pts), 14)
    for i in range(max_idx):
        xa = pts[i]
        for j in range(i + 1, max_idx):
            xb = pts[j]
            dx_ab = (xb - xa) * dir_sign
            if dx_ab < 12.0:
                continue
            for fa in range(0, 8):
                for fb in range(fa + 1, min(16, fa + 10)):
                    dr = ratios[fb] - ratios[fa]
                    span12 = dx_ab / dr
                    if not (min_span12 <= span12 <= max_span12):
                        continue
                    aspect = span_y / max(1.0, span12)
                    if not (0.042 <= aspect <= max_aspect):
                        continue
                    x_nut = xa - dir_sign * span12 * ratios[fa]

                    # Physical constraint: picking hand cannot sit behind the nut!
                    if pp_rot is not None:
                        u_pick = ((pp_rot[0] - x_nut) * dir_sign) / span12
                        if not (0.82 <= u_pick <= 2.45):
                            continue
                    if pf_rot is not None:
                        u_fret = ((pf_rot[0] - x_nut) * dir_sign) / span12
                        if not (-0.15 <= u_fret <= 1.35):
                            continue

                    pred_xs = x_nut + dir_sign * span12 * ratios
                    # Match each observed peak to its closest fretwire prediction
                    diffs = np.abs(pts[:, None] - pred_xs[None, :])
                    nearest_f = np.argmin(diffs, axis=1)
                    nearest_d = diffs[np.arange(len(pts)), nearest_f]
                    ok_mask = nearest_d <= tol_px
                    n_in = int(np.sum(ok_mask))
                    if n_in < 4:
                        continue
                    # Reject duplicate peaks mapping to the exact same fret index
                    in_frets = nearest_f[ok_mask]
                    if len(np.unique(in_frets)) < 4:
                        continue
                    mean_err = float(np.mean(nearest_d[ok_mask]))
                    sc = n_in * 10.0 - mean_err * 0.6 - fa * 0.15
                    if sc > best_score:
                        best_score = sc
                        best_inliers = pts[ok_mask]
                        best_inlier_frets = in_frets
                        best_nut = x_nut
                        best_ref12 = x_nut + dir_sign * span12

    if best_inliers is None or best_inlier_frets is None or len(best_inliers) < 4:
        return None

    # Least-squares refinement on RANSAC inliers
    rs = ratios[best_inlier_frets]
    if len(np.unique(rs)) >= 2:
        slope, intercept = np.polyfit(rs, best_inliers, 1)
        if (slope * dir_sign) > min_span12:
            best_nut = float(intercept)
            best_ref12 = float(intercept + slope)

    return {
        "nut_x_rot": float(best_nut),
        "ref12_x_rot": float(best_ref12),
        "inliers": int(len(best_inliers)),
        "total_peaks": int(len(pts)),
        "confidence": float(np.clip(0.45 + 0.08 * len(best_inliers), 0.45, 0.96)),
    }


def _fit_candidate_strip(
    cand: Dict[str, Any],
    h: int,
    w: int,
    force_nut_on_right: Optional[bool] = None,
    neural_prior: Optional[Dict[str, Any]] = None,
    corner_detector: Optional[Any] = None,
) -> Optional[Dict[str, Any]]:
    M_inv = cand["M_inv"]
    strip = cand["strip"]
    prof = cand["prof"]
    y_top, y_bot = cand["y_top"], cand["y_bot"]
    x_left, x_right = cand["x_left"], cand["x_right"]
    span_x, span_y = cand["span_x"], cand["span_y"]
    pf_rot, pp_rot = cand["pf_rot"], cand["pp_rot"]

    # Optional Solution 4a: Dedicated 4-Corner Keypoint Model refinement
    kp_res: Optional[Dict[str, Any]] = None
    if corner_detector is not None and getattr(corner_detector, "ready", False):
        kp_res = corner_detector.predict_corners_in_strip(
            cand["rot_gray"],
            cand["M"],
            M_inv,
            x_left,
            x_right,
            y_top,
            y_bot,
            neural_prior=neural_prior,
        )
        if kp_res is not None and kp_res["mean_conf"] >= 0.45:
            tyt, tyb = kp_res.get("tight_y_top"), kp_res.get("tight_y_bot")
            if tyt is not None and tyb is not None and (h * 0.028 <= (tyb - tyt) <= h * 0.26):
                y_top = float(0.65 * y_top + 0.35 * tyt)
                y_bot = float(0.65 * y_bot + 0.35 * tyb)
                span_y = y_bot - y_top

    # Determine physical nut_on_right direction
    if force_nut_on_right is not None:
        nut_on_right: Optional[bool] = bool(force_nut_on_right)
    elif pf_rot is not None and pp_rot is not None and abs(pf_rot[0] - pp_rot[0]) >= w * 0.06:
        # Undeniable physics: fretting hand is ALWAYS closer to nut than picking hand!
        nut_on_right = bool(pf_rot[0] > pp_rot[0])
    elif neural_prior is not None and neural_prior.get("nut_on_right") is not None:
        nut_on_right = bool(neural_prior["nut_on_right"])
    else:
        nut_on_right = None

    col_med = np.median(strip, axis=0)
    search_x0 = max(4, int(x_left - 25))
    search_x1 = min(w - 4, int(x_right + 25))
    # CLIPSeg의 헤드스톡(p_head) 및 바디(p_body) 확률 맵을 현재 스트립 좌표계로 회전해
    # 튜닝 롤러(슬롯 헤드스톡)나 픽업/브릿지 엣지가 프렛 피크로 오인되지 않도록 사전 마스크를 생성한다.
    rot_head_col: Optional[np.ndarray] = None
    rot_body_col: Optional[np.ndarray] = None
    if neural_prior is not None and neural_prior.get("confident"):
        sy0_m, sy1_m = max(0, int(y_top)), min(h, int(y_bot))
        if neural_prior.get("head_prob") is not None and sy1_m > sy0_m:
            rh = cv2.warpAffine(
                neural_prior["head_prob"].astype(np.float32),
                cand["M"], (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0,
            )
            rot_head_col = np.mean(rh[sy0_m:sy1_m, :], axis=0)
        if neural_prior.get("body_prob") is not None and sy1_m > sy0_m:
            rb = cv2.warpAffine(
                neural_prior["body_prob"].astype(np.float32),
                cand["M"], (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0,
            )
            rot_body_col = np.mean(rb[sy0_m:sy1_m, :], axis=0)

    raw_peaks: List[int] = []
    if search_x1 - search_x0 >= 20:
        interior = prof[max(0, int(x_left)) : min(w, int(x_right))]
        thresh = max(1.6, float(np.percentile(interior, 62)) * 1.08) if len(interior) else 2.0
        min_sep = max(9, int(w * 0.0085))
        for px in range(search_x0 + 1, search_x1 - 1):
            if rot_head_col is not None and float(rot_head_col[px]) > 0.30:
                continue
            if rot_body_col is not None and float(rot_body_col[px]) > 0.48:
                continue
            if prof[px] < thresh or prof[px] < prof[px - 1] or prof[px] < prof[px + 1]:
                continue
            left_bg = float(np.median(col_med[max(0, px - 16) : max(1, px - 4)]))
            right_bg = float(np.median(col_med[min(w - 1, px + 4) : min(w, px + 16)]))
            if min(left_bg, right_bg) > 152.0:
                continue
            if not raw_peaks or (px - raw_peaks[-1]) >= min_sep:
                raw_peaks.append(px)
            elif prof[px] > prof[raw_peaks[-1]]:
                raw_peaks[-1] = px

    touches_left = x_left <= w * 0.035
    touches_right = x_right >= w * 0.965
    both_edges = (touches_left and touches_right) or (
        x_left <= w * 0.03 and span_x > w * 0.88 and span_y > h * 0.30
    )

    if len(raw_peaks) >= 4:
        # Reject uniform non-tapering periodic clutter only when no strong hand/neural anchor exists
        has_strong_prior = (pf_rot is not None and pp_rot is not None) or (cand["mean_m_neck"] >= 0.25)
        if both_edges and not has_strong_prior:
            raw_gaps = [float(raw_peaks[k] - raw_peaks[k - 1]) for k in range(1, len(raw_peaks))]
            mid_rg = max(1, len(raw_gaps) // 2)
            rg_L = float(np.median(raw_gaps[:mid_rg])) if raw_gaps else 1.0
            rg_R = float(np.median(raw_gaps[mid_rg:])) if raw_gaps else 1.0
            taper_ratio = rg_R / max(1.0, rg_L)
            if 0.91 <= taper_ratio <= 1.10:
                rot_quad = [[0.0, y_top], [float(w), y_top], [float(w), y_bot], [0.0, y_bot]]
                quad = _transform_points(rot_quad, M_inv)
                ratios = [round((fx - x_left) / max(1.0, span_x), 3) for fx in raw_peaks]
                return {
                    "visibility": "partial",
                    "partial_12tet": False,
                    "quad": quad,
                    "fretwire_ratios": ratios,
                    "nut_on_right": False,
                    "confidence": 0.30,
                    "fit_score": 1.0,
                }

        chains: List[List[int]] = [[raw_peaks[0]]]
        max_chain_gap = w * 0.22 if both_edges else (w * 0.16 if span_x > w * 0.80 else w * 0.11)
        for px in raw_peaks[1:]:
            if (px - chains[-1][-1]) > max_chain_gap:
                chains.append([px])
            else:
                chains[-1].append(px)
        chain = max(chains, key=len)

        if len(chain) >= 4:
            if nut_on_right is None:
                gaps = [float(chain[k] - chain[k - 1]) for k in range(1, len(chain))]
                norm_gaps = list(gaps)
                for k, g in enumerate(gaps):
                    nb = gaps[k - 1] if k > 0 else gaps[k + 1]
                    if 1.72 <= (g / max(1.0, nb)) <= 2.45:
                        norm_gaps[k] = 0.5 * g
                mid_g = max(1, len(norm_gaps) // 2)
                med_L = float(np.median(norm_gaps[:mid_g]))
                med_R = float(np.median(norm_gaps[mid_g:]))
                if med_R > med_L * 1.08:
                    nut_on_right = True
                elif med_L > med_R * 1.08:
                    nut_on_right = False
                else:
                    rot_gray = cand["rot_gray"]
                    y0_i, y1_i = max(0, int(y_top)), min(h, int(y_bot))
                    l_x0, l_x1 = max(0, chain[0] - int(w * 0.12)), max(0, chain[0] - 8)
                    r_x0, r_x1 = min(w, chain[-1] + 8), min(w, chain[-1] + int(w * 0.12))
                    l_dark = float(np.mean(rot_gray[y0_i:y1_i, l_x0:l_x1] < 55)) if l_x1 > l_x0 else 0.0
                    r_dark = float(np.mean(rot_gray[y0_i:y1_i, r_x0:r_x1] < 55)) if r_x1 > r_x0 else 0.0
                    nut_on_right = bool(l_dark > r_dark + 0.12)

            dir_sign = -1.0 if nut_on_right else 1.0
            nut_cutoff = (
                both_edges
                or (nut_on_right and (x_right >= w * 0.965 or chain[-1] >= w * 0.945))
                or ((not nut_on_right) and (x_left <= w * 0.035 or chain[0] <= w * 0.055))
            )

            # Try 12-TET RANSAC first
            r_fit = _ransac_fit_12tet(
                chain,
                dir_sign=dir_sign,
                x_left=x_left,
                x_right=x_right,
                span_y=span_y,
                w=w,
                both_edges=both_edges,
                pf_rot=pf_rot,
                pp_rot=pp_rot,
            )
            if r_fit is not None:
                nut_x_rot = r_fit["nut_x_rot"]
                ref12_x_rot = r_fit["ref12_x_rot"]
                # If a neural/hand-axis anchor exists and RANSAC nut wandered behind the body, reject
                if pp_rot is None or ((pp_rot[0] - nut_x_rot) * dir_sign) > 0:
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
                    ratios = [round((float(fx) - nut_x_rot) / denom, 3) for fx in chain]
                    return {
                        "visibility": "partial" if nut_cutoff else "full",
                        "partial_12tet": bool(nut_cutoff),
                        "quad": quad,
                        "fretwire_ratios": ratios,
                        "nut_on_right": bool(nut_on_right),
                        "confidence": r_fit["confidence"],
                        "fit_score": cand["score"] * (1.0 + 0.35 * r_fit["inliers"]),
                    }

            # Fallback to ordered 12-TET chain fit (preserves clean synthetic headless tests)
            ordered = list(reversed(chain)) if nut_on_right else list(chain)
            if not nut_cutoff and len(ordered) >= 5:
                g01 = abs(ordered[1] - ordered[0])
                g12 = max(1.0, float(abs(ordered[2] - ordered[1])))
                if g01 > 1.34 * g12 or g01 < 0.72 * g12:
                    ordered = ordered[1:]
            fret_pairs: List[Tuple[int, float]] = [(0, float(ordered[0]))]
            expected_gap = max(8.0, float(abs(ordered[1] - ordered[0])))
            cur_fret = 0
            for k in range(1, len(ordered)):
                g = float(abs(ordered[k] - ordered[k - 1]))
                step_frets = max(1, min(3, int(round(g / max(8.0, expected_gap)))))
                cur_fret += step_frets
                fret_pairs.append((cur_fret, float(ordered[k])))
                expected_gap = (g / step_frets) / 1.059463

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
                "nut_on_right": bool(nut_on_right),
                "confidence": 0.62,
                "fit_score": cand["score"] * 0.85,
            }

    # Neural + Hand-Axis Low-Res Scale Anchor Fallback (for compressed 360p/480p concert videos)
    if cand["mean_m_neck"] >= 0.22 and nut_on_right is not None and pf_rot is not None:
        dir_sign = -1.0 if nut_on_right else 1.0
        nut_x_rot = float(x_right if nut_on_right else x_left)
        # If CLIPSeg gave a headstock centroid beyond the neck tip, pull nut gently toward neck-head junction
        if neural_prior and neural_prior.get("head_xy") is not None:
            h_rot = _transform_points([list(neural_prior["head_xy"])], cand["M"])[0]
            if (nut_x_rot - h_rot[0]) * dir_sign < 0.0 and abs(h_rot[0] - nut_x_rot) < w * 0.14:
                nut_x_rot = float(0.75 * nut_x_rot + 0.25 * h_rot[0])

        span_from_mask = max(w * 0.20, abs(x_right - x_left) / 1.05)
        if pp_rot is not None and abs(pp_rot[0] - nut_x_rot) >= w * 0.14:
            # Soundhole/picking center sits near ~0.76 * scale = 1.52 * span12
            span_from_hands = abs(pp_rot[0] - nut_x_rot) / 1.52
            est_span12 = float(0.45 * span_from_mask + 0.55 * span_from_hands)
        else:
            est_span12 = float(span_from_mask)
        est_span12 = float(np.clip(est_span12, w * 0.18, w * 0.85))
        ref12_x_rot = nut_x_rot + dir_sign * est_span12
        rot_quad = [
            [nut_x_rot, y_top],
            [ref12_x_rot, y_top],
            [ref12_x_rot, y_bot],
            [nut_x_rot, y_bot],
        ]
        quad = _transform_points(rot_quad, M_inv)
        nut_cutoff = (nut_on_right and x_right >= w * 0.965) or ((not nut_on_right) and x_left <= w * 0.035)
        return {
            "visibility": "partial" if nut_cutoff else "full",
            "partial_12tet": bool(nut_cutoff),
            "quad": quad,
            "fretwire_ratios": [],
            "nut_on_right": bool(nut_on_right),
            "confidence": float(np.clip(0.45 + 0.60 * cand["mean_m_neck"], 0.48, 0.80)),
            "fit_score": cand["score"] * 0.72,
        }

    # Dedicated 4-Corner Keypoint Model fallback when fretwires are faint / occluded
    if kp_res is not None and kp_res["mean_conf"] >= 0.55 and nut_on_right is not None:
        rc = kp_res["rot_corners"]
        kp_nut_x = 0.5 * (rc[0][0] + rc[3][0])
        kp_ref_x = 0.5 * (rc[1][0] + rc[2][0])
        kp_dir_ok = (kp_nut_x > kp_ref_x) == bool(nut_on_right)
        kp_span = abs(kp_nut_x - kp_ref_x)
        if kp_dir_ok and (w * 0.16 <= kp_span <= w * 1.15):
            rot_quad = [
                [kp_nut_x, y_top],
                [kp_ref_x, y_top],
                [kp_ref_x, y_bot],
                [kp_nut_x, y_bot],
            ]
            quad = _transform_points(rot_quad, M_inv)
            nut_cutoff = (nut_on_right and x_right >= w * 0.965) or ((not nut_on_right) and x_left <= w * 0.035)
            return {
                "visibility": "partial" if nut_cutoff else "full",
                "partial_12tet": bool(nut_cutoff),
                "quad": quad,
                "fretwire_ratios": [],
                "nut_on_right": bool(nut_on_right),
                "confidence": float(np.clip(0.50 + 0.35 * kp_res["mean_conf"], 0.50, 0.85)),
                "fit_score": cand["score"] * 0.78,
            }

    return None


def _fit_yolo_pose_fretboard(
    frame_bgr: np.ndarray,
    yolo_prior: Dict[str, Any],
    guitar_type: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """YOLO 검출/4점 포즈/OBB가 찾은 타이트한 지판 4모서리 [nut_6E, end_6E, end_1e, nut_1e] 내부에서만
    12-TET 스케일 길이(span12)를 정밀 보정하고 지판 끝 클리핑 비율(`max_u_end`)을 계산한다.

    핵심 불변식:
    1) **헤드스톡 원천 차단:** 상현주(Nut) 위치는 YOLO가 지정한 `nut` 경계에서 ±3.5% 이내로만 미세 스냅한다.
       슬롯형 클래식 헤드스톡의 튜닝 롤러는 탐색 구간 밖에 있으므로 절대 프렛으로 오인되지 않는다.
    2) **바디/픽가드 원천 차단:** 지판의 상·하단 두께(`H_nut`, `H_end`)는 YOLO의 타이트한 4모서리를
       그대로 사용한다. 흰색 스트라토캐스터 혼/픽가드가 폭에 섞이지 않는다.
    3) **12-TET 물리 스케일 범위:** 모든 실제 기타의 지판 끝은 18F(`12F/18F = 0.774`) ~ 24F(`12F/24F = 0.667`)
       사이에 놓이므로 `span12`를 `[0.660 * L_fb, 0.790 * L_fb]` 범위로 강제한다.
    4) **지판 끝 격자 클리핑:** `max_u_end = L_fb / span12`를 반환해 `build_grid_from_quad`가
       사운드홀/픽업 직전의 실제 지판 끝에서 정확히 멈추도록 한다.
    """
    corners = yolo_prior.get("corners_img")
    if not corners or len(corners) != 4:
        return None

    h, w = frame_bgr.shape[:2]
    p_nut_top = np.array(corners[0], dtype=np.float64)
    p_end_top = np.array(corners[1], dtype=np.float64)
    p_end_bot = np.array(corners[2], dtype=np.float64)
    p_nut_bot = np.array(corners[3], dtype=np.float64)

    nut_mid = 0.5 * (p_nut_top + p_nut_bot)
    end_mid = 0.5 * (p_end_top + p_end_bot)
    axis = end_mid - nut_mid
    l_fb = float(np.linalg.norm(axis))
    # 상현주(nut_mid) 또는 바디측 끝(end_mid)이 화면 가장자리에 닿거나 지판 길이가 화면 가로의 80% 이상인
    # 헤드리스·근접 관통 샷에서는 '전체 지판 길이 기반 12프렛 비율(0.66~0.79)' 가정이 성립하지 않으므로
    # 기존 12-TET 부분 샷 RANSAC 경로(visibility='partial', partial_12tet=True)에 위임한다.
    touches_border = (
        nut_mid[0] <= w * 0.04 or nut_mid[0] >= w * 0.96
        or end_mid[0] <= w * 0.04 or end_mid[0] >= w * 0.96
        or nut_mid[1] <= h * 0.03 or nut_mid[1] >= h * 0.97
        or end_mid[1] <= h * 0.03 or end_mid[1] >= h * 0.97
    )
    if touches_border or l_fb >= w * 0.80:
        return None
    if l_fb < w * 0.14:
        return None

    h_nut = float(np.linalg.norm(p_nut_bot - p_nut_top))
    h_end = float(np.linalg.norm(p_end_bot - p_end_top))
    if h_nut < 6.0 or h_end < 6.0:
        return None

    nut_on_right = bool(yolo_prior.get("nut_on_right", nut_mid[0] > end_mid[0]))
    dir_sign = -1.0 if nut_on_right else 1.0

    # 기타 유형별 사전 평균 지판 끝 프렛 비율 (12F 거리 / 전체 지판 길이)
    # - 일렉기타(Strat/Tele/Superstrat): 보통 21~22F -> 12F / 21.5F ≈ 0.704
    # - 어쿠스틱/클래식 기타: 보통 19~20F -> 12F / 19.5F ≈ 0.742
    is_electric = bool(guitar_type and "electric" in str(guitar_type).lower())
    prior_ratio = 0.704 if is_electric else 0.742
    min_ratio, max_ratio = 0.660, 0.790

    # 지판 길이 축이 수평이 되도록 회전해 내부 프렛와이어 프로파일을 추출한다.
    ang_deg = _fold_angle_deg(float(np.degrees(np.arctan2(axis[1], axis[0]))))
    M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), ang_deg, 1.0)
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    rot_gray = cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    r_pts = _transform_points(corners, M)
    nut_x_rot = 0.5 * (r_pts[0][0] + r_pts[3][0])
    end_x_rot = 0.5 * (r_pts[1][0] + r_pts[2][0])
    y_top_rot = min(r_pts[0][1], r_pts[1][1], r_pts[2][1], r_pts[3][1])
    y_bot_rot = max(r_pts[0][1], r_pts[1][1], r_pts[2][1], r_pts[3][1])

    sy0 = max(0, int(y_top_rot) + 2)
    sy1 = min(h, int(y_bot_rot) - 2)
    sx0 = max(0, int(min(nut_x_rot, end_x_rot)))
    sx1 = min(w, int(max(nut_x_rot, end_x_rot)))

    # 기본값: 기타 유형별 물리 사전 비율로 산출한 12프렛 거리
    best_span12 = l_fb * prior_ratio
    best_score = -1.0
    ratios_12 = np.array([twelve_tet_ratio(float(f), 12) for f in range(1, 25)], dtype=np.float64)

    # 지판 내부([nut_x_rot, end_x_rot])의 고주파 프렛 에지 프로파일로 span12를 정밀 스코어링한다.
    if (sy1 - sy0) >= 6 and (sx1 - sx0) >= 24:
        prof = _fret_profile(rot_gray[sy0:sy1, :])
        # 상현주 근처 ±3.5% 이내에 밝은 피크가 있으면 미세 스냅 (헤드스톡 침범 절대 불가)
        # 이후 [0.660..0.790] 범위에서 12-TET 프렛선 위치의 프로파일 에너지 합이 최대인 span12 선택
        base_span_cands = np.linspace(l_fb * min_ratio, l_fb * max_ratio, 27)
        p_norm = prof / max(1e-4, float(np.percentile(prof[sx0:sx1], 95)))
        for cand_s12 in base_span_cands:
            pred_xs = nut_x_rot + dir_sign * cand_s12 * ratios_12
            valid_xs = pred_xs[(pred_xs >= sx0 + 2) & (pred_xs <= sx1 - 2)]
            if len(valid_xs) < 6:
                continue
            vals = [float(np.max(p_norm[max(0, int(x) - 2) : min(w, int(x) + 3)])) for x in valid_xs]
            energy = float(np.mean(vals))
            # 사전 비율(prior_ratio)에서 멀어질수록 완만한 정규화 페널티 부여
            cur_ratio = cand_s12 / l_fb
            reg = 0.18 * ((cur_ratio - prior_ratio) / 0.06) ** 2
            sc = energy - reg
            if sc > best_score:
                best_score = sc
                best_span12 = float(cand_s12)

    frac12 = float(np.clip(best_span12 / l_fb, min_ratio, max_ratio))
    # 테이퍼 보간: 상현주(0)에서 바디 접합부(1) 사이 frac12 위치의 정확한 지판 양 끝 모서리
    p_ref_top = p_nut_top + frac12 * (p_end_top - p_nut_top)
    p_ref_bot = p_nut_bot + frac12 * (p_end_bot - p_nut_bot)

    quad = [
        [float(p_nut_top[0]), float(p_nut_top[1])],
        [float(p_ref_top[0]), float(p_ref_top[1])],
        [float(p_ref_bot[0]), float(p_ref_bot[1])],
        [float(p_nut_bot[0]), float(p_nut_bot[1])],
    ]
    # build_grid_from_quad가 실제 지판 끝(p_end_top..p_end_bot)에서 정확히 멈추도록 u 상한 계산
    max_u_end = float(np.clip(1.0 / frac12, 1.02, 1.498))

    return {
        "visibility": "full",
        "partial_12tet": False,
        "quad": quad,
        "max_u_end": max_u_end,
        "fretwire_ratios": [],
        "nut_on_right": nut_on_right,
        "confidence": float(np.clip(yolo_prior.get("confidence", 0.75), 0.55, 0.98)),
        "source": str(yolo_prior.get("source", "yolo_pose")),
    }


def detect_fretboard_frame(
    frame_bgr: np.ndarray,
    hand_hint_ys: Optional[List[float]] = None,
    force_nut_on_right: Optional[bool] = None,
    hand_hint_pts: Optional[List[Any]] = None,
    fretting_hand_xy: Optional[Tuple[float, float]] = None,
    picking_hand_xy: Optional[Tuple[float, float]] = None,
    neural_prior: Optional[Dict[str, Any]] = None,
    prior_quad: Optional[List[List[float]]] = None,
    corner_detector: Optional[Any] = None,
    yolo_prior: Optional[Dict[str, Any]] = None,
    guitar_type: Optional[str] = None,
) -> Dict[str, Any]:
    """단일 프레임에서 기타 지판 4모서리를 검출하고 가시성('full'/'partial'/'none')을 분류한다.

    우선순위:
    1) 실제 기타 이미지 학습 YOLO 검출/4점 포즈/OBB(`yolo_prior`) + 내부 12-TET 스케일 보정
       (슬롯형 헤드스톡과 스트라토캐스터 바디/픽가드를 원천 배제하고 `max_u_end`로 지판 끝 클리핑).
    2) 실패 또는 합성 테스트 영상의 경우: Local ROI + ±78° Hough + Hand-Axis + CLIPSeg(헤드/바디 차감)
       + 12-TET RANSAC 폴백 파이프라인 수행.
    """
    h, w = frame_bgr.shape[:2]

    # 1순위: 실제 기타 이미지 YOLO-Pose / OBB 앵커 기반 정밀 12-TET 보정
    if yolo_prior is not None and yolo_prior.get("confident"):
        y_res = _fit_yolo_pose_fretboard(frame_bgr, yolo_prior, guitar_type=guitar_type)
        if y_res is not None and y_res.get("quad") is not None:
            if prior_quad is None or _passes_temporal_gate(prior_quad, y_res["quad"], w, h):
                return y_res

    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    cands = _find_neck_candidates(
        gray,
        hand_hint_ys=hand_hint_ys,
        hand_hint_pts=hand_hint_pts,
        fretting_hand_xy=fretting_hand_xy,
        picking_hand_xy=picking_hand_xy,
        neural_prior=neural_prior,
        prior_quad=prior_quad,
        max_candidates=4,
    )
    if not cands:
        return {
            "visibility": "none",
            "partial_12tet": False,
            "quad": None,
            "max_u_end": None,
            "fretwire_ratios": [],
            "nut_on_right": False,
            "confidence": 0.0,
        }

    best_res: Optional[Dict[str, Any]] = None
    best_fit_score = -1.0
    for cand in cands:
        res = _fit_candidate_strip(
            cand,
            h=h,
            w=w,
            force_nut_on_right=force_nut_on_right,
            neural_prior=neural_prior,
            corner_detector=corner_detector,
        )
        if res is not None and res["fit_score"] > best_fit_score:
            best_fit_score = res["fit_score"]
            best_res = res

    if best_res is None:
        return {
            "visibility": "none",
            "partial_12tet": False,
            "quad": None,
            "max_u_end": None,
            "fretwire_ratios": [],
            "nut_on_right": False,
            "confidence": 0.0,
        }

    best_res.pop("fit_score", None)
    best_res.setdefault("max_u_end", None)
    return best_res


def decompose_rigid_quad(
    quad: List[List[float]],
) -> Tuple[float, float, float, float, float, float, float]:
    """Decompose 4-corner quad [nut_6E, ref12_6E, ref12_1e, nut_1e] into rigid pose + dims.

    Returns (cx, cy, theta_rad, L_12, H_nut, H_12, normal_sign).
    theta_rad is full (-pi, pi] directed angle from nut midpoint -> 12F midpoint.
    """
    p0 = np.array(quad[0], dtype=np.float64)
    p1 = np.array(quad[1], dtype=np.float64)
    p2 = np.array(quad[2], dtype=np.float64)
    p3 = np.array(quad[3], dtype=np.float64)
    nut_mid = 0.5 * (p0 + p3)
    ref_mid = 0.5 * (p1 + p2)
    c = 0.5 * (nut_mid + ref_mid)
    axis = ref_mid - nut_mid
    l_12 = float(np.linalg.norm(axis))
    theta = float(np.arctan2(axis[1], axis[0])) if l_12 > 1e-6 else 0.0
    n_perp = np.array([-np.sin(theta), np.cos(theta)], dtype=np.float64)
    normal_sign = 1.0 if float(np.dot(p3 - p0, n_perp)) >= 0.0 else -1.0
    h_nut = float(np.linalg.norm(p3 - p0))
    h_12 = float(np.linalg.norm(p2 - p1))
    return float(c[0]), float(c[1]), theta, l_12, h_nut, h_12, normal_sign


def compose_rigid_quad(
    cx: float,
    cy: float,
    theta_rad: float,
    l_12: float,
    h_nut: float,
    h_12: float,
    normal_sign: float = 1.0,
) -> List[List[float]]:
    """Reconstruct 4-corner quad [nut_6E, ref12_6E, ref12_1e, nut_1e] without clamping off-screen points."""
    u = np.array([np.cos(theta_rad), np.sin(theta_rad)], dtype=np.float64)
    n_perp = np.array([-u[1], u[0]], dtype=np.float64) * (1.0 if normal_sign >= 0.0 else -1.0)
    c = np.array([cx, cy], dtype=np.float64)
    nut_mid = c - 0.5 * l_12 * u
    ref_mid = c + 0.5 * l_12 * u
    p0 = nut_mid - 0.5 * h_nut * n_perp
    p3 = nut_mid + 0.5 * h_nut * n_perp
    p1 = ref_mid - 0.5 * h_12 * n_perp
    p2 = ref_mid + 0.5 * h_12 * n_perp
    return [[float(p[0]), float(p[1])] for p in (p0, p1, p2, p3)]


def project_quad_to_rigid_dims(
    quad: List[List[float]],
    l_12: float,
    h_nut: float,
    h_12: float,
    normal_sign: float = 1.0,
) -> List[List[float]]:
    cx, cy, theta, _l, _hn, _h12, _ns = decompose_rigid_quad(quad)
    return compose_rigid_quad(cx, cy, theta, l_12, h_nut, h_12, normal_sign)


def _wrap_angle_rad(a: float) -> float:
    return float((a + np.pi) % (2.0 * np.pi) - np.pi)


def _build_hand_exclusion_mask(
    shape_hw: Tuple[int, int],
    hand_polygons: Optional[List[List[Tuple[float, float]]]],
    dilate_px: Optional[int] = None,
) -> np.ndarray:
    """Binary uint8 mask (255 = hand-occluded pixel to exclude from optical flow & ECC)."""
    h, w = shape_hw
    mask = np.zeros((h, w), dtype=np.uint8)
    if not hand_polygons:
        return mask
    for poly_pts in hand_polygons:
        if not poly_pts or len(poly_pts) < 3:
            continue
        arr = np.array([[int(round(px)), int(round(py))] for px, py in poly_pts], dtype=np.int32)
        hull = cv2.convexHull(arr)
        cv2.fillConvexPoly(mask, hull, 255)
    if np.any(mask):
        dpx = dilate_px if dilate_px is not None else max(14, int(min(h, w) * 0.028))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dpx * 2 + 1, dpx * 2 + 1))
        mask = cv2.dilate(mask, k)
    return mask


def _passes_temporal_gate(
    cur_quad: List[List[float]],
    det_quad: List[List[float]],
    w: int,
    h: int,
) -> bool:
    """Reject sudden outlier detections jumping away from the current rigid neck trajectory."""
    c_cx, c_cy, c_th, c_l12, c_hn, c_h12, _c_ns = decompose_rigid_quad(cur_quad)
    d_cx, d_cy, d_th, d_l12, _d_hn, _d_h12, _d_ns = decompose_rigid_quad(det_quad)
    d_ang_deg = abs(float(np.degrees(_wrap_angle_rad(d_th - c_th))))
    if d_ang_deg > 8.0:
        return False
    # Check perpendicular shift relative to neck axis
    n_perp = np.array([-np.sin(c_th), np.cos(c_th)], dtype=np.float64)
    perp_shift = abs(float(np.dot(np.array([d_cx - c_cx, d_cy - c_cy]), n_perp)))
    c_h = max(12.0, 0.5 * (c_hn + c_h12))
    if perp_shift > max(h * 0.06, c_h * 1.15):
        return False
    if c_l12 > 1e-3:
        ratio = d_l12 / c_l12
        if not (0.84 <= ratio <= 1.19):
            return False
    return True


def _estimate_hand_masked_se2(
    prev_gray: np.ndarray,
    gray: np.ndarray,
    active_quad: List[List[float]],
    prev_hand_excl: Optional[np.ndarray],
    cur_hand_excl: Optional[np.ndarray],
) -> Optional[Tuple[float, float, float]]:
    """Estimate pure rigid SE(2) motion (dcx, dcy, dtheta_rad) of the neck excluding hand pixels."""
    h, w = gray.shape[:2]
    cx, cy, theta, l_12, h_nut, h_12, ns = decompose_rigid_quad(active_quad)
    # Slightly expanded neck mask so corners near frets/bindings stay included even if hands sit mid-neck
    exp_quad = compose_rigid_quad(cx, cy, theta, l_12 * 1.18, h_nut * 1.25, h_12 * 1.25, ns)
    neck_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(neck_mask, np.array(exp_quad, dtype=np.int32), 255)
    if prev_hand_excl is not None:
        neck_mask = cv2.bitwise_and(neck_mask, cv2.bitwise_not(prev_hand_excl))
    if int(np.count_nonzero(neck_mask)) < 80:
        return None

    pts0 = cv2.goodFeaturesToTrack(
        prev_gray,
        maxCorners=64,
        qualityLevel=0.015,
        minDistance=6,
        mask=neck_mask,
    )
    if pts0 is None or len(pts0) < 6:
        return None
    pts1, status, _ = cv2.calcOpticalFlowPyrLK(
        prev_gray,
        gray,
        pts0,
        None,
        winSize=(19, 19),
        maxLevel=3,
    )
    if pts1 is None or status is None:
        return None

    ok = status.flatten() == 1
    good_old = pts0[ok].reshape(-1, 2)
    good_new = pts1[ok].reshape(-1, 2)
    if cur_hand_excl is not None and len(good_new) > 0:
        keep = []
        for px, py in good_new:
            ix, iy = int(round(px)), int(round(py))
            if 0 <= ix < w and 0 <= iy < h and cur_hand_excl[iy, ix] == 0:
                keep.append(True)
            else:
                keep.append(False)
        keep_arr = np.array(keep, dtype=bool)
        good_old = good_old[keep_arr]
        good_new = good_new[keep_arr]

    if len(good_old) < 6:
        return None

    M_af, inliers = cv2.estimateAffinePartial2D(
        good_old,
        good_new,
        method=cv2.RANSAC,
        ransacReprojThreshold=2.5,
        maxIters=400,
    )
    if M_af is None or inliers is None or int(np.sum(inliers)) < 5:
        return None

    dth = float(np.arctan2(M_af[1, 0], M_af[0, 0]))
    if abs(np.degrees(dth)) > 4.5:
        return None
    # Transform center (cx, cy) via pure rigid rotation+translation (ignore slight scale drift)
    c_new_x = float(np.cos(dth) * cx - np.sin(dth) * cy + M_af[0, 2])
    c_new_y = float(np.sin(dth) * cx + np.cos(dth) * cy + M_af[1, 2])
    dcx = c_new_x - cx
    dcy = c_new_y - cy
    if np.hypot(dcx, dcy) > max(28.0, 0.045 * max(w, h)):
        return None
    return dcx, dcy, dth


class PlanarECCAligner:
    """Subpixel planar Euclidean ECC template aligner for the rectified guitar neck (Solution 4b)."""

    TPL_W = 240
    TPL_H = 64

    def __init__(self) -> None:
        self.template: Optional[np.ndarray] = None
        self.template_score: float = -1.0

    def reset(self) -> None:
        self.template = None
        self.template_score = -1.0

    @staticmethod
    def _feat_image(gray_patch: np.ndarray) -> np.ndarray:
        gf = cv2.GaussianBlur(gray_patch.astype(np.float32) / 255.0, (5, 5), 1.4)
        gx = cv2.Sobel(gf, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gf, cv2.CV_32F, 0, 1, ksize=3)
        gmag = np.sqrt(gx * gx + gy * gy)
        gmag = gmag / max(1e-4, float(np.percentile(gmag, 98.5)))
        feat = 0.55 * gf + 0.45 * np.clip(gmag, 0.0, 1.0)
        return cv2.GaussianBlur(feat, (5, 5), 1.2).astype(np.float32)

    @classmethod
    def _canonical_rect_homography(
        cls,
        pose_quad: List[List[float]],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute image -> canonical (TPL_W x TPL_H) transform covering u in [-0.05, 1.25], v in [-0.15, 1.15]."""
        src = np.array(pose_quad, dtype=np.float32)
        u0, u1 = -0.05, 1.25
        v0, v1 = -0.15, 1.15
        def uv_to_tpl(u: float, v: float) -> List[float]:
            return [
                (u - u0) / (u1 - u0) * float(cls.TPL_W),
                (v - v0) / (v1 - v0) * float(cls.TPL_H),
            ]
        dst = np.array([uv_to_tpl(0.0, 0.0), uv_to_tpl(1.0, 0.0), uv_to_tpl(1.0, 1.0), uv_to_tpl(0.0, 1.0)], dtype=np.float32)
        H_img_to_tpl = cv2.getPerspectiveTransform(src, dst)
        H_tpl_to_img = cv2.getPerspectiveTransform(dst, src)
        return H_img_to_tpl, H_tpl_to_img

    def maybe_set_template(
        self,
        gray: np.ndarray,
        pose_quad: List[List[float]],
        hand_excl_mask: Optional[np.ndarray] = None,
        quality: float = 0.8,
        force: bool = False,
    ) -> bool:
        h, w = gray.shape[:2]
        H_i2t, _ = self._canonical_rect_homography(pose_quad)
        valid_src = np.full((h, w), 255, dtype=np.uint8)
        if hand_excl_mask is not None:
            valid_src = cv2.bitwise_and(valid_src, cv2.bitwise_not(hand_excl_mask))
        valid_tpl = cv2.warpPerspective(valid_src, H_i2t, (self.TPL_W, self.TPL_H), flags=cv2.INTER_NEAREST)
        vis_frac = float(np.count_nonzero(valid_tpl)) / float(self.TPL_W * self.TPL_H)
        if not force and (vis_frac < 0.30 or (self.template is not None and quality * vis_frac <= self.template_score * 1.15)):
            return False
        patch = cv2.warpPerspective(gray, H_i2t, (self.TPL_W, self.TPL_H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        self.template = self._feat_image(patch)
        self.template_score = float(quality * vis_frac)
        return True

    def align(
        self,
        gray: np.ndarray,
        pred_quad: List[List[float]],
        hand_excl_mask: Optional[np.ndarray] = None,
    ) -> Optional[List[List[float]]]:
        if self.template is None:
            return None
        h, w = gray.shape[:2]
        H_i2t, H_t2i = self._canonical_rect_homography(pred_quad)
        valid_src = np.zeros((h, w), dtype=np.uint8)
        cv2.rectangle(valid_src, (4, 4), (max(5, w - 5), max(5, h - 5)), 255, -1)
        if hand_excl_mask is not None:
            valid_src = cv2.bitwise_and(valid_src, cv2.bitwise_not(hand_excl_mask))
        valid_tpl = cv2.warpPerspective(valid_src, H_i2t, (self.TPL_W, self.TPL_H), flags=cv2.INTER_NEAREST)
        if int(np.count_nonzero(valid_tpl)) < int(0.25 * self.TPL_W * self.TPL_H):
            return None

        cur_patch = cv2.warpPerspective(gray, H_i2t, (self.TPL_W, self.TPL_H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        cur_feat = self._feat_image(cur_patch)

        warp = np.eye(2, 3, dtype=np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 25, 1e-3)
        try:
            cc, warp_out = cv2.findTransformECC(
                self.template,
                cur_feat,
                warp,
                cv2.MOTION_EUCLIDEAN,
                criteria,
                valid_tpl,
                5,
            )
        except cv2.error:
            return None

        if not np.isfinite(cc) or cc < 0.45:
            return None

        du = float(warp_out[0, 2])
        dv = float(warp_out[1, 2])
        dth_tpl = float(np.degrees(np.arctan2(warp_out[1, 0], warp_out[0, 0])))
        if abs(du) > 14.0 or abs(dv) > 8.0 or abs(dth_tpl) > 3.5:
            return None

        # Map canonical quad corners through warp_out -> image space
        tpl_corners = np.array([
            [(0.05 / 1.30) * self.TPL_W, (0.15 / 1.30) * self.TPL_H],
            [(1.05 / 1.30) * self.TPL_W, (0.15 / 1.30) * self.TPL_H],
            [(1.05 / 1.30) * self.TPL_W, (1.15 / 1.30) * self.TPL_H],
            [(0.05 / 1.30) * self.TPL_W, (1.15 / 1.30) * self.TPL_H],
        ], dtype=np.float32)
        ones = np.ones((4, 1), dtype=np.float32)
        warped_tpl = (warp_out @ np.hstack([tpl_corners, ones]).T).T.reshape(1, 4, 2)
        img_corners = cv2.perspectiveTransform(warped_tpl, H_t2i)[0]
        if not np.all(np.isfinite(img_corners)):
            return None
        return [[float(p[0]), float(p[1])] for p in img_corners]


class _QuadKalmanFilter:
    """6-state rigid pose Kalman filter [cx, cy, theta_rad, vx, vy, omega] (constant size)."""

    def __init__(self) -> None:
        self.x = np.zeros(6, dtype=np.float64)
        self.P = np.eye(6, dtype=np.float64) * 10.0
        self.initialized = False
        self.dims: Optional[Tuple[float, float, float, float]] = None  # (L_12, H_nut, H_12, normal_sign)

    def reset(self) -> None:
        self.initialized = False
        self.dims = None

    def predict(self, flow_delta: Optional[Tuple[float, float, float]] = None) -> Optional[List[List[float]]]:
        if not self.initialized or self.dims is None:
            return None
        F = np.eye(6, dtype=np.float64)
        if flow_delta is not None:
            self.x[0] += flow_delta[0]
            self.x[1] += flow_delta[1]
            self.x[2] += flow_delta[2]
            self.x[3] = 0.5 * self.x[3] + 0.5 * flow_delta[0]
            self.x[4] = 0.5 * self.x[4] + 0.5 * flow_delta[1]
            self.x[5] = 0.5 * self.x[5] + 0.5 * flow_delta[2]
        else:
            F[0, 3] = 1.0
            F[1, 4] = 1.0
            F[2, 5] = 1.0
            self.x = F @ self.x
        Q = np.diag([2.0, 2.0, 4e-4, 1.0, 1.0, 2e-4])
        self.P = F @ self.P @ F.T + Q
        return compose_rigid_quad(self.x[0], self.x[1], self.x[2], *self.dims)

    def update(self, quad: List[List[float]], lock_dims: bool = False) -> List[List[float]]:
        cx, cy, th, l12, hn, h12, ns = decompose_rigid_quad(quad)
        if not self.initialized or self.dims is None:
            self.x = np.array([cx, cy, th, 0.0, 0.0, 0.0], dtype=np.float64)
            self.P = np.eye(6, dtype=np.float64) * 10.0
            self.dims = (l12, hn, h12, ns)
            self.initialized = True
            return compose_rigid_quad(cx, cy, th, *self.dims)

        if not lock_dims:
            ol12, ohn, oh12, ons = self.dims
            self.dims = (
                0.85 * ol12 + 0.15 * l12,
                0.85 * ohn + 0.15 * hn,
                0.85 * oh12 + 0.15 * h12,
                ons,
            )

        # Unwrap angle relative to current state
        th_u = self.x[2] + _wrap_angle_rad(th - self.x[2])
        z = np.array([cx, cy, th_u], dtype=np.float64)
        H = np.zeros((3, 6), dtype=np.float64)
        H[0, 0] = 1.0
        H[1, 1] = 1.0
        H[2, 2] = 1.0
        R = np.diag([9.0, 9.0, 1.5e-3])
        y = z - H @ self.x
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(6, dtype=np.float64) - K @ H) @ self.P
        return compose_rigid_quad(self.x[0], self.x[1], self.x[2], *self.dims)


class FretboardTracker:
    """Tracks the fretboard quad across shots using Neural CLIPSeg + KP4 + Hand-Masked SE(2) + ECC."""

    def __init__(
        self,
        manual_quad: Optional[List[List[float]]] = None,
        ref_fret: int = 12,
        neural_segmenter: Optional[Any] = None,
        corner_detector: Optional[Any] = None,
        yolo_detector: Optional[Any] = None,
        guitar_type: Optional[str] = None,
    ) -> None:
        self.manual_quad = manual_quad
        self.ref_fret = ref_fret
        self.neural_segmenter = neural_segmenter
        self.corner_detector = corner_detector
        # 실제 기타 이미지 학습 YOLO 검출/4점 포즈/OBB 앙상블 검출기
        self.yolo_detector = yolo_detector
        self.guitar_type = guitar_type
        self.active_quad: Optional[List[List[float]]] = manual_quad
        self.active_max_u_end: Optional[float] = None
        self.visibility: str = "full" if manual_quad is not None else "none"
        self.partial_12tet: bool = False
        self.fretboard_confidence: float = 1.0 if manual_quad is not None else 0.0
        self.shot_id: int = 0
        self.prev_gray: Optional[np.ndarray] = None
        self.prev_small_gray: Optional[np.ndarray] = None
        self.prev_hand_excl: Optional[np.ndarray] = None
        self.prev_hist: Optional[np.ndarray] = None
        self.locked_nut_on_right: Optional[bool] = None
        self.baseline_edge_energy: Optional[float] = None
        self.consensus_span12: Optional[float] = None
        self.consensus_quad: Optional[List[List[float]]] = None
        self._shot_spans: List[float] = []
        self._shot_votes: List[bool] = []
        self._shot_max_u_ends: List[float] = []
        self._cached_neural: Optional[Dict[str, Any]] = None
        self._last_neural_frame: int = -999
        self._cached_yolo: Optional[Dict[str, Any]] = None
        self._last_yolo_frame: int = -999
        self._low_energy_streak: int = 0
        self._kalman = _QuadKalmanFilter()
        self._ecc = PlanarECCAligner()
        self.prev_mean_gray: float = 0.0
        self._frame_idx: int = 0
        self.last_se2_delta: Optional[Tuple[float, float, float]] = None

    @staticmethod
    def _quad_dims(quad: List[List[float]]) -> Tuple[float, float]:
        w0 = float(np.hypot(quad[1][0] - quad[0][0], quad[1][1] - quad[0][1]))
        h0 = float(np.hypot(quad[3][0] - quad[0][0], quad[3][1] - quad[0][1]))
        return w0, h0

    @staticmethod
    def _normalize_span(quad: List[List[float]], target_span12: float) -> List[List[float]]:
        cx, cy, th, _l12, hn, h12, ns = decompose_rigid_quad(quad)
        return compose_rigid_quad(cx, cy, th, target_span12, hn, h12, ns)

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
        self.active_max_u_end = None
        self.baseline_edge_energy = None
        self.locked_nut_on_right = None
        self.consensus_span12 = None
        self.consensus_quad = None
        self.partial_12tet = False
        self.fretboard_confidence = 0.0
        self._shot_spans = []
        self._shot_votes = []
        self._shot_max_u_ends = []
        self._cached_neural = None
        self._last_neural_frame = -999
        self._cached_yolo = None
        self._last_yolo_frame = -999
        self._low_energy_streak = 0
        self.last_se2_delta = None
        self._kalman.reset()
        self._ecc.reset()

    def _record_shot_detection(self, det: Dict[str, Any]) -> None:
        det_quad = det.get("quad")
        if det_quad is None:
            return
        if det.get("max_u_end") is not None:
            mu = float(det["max_u_end"])
            self._shot_max_u_ends.append(mu)
            self.active_max_u_end = float(np.median(self._shot_max_u_ends))
        if det["visibility"] == "full" or det.get("partial_12tet", False):
            self._shot_votes.append(bool(det.get("nut_on_right", False)))
            if self.locked_nut_on_right is None and len(self._shot_votes) >= 3:
                self.locked_nut_on_right = sum(1 for v in self._shot_votes if v) > (len(self._shot_votes) / 2.0)
            w_d, _ = self._quad_dims(det_quad)
            if w_d > 10.0:
                self._shot_spans.append(w_d)
                if self.consensus_span12 is None and len(self._shot_spans) >= 3:
                    self.consensus_span12 = float(np.percentile(self._shot_spans, 60))

    def _get_yolo_prior(
        self,
        frame_bgr: np.ndarray,
        fretting_hand_xy: Optional[Tuple[float, float]] = None,
        picking_hand_xy: Optional[Tuple[float, float]] = None,
        force: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """실제 기타 이미지 YOLO 지판 검출 결과를 주기적(기본 6프레임 간격) 또는 컷 전환 시 갱신한다."""
        if self.yolo_detector is None or not getattr(self.yolo_detector, "ready", False):
            return None
        if force or self._cached_yolo is None or (self._frame_idx - self._last_yolo_frame) >= 6:
            self._cached_yolo = self.yolo_detector.detect_fretboard(
                frame_bgr,
                fretting_pt_xy=fretting_hand_xy,
                picking_pt_xy=picking_hand_xy,
                force_nut_on_right=self.locked_nut_on_right,
            )
            self._last_yolo_frame = self._frame_idx
        return self._cached_yolo

    def _get_neural_prior(
        self,
        frame_bgr: np.ndarray,
        fretting_hand_xy: Optional[Tuple[float, float]] = None,
        picking_hand_xy: Optional[Tuple[float, float]] = None,
        force: bool = False,
    ) -> Optional[Dict[str, Any]]:
        if self.neural_segmenter is None or not getattr(self.neural_segmenter, "ready", False):
            return None
        if force or self._cached_neural is None or (self._frame_idx - self._last_neural_frame) >= 18:
            self._cached_neural = self.neural_segmenter.segment_guitar(
                frame_bgr,
                fretting_pt_xy=fretting_hand_xy,
                picking_pt_xy=picking_hand_xy,
            )
            self._last_neural_frame = self._frame_idx
        return self._cached_neural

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

        for s_idx, item in enumerate(frames_and_hints):
            frame_bgr = item[0]
            hints = item[1] if len(item) > 1 else None
            hint_pts = item[2] if len(item) > 2 else None
            fretting_xy = item[3] if len(item) > 3 else None
            picking_xy = item[4] if len(item) > 4 else None
            neural_p = item[5] if len(item) > 5 else None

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
                    break
            prev_hist = hist
            prev_small = small_g
            prev_mean = mean_g

            if neural_p is None and self.neural_segmenter is not None and getattr(self.neural_segmenter, "ready", False) and s_idx < 5:
                neural_p = self.neural_segmenter.segment_guitar(
                    frame_bgr,
                    fretting_pt_xy=fretting_xy,
                    picking_pt_xy=picking_xy,
                )

            yolo_p = None
            if self.yolo_detector is not None and getattr(self.yolo_detector, "ready", False):
                yolo_p = self.yolo_detector.detect_fretboard(
                    frame_bgr,
                    fretting_pt_xy=fretting_xy,
                    picking_pt_xy=picking_xy,
                )

            det = detect_fretboard_frame(
                frame_bgr,
                hand_hint_ys=hints,
                hand_hint_pts=hint_pts,
                fretting_hand_xy=fretting_xy,
                picking_hand_xy=picking_xy,
                neural_prior=neural_p,
                corner_detector=self.corner_detector,
                yolo_prior=yolo_p,
                guitar_type=self.guitar_type,
            )
            if (det["visibility"] == "full" or det.get("partial_12tet", False)) and det["quad"] is not None:
                dets.append(det)
                votes.append(bool(det.get("nut_on_right", False)))
                if det.get("max_u_end") is not None:
                    self._shot_max_u_ends.append(float(det["max_u_end"]))
                if neural_p is not None and self._cached_neural is None:
                    self._cached_neural = neural_p

        if votes:
            right_votes = sum(1 for v in votes if v)
            self.locked_nut_on_right = right_votes > (len(votes) / 2.0)
            matching = [
                d for d in dets if bool(d.get("nut_on_right", False)) == self.locked_nut_on_right
            ]
            if matching:
                params = [decompose_rigid_quad(d["quad"]) for d in matching]
                l12_med = float(np.median([p[3] for p in params]))
                hn_med = float(np.median([p[4] for p in params]))
                h12_med = float(np.median([p[5] for p in params]))
                cx_med = float(np.median([p[0] for p in params]))
                cy_med = float(np.median([p[1] for p in params]))
                th_med = float(np.median(np.unwrap([p[2] for p in params])))
                ns_med = 1.0 if sum(p[6] for p in params) >= 0.0 else -1.0
                self.consensus_span12 = l12_med
                self.consensus_quad = compose_rigid_quad(cx_med, cy_med, th_med, l12_med, hn_med, h12_med, ns_med)
                self.active_quad = self._kalman.update([list(pt) for pt in self.consensus_quad], lock_dims=True)
                end_us = [float(d["max_u_end"]) for d in matching if d.get("max_u_end") is not None]
                if end_us:
                    self.active_max_u_end = float(np.median(end_us))
                partial_votes = sum(1 for d in matching if d.get("partial_12tet", False))
                self.partial_12tet = partial_votes > (len(matching) / 2.0)
                self.visibility = "partial" if self.partial_12tet else "full"
                self.fretboard_confidence = float(np.mean([d.get("confidence", 0.6) for d in matching]))

    def update(
        self,
        frame_bgr: np.ndarray,
        hand_hint_ys: Optional[List[float]] = None,
        hand_hint_pts: Optional[List[Any]] = None,
        fretting_hand_xy: Optional[Tuple[float, float]] = None,
        picking_hand_xy: Optional[Tuple[float, float]] = None,
        neural_prior: Optional[Dict[str, Any]] = None,
        hand_polygons: Optional[List[List[Tuple[float, float]]]] = None,
    ) -> Dict[str, Any]:
        self._frame_idx += 1
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]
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

        hand_excl = _build_hand_exclusion_mask((h, w), hand_polygons)
        self.last_se2_delta = None

        if mean_g < 12.0 and self.manual_quad is None:
            self.prev_gray = gray
            self.prev_hand_excl = hand_excl
            return {
                "visibility": "none",
                "partial_12tet": False,
                "shot_id": self.shot_id,
                "is_cut": False,
                "quad": None,
                "grid": None,
                "confidence": 0.0,
                "se2_delta": None,
            }

        if is_cut:
            self.shot_id += 1
            if self.manual_quad is None:
                self._reset_shot_state()

        if self.manual_quad is None:
            if neural_prior is None:
                neural_prior = self._get_neural_prior(
                    frame_bgr,
                    fretting_hand_xy=fretting_hand_xy,
                    picking_hand_xy=picking_hand_xy,
                    force=(is_cut or self.active_quad is None),
                )

        # Solution 2: Hand-masked pure rigid SE(2) optical flow
        flow_delta: Optional[Tuple[float, float, float]] = None
        flow_ok = False
        if not is_cut and self.active_quad is not None and self.prev_gray is not None:
            flow_delta = _estimate_hand_masked_se2(
                self.prev_gray,
                gray,
                self.active_quad,
                self.prev_hand_excl,
                hand_excl,
            )
            if flow_delta is not None:
                self.last_se2_delta = flow_delta
                self.active_quad = self._kalman.predict(flow_delta=flow_delta)
                flow_ok = True
            else:
                self._kalman.predict(flow_delta=None)
        else:
            self._kalman.predict(flow_delta=None)

        # Solution 4b: Subpixel Planar ECC Template Alignment (rigid EUCLIDEAN, hand-masked)
        ecc_ok = False
        if not is_cut and self.active_quad is not None:
            ecc_quad = self._ecc.align(gray, self.active_quad, hand_excl_mask=hand_excl)
            if ecc_quad is not None and _passes_temporal_gate(self.active_quad, ecc_quad, w, h):
                self.active_quad = self._kalman.update(ecc_quad, lock_dims=True)
                ecc_ok = True

        if self.manual_quad is None:
            if self.active_quad is None:
                yolo_p = self._get_yolo_prior(
                    frame_bgr,
                    fretting_hand_xy=fretting_hand_xy,
                    picking_hand_xy=picking_hand_xy,
                    force=True,
                )
                det = detect_fretboard_frame(
                    frame_bgr,
                    hand_hint_ys=hand_hint_ys,
                    force_nut_on_right=self.locked_nut_on_right,
                    hand_hint_pts=hand_hint_pts,
                    fretting_hand_xy=fretting_hand_xy,
                    picking_hand_xy=picking_hand_xy,
                    neural_prior=neural_prior,
                    corner_detector=self.corner_detector,
                    yolo_prior=yolo_p,
                    guitar_type=self.guitar_type,
                )
                self.visibility = det["visibility"]
                self.partial_12tet = bool(det.get("partial_12tet", False))
                self.fretboard_confidence = float(det.get("confidence", 0.0))
                det_quad = det["quad"]
                if det_quad is not None and (det["visibility"] == "full" or self.partial_12tet):
                    self._record_shot_detection(det)
                elif det_quad is None and self.consensus_quad is not None and not is_cut and self.shot_id == 0:
                    det_quad = [list(pt) for pt in self.consensus_quad]
                    self.visibility = "partial" if self.partial_12tet else "full"
                    self.fretboard_confidence = max(0.35, self.fretboard_confidence)
                if det_quad is not None:
                    self.active_quad = self._kalman.update(det_quad, lock_dims=False)
                    self._ecc.maybe_set_template(gray, self.active_quad, hand_excl_mask=hand_excl, quality=self.fretboard_confidence)
                else:
                    self.active_quad = None
            else:
                cur_energy = self._quad_edge_energy(gray, self.active_quad)
                if self.baseline_edge_energy is None and cur_energy > 2.0:
                    self.baseline_edge_energy = cur_energy
                energy_ok = (
                    self.baseline_edge_energy is None
                    or cur_energy >= 0.30 * self.baseline_edge_energy
                )
                if energy_ok:
                    self._low_energy_streak = 0
                else:
                    self._low_energy_streak += 1

                # Solution 1: Stop blind every-3-frame global jumps!
                # Only run local_roi / YOLO verification every 8 frames when tracking is healthy.
                if is_cut or self._low_energy_streak >= 3:
                    yolo_p = self._get_yolo_prior(
                        frame_bgr,
                        fretting_hand_xy=fretting_hand_xy,
                        picking_hand_xy=picking_hand_xy,
                        force=True,
                    )
                    det = detect_fretboard_frame(
                        frame_bgr,
                        hand_hint_ys=hand_hint_ys,
                        force_nut_on_right=self.locked_nut_on_right,
                        hand_hint_pts=hand_hint_pts,
                        fretting_hand_xy=fretting_hand_xy,
                        picking_hand_xy=picking_hand_xy,
                        neural_prior=neural_prior,
                        prior_quad=None if is_cut else self.active_quad,
                        corner_detector=self.corner_detector,
                        yolo_prior=yolo_p,
                        guitar_type=self.guitar_type,
                    )
                    if det["visibility"] != "none" and det["quad"] is not None:
                        det_quad = det["quad"]
                        if is_cut or _passes_temporal_gate(self.active_quad, det_quad, w, h):
                            self.visibility = det["visibility"]
                            self.partial_12tet = bool(det.get("partial_12tet", False))
                            self.fretboard_confidence = float(det.get("confidence", 0.5))
                            self._record_shot_detection(det)
                            self.active_quad = self._kalman.update(det_quad, lock_dims=not is_cut)
                            self._low_energy_streak = 0
                            self._ecc.maybe_set_template(gray, self.active_quad, hand_excl_mask=hand_excl, quality=self.fretboard_confidence)
                elif (not flow_ok and not ecc_ok) or (self._frame_idx % 8 == 0):
                    yolo_p = self._get_yolo_prior(
                        frame_bgr,
                        fretting_hand_xy=fretting_hand_xy,
                        picking_hand_xy=picking_hand_xy,
                        force=(self._frame_idx % 8 == 0),
                    )
                    det = detect_fretboard_frame(
                        frame_bgr,
                        hand_hint_ys=hand_hint_ys,
                        force_nut_on_right=self.locked_nut_on_right,
                        hand_hint_pts=hand_hint_pts,
                        fretting_hand_xy=fretting_hand_xy,
                        picking_hand_xy=picking_hand_xy,
                        neural_prior=neural_prior,
                        prior_quad=self.active_quad,
                        corner_detector=self.corner_detector,
                        yolo_prior=yolo_p,
                        guitar_type=self.guitar_type,
                    )
                    det_p12 = bool(det.get("partial_12tet", False))
                    if (det["visibility"] == "full" or det_p12) and det["quad"] is not None:
                        det_quad = det["quad"]
                        if _passes_temporal_gate(self.active_quad, det_quad, w, h):
                            self.visibility = det["visibility"]
                            self.partial_12tet = det_p12
                            self.fretboard_confidence = float(det.get("confidence", self.fretboard_confidence))
                            self._record_shot_detection(det)
                            self.active_quad = self._kalman.update(det_quad, lock_dims=True)
                            self._ecc.maybe_set_template(gray, self.active_quad, hand_excl_mask=hand_excl, quality=self.fretboard_confidence)

        self.prev_gray = gray
        self.prev_hand_excl = hand_excl
        if self.active_quad is not None and self.baseline_edge_energy is None:
            e = self._quad_edge_energy(gray, self.active_quad)
            if e > 2.0:
                self.baseline_edge_energy = e

        grid = None
        if self.active_quad is not None:
            grid = build_grid_from_quad(
                self.active_quad,
                ref_fret=self.ref_fret,
                max_u_end=self.active_max_u_end,
            )

        return {
            "visibility": self.visibility,
            "partial_12tet": self.partial_12tet,
            "shot_id": self.shot_id,
            "is_cut": is_cut,
            "quad": self.active_quad,
            "max_u_end": self.active_max_u_end,
            "grid": grid,
            "confidence": self.fretboard_confidence,
            "se2_delta": self.last_se2_delta,
        }


def _rts_smooth_6state(
    meas_xyth: List[Optional[Tuple[float, float, float]]],
    flow_deltas: List[Optional[Tuple[float, float, float]]],
    anchor_idx: Optional[int] = None,
    anchor_xyth: Optional[Tuple[float, float, float]] = None,
) -> List[Tuple[float, float, float]]:
    """6-state [cx, cy, theta, vx, vy, omega] Forward Kalman + Backward Rauch-Tung-Striebel Smoother."""
    n = len(meas_xyth)
    if n == 0:
        return []
    first_valid = next((m for m in meas_xyth if m is not None), anchor_xyth)
    if first_valid is None:
        return []

    x = np.array([first_valid[0], first_valid[1], first_valid[2], 0.0, 0.0, 0.0], dtype=np.float64)
    P = np.eye(6, dtype=np.float64) * 12.0
    H = np.zeros((3, 6), dtype=np.float64)
    H[0, 0] = 1.0
    H[1, 1] = 1.0
    H[2, 2] = 1.0
    R_def = np.diag([14.0, 14.0, 2.2e-3])
    R_anc = np.diag([1e-4, 1e-4, 1e-6])
    Q = np.diag([1.2, 1.2, 2.5e-4, 0.6, 0.6, 1.2e-4])

    xs_pred: List[np.ndarray] = []
    Ps_pred: List[np.ndarray] = []
    xs_post: List[np.ndarray] = []
    Ps_post: List[np.ndarray] = []
    Fs: List[np.ndarray] = []

    for i in range(n):
        if i == 0:
            x_pr = x.copy()
            P_pr = P.copy()
            F_i = np.eye(6, dtype=np.float64)
        else:
            fd = flow_deltas[i]
            F_i = np.eye(6, dtype=np.float64)
            if fd is not None:
                x_pr = xs_post[i - 1].copy()
                x_pr[0] += fd[0]
                x_pr[1] += fd[1]
                x_pr[2] += fd[2]
                x_pr[3] = fd[0]
                x_pr[4] = fd[1]
                x_pr[5] = fd[2]
            else:
                F_i[0, 3] = 1.0
                F_i[1, 4] = 1.0
                F_i[2, 5] = 1.0
                x_pr = F_i @ xs_post[i - 1]
            P_pr = F_i @ Ps_post[i - 1] @ F_i.T + Q

        m = anchor_xyth if (anchor_idx is not None and i == anchor_idx and anchor_xyth is not None) else meas_xyth[i]
        if m is not None:
            th_u = x_pr[2] + _wrap_angle_rad(m[2] - x_pr[2])
            z = np.array([m[0], m[1], th_u], dtype=np.float64)
            R = R_anc if (anchor_idx is not None and i == anchor_idx) else R_def
            y = z - H @ x_pr
            S = H @ P_pr @ H.T + R
            K = P_pr @ H.T @ np.linalg.inv(S)
            x_po = x_pr + K @ y
            P_po = (np.eye(6, dtype=np.float64) - K @ H) @ P_pr
        else:
            x_po = x_pr.copy()
            P_po = P_pr.copy()

        Fs.append(F_i)
        xs_pred.append(x_pr)
        Ps_pred.append(P_pr)
        xs_post.append(x_po)
        Ps_post.append(P_po)

    # Backward RTS pass
    xs_sm: List[np.ndarray] = [arr.copy() for arr in xs_post]
    for i in range(n - 2, -1, -1):
        F_nxt = Fs[i + 1]
        P_nxt_pr = Ps_pred[i + 1] + np.eye(6, dtype=np.float64) * 1e-8
        C = Ps_post[i] @ F_nxt.T @ np.linalg.inv(P_nxt_pr)
        diff = xs_sm[i + 1] - xs_pred[i + 1]
        xs_sm[i] = xs_post[i] + C @ diff

    return [(float(st[0]), float(st[1]), float(st[2])) for st in xs_sm]


def stabilize_shot_trajectories(
    records: List[Dict[str, Any]],
    ref_fret: int = 12,
    manual_quad: Optional[List[List[float]]] = None,
    manual_anchor_idx: Optional[int] = None,
) -> None:
    """Solution 3: Offline 2-Pass Global Optimization (constant rigid size lock + Hampel + RTS smoother)."""
    if not records:
        return

    shot_groups: Dict[int, List[int]] = {}
    for idx, rec in enumerate(records):
        sid = int(rec.get("shot_id", 0))
        shot_groups.setdefault(sid, []).append(idx)

    anchor_shot_id = int(records[manual_anchor_idx].get("shot_id", 0)) if (
        manual_quad is not None and manual_anchor_idx is not None and 0 <= manual_anchor_idx < len(records)
    ) else None

    for sid, idxs in shot_groups.items():
        valid_params: List[Tuple[float, float, float, float, float, float, float]] = []
        valid_weights: List[float] = []
        raw_poses: List[Optional[Tuple[float, float, float]]] = []
        flow_deltas: List[Optional[Tuple[float, float, float]]] = []

        for idx in idxs:
            rec = records[idx]
            q = rec.get("raw_quad")
            flow_deltas.append(rec.get("se2_delta"))
            if q is not None and len(q) == 4:
                p = decompose_rigid_quad(q)
                valid_params.append(p)
                valid_weights.append(max(0.1, float(rec.get("confidence", 0.5))))
                raw_poses.append((p[0], p[1], p[2]))
            else:
                raw_poses.append(None)

        if not valid_params and not (manual_quad is not None and sid == anchor_shot_id):
            continue

        # 1. Constant Rigid Size Lock per shot (0.00% box size variance!)
        if manual_quad is not None and sid == anchor_shot_id:
            m_cx, m_cy, m_th, l12_lock, hn_lock, h12_lock, ns_lock = decompose_rigid_quad(manual_quad)
            local_anchor = idxs.index(manual_anchor_idx) if manual_anchor_idx in idxs else None
            anchor_xyth: Optional[Tuple[float, float, float]] = (m_cx, m_cy, m_th)
        else:
            l12_lock = float(np.median([p[3] for p in valid_params]))
            hn_lock = float(np.median([p[4] for p in valid_params]))
            h12_lock = float(np.median([p[5] for p in valid_params]))
            ns_lock = 1.0 if sum(p[6] for p in valid_params) >= 0.0 else -1.0
            local_anchor = None
            anchor_xyth = None

        # 2. Hampel outlier rejection on rolling 7-frame window (cx, cy)
        filtered_poses = list(raw_poses)
        n_loc = len(filtered_poses)
        for li in range(n_loc):
            if local_anchor is not None and li == local_anchor:
                continue
            cur = filtered_poses[li]
            if cur is None:
                continue
            win = [
                filtered_poses[j]
                for j in range(max(0, li - 3), min(n_loc, li + 4))
                if filtered_poses[j] is not None
            ]
            if len(win) < 4:
                continue
            med_x = float(np.median([w[0] for w in win]))
            med_y = float(np.median([w[1] for w in win]))
            mad_x = max(3.0, float(np.median([abs(w[0] - med_x) for w in win])))
            mad_y = max(3.0, float(np.median([abs(w[1] - med_y) for w in win])))
            if abs(cur[0] - med_x) > 3.5 * mad_x or abs(cur[1] - med_y) > 3.5 * mad_y:
                filtered_poses[li] = None

        # 3. Forward-Backward RTS Smoother
        smoothed = _rts_smooth_6state(
            filtered_poses,
            flow_deltas,
            anchor_idx=local_anchor,
            anchor_xyth=anchor_xyth,
        )
        if len(smoothed) != n_loc:
            continue

        # 4. Reconstruct exact rigid quads & Homography grids (with shot-locked fretboard end clipping)
        shot_end_us = [
            float(records[idx]["max_u_end"])
            for idx in idxs
            if records[idx].get("max_u_end") is not None
        ]
        max_u_end_lock: Optional[float] = float(np.median(shot_end_us)) if shot_end_us else None
        for li, idx in enumerate(idxs):
            rec = records[idx]
            cx_s, cy_s, th_s = smoothed[li]
            quad_s = compose_rigid_quad(cx_s, cy_s, th_s, l12_lock, hn_lock, h12_lock, ns_lock)
            rec["quad"] = quad_s
            rec["max_u_end"] = max_u_end_lock
            rec["grid"] = build_grid_from_quad(quad_s, ref_fret=ref_fret, max_u_end=max_u_end_lock)
            if rec.get("visibility") == "none" and rec.get("raw_quad") is None:
                rec["visibility"] = "partial"


def track_anchored_shot_bidirectional(
    grays: List[np.ndarray],
    hand_excl_masks: List[np.ndarray],
    anchor_idx: int,
    manual_quad: List[List[float]],
    ref_fret: int = 12,
) -> List[Dict[str, Any]]:
    """Solution 5: Lock manual_quad dimensions at anchor_idx and track rigid SE(2) forward & backward."""
    n = len(grays)
    if n == 0:
        return []
    anchor_idx = max(0, min(n - 1, int(anchor_idx)))
    cx0, cy0, th0, l12_lock, hn_lock, h12_lock, ns_lock = decompose_rigid_quad(manual_quad)
    dims = (l12_lock, hn_lock, h12_lock, ns_lock)

    ecc = PlanarECCAligner()
    ecc.maybe_set_template(grays[anchor_idx], manual_quad, hand_excl_mask=hand_excl_masks[anchor_idx], quality=1.0, force=True)

    records: List[Dict[str, Any]] = [
        {
            "shot_id": 0,
            "visibility": "full",
            "partial_12tet": False,
            "confidence": 1.0,
            "raw_quad": None,
            "se2_delta": None,
        }
        for _ in range(n)
    ]
    records[anchor_idx]["raw_quad"] = [list(pt) for pt in manual_quad]

    # Forward pass: anchor_idx + 1 -> n - 1
    cur_q = compose_rigid_quad(cx0, cy0, th0, *dims)
    for i in range(anchor_idx + 1, n):
        fd = _estimate_hand_masked_se2(grays[i - 1], grays[i], cur_q, hand_excl_masks[i - 1], hand_excl_masks[i])
        if fd is not None:
            cx, cy, th, *_ = decompose_rigid_quad(cur_q)
            cur_q = compose_rigid_quad(cx + fd[0], cy + fd[1], th + fd[2], *dims)
            records[i]["se2_delta"] = fd
        ecc_q = ecc.align(grays[i], cur_q, hand_excl_mask=hand_excl_masks[i])
        if ecc_q is not None:
            cur_q = project_quad_to_rigid_dims(ecc_q, *dims)
        records[i]["raw_quad"] = cur_q

    # Backward pass: anchor_idx - 1 -> 0
    cur_q = compose_rigid_quad(cx0, cy0, th0, *dims)
    for i in range(anchor_idx - 1, -1, -1):
        # Flow from i+1 -> i is reverse step
        fd_rev = _estimate_hand_masked_se2(grays[i + 1], grays[i], cur_q, hand_excl_masks[i + 1], hand_excl_masks[i])
        if fd_rev is not None:
            cx, cy, th, *_ = decompose_rigid_quad(cur_q)
            cur_q = compose_rigid_quad(cx + fd_rev[0], cy + fd_rev[1], th + fd_rev[2], *dims)
            # Store forward-time delta for RTS smoother: x[i+1] - x[i] ≈ -fd_rev
            records[i + 1]["se2_delta"] = (-fd_rev[0], -fd_rev[1], -fd_rev[2])
        ecc_q = ecc.align(grays[i], cur_q, hand_excl_mask=hand_excl_masks[i])
        if ecc_q is not None:
            cur_q = project_quad_to_rigid_dims(ecc_q, *dims)
        records[i]["raw_quad"] = cur_q

    stabilize_shot_trajectories(
        records,
        ref_fret=ref_fret,
        manual_quad=manual_quad,
        manual_anchor_idx=anchor_idx,
    )
    return records
