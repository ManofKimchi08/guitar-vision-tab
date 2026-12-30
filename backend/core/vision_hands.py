"""MediaPipe HandLandmarker (1.4.0 Tasks API) wrapper for fretting & picking hands.

Includes multimodal anatomical hand-role disambiguation (Pose arm chain + CLIPSeg
neural neck/body overlap + wrist-supination posture + homography u-coordinate) and
3D world-landmark finger curl estimation.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions  # type: ignore
from mediapipe.tasks.python.vision import (  # type: ignore
    HandLandmarker,
    HandLandmarkerOptions,
    RunningMode,
)

from .vision_fretboard import project_point_to_fretboard

logger = logging.getLogger(__name__)

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "hand_landmarker.task"

# MediaPipe 21-landmark fingertip indices -> guitar finger number (1=index..4=pinky)
FINGERTIP_MAP: Dict[int, int] = {8: 1, 12: 2, 16: 3, 20: 4}
FINGER_JOINTS_3D: List[Tuple[int, int, int]] = [(5, 6, 7), (9, 10, 11), (13, 14, 15), (17, 18, 19)]


def _angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    ba = a - b
    bc = c - b
    denom = float(np.linalg.norm(ba) * np.linalg.norm(bc)) + 1e-8
    cos_val = float(np.clip(np.dot(ba, bc) / denom, -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_val)))


def _compute_finger_curls(world_lms: Optional[List[List[float]]]) -> Optional[List[float]]:
    """Compute normalized finger curl ratios [0=straight .. 1=tightly flexed] from 3D MCP-PIP-DIP angles."""
    if not world_lms or len(world_lms) < 21:
        return None
    curls: List[float] = []
    for a, b, c in FINGER_JOINTS_3D:
        ang = _angle_deg(
            np.array(world_lms[a], dtype=np.float32),
            np.array(world_lms[b], dtype=np.float32),
            np.array(world_lms[c], dtype=np.float32),
        )
        curls.append(float(np.clip((180.0 - ang) / 110.0, 0.0, 1.0)))
    return curls


class HandTracker:
    """Detects up to two hands via MediaPipe HandLandmarker and assigns guitar roles."""

    def __init__(self, min_confidence: float = 0.28) -> None:
        self._landmarker: Optional[HandLandmarker] = None
        if MODEL_PATH.exists():
            try:
                options = HandLandmarkerOptions(
                    base_options=BaseOptions(model_asset_buffer=MODEL_PATH.read_bytes()),
                    running_mode=RunningMode.IMAGE,
                    num_hands=2,
                    min_hand_detection_confidence=min_confidence,
                    min_hand_presence_confidence=min_confidence,
                    min_tracking_confidence=min_confidence,
                )
                self._landmarker = HandLandmarker.create_from_options(options)
            except Exception as exc:
                logger.warning("Failed to initialize MediaPipe HandLandmarker: %s", exc)

        self.prev_rh_v: Optional[float] = None
        self.prev_lh_center: Optional[Tuple[float, float]] = None
        self.prev_rh_center: Optional[Tuple[float, float]] = None

    def close(self) -> None:
        if self._landmarker is not None:
            try:
                self._landmarker.close()
            except Exception:
                pass
            self._landmarker = None

    def reset_temporal_state(self) -> None:
        """Clear hand tracking priors across camera cuts."""
        self.prev_rh_v = None
        self.prev_lh_center = None
        self.prev_rh_center = None

    def _run_mediapipe_rich(self, frame_bgr: np.ndarray) -> List[Dict[str, Any]]:
        if self._landmarker is None:
            return []
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = self._landmarker.detect(mp_img)
        hands_out: List[Dict[str, Any]] = []
        raw_lms = res.hand_landmarks or []
        raw_worlds = getattr(res, "hand_world_landmarks", None) or []
        raw_handed = getattr(res, "handedness", None) or []

        for idx, lm_list in enumerate(raw_lms):
            pts = [[float(p.x), float(p.y)] for p in lm_list]
            world_pts: Optional[List[List[float]]] = None
            if idx < len(raw_worlds) and raw_worlds[idx]:
                world_pts = [[float(p.x), float(p.y), float(p.z)] for p in raw_worlds[idx]]
            h_label: Optional[str] = None
            h_score = 0.0
            if idx < len(raw_handed) and raw_handed[idx]:
                cat = raw_handed[idx][0]
                h_label = str(getattr(cat, "category_name", "") or getattr(cat, "display_name", ""))
                h_score = float(getattr(cat, "score", 0.0) or 0.0)
            hands_out.append({
                "landmarks": pts,
                "world_landmarks": world_pts,
                "finger_curls": _compute_finger_curls(world_pts),
                "handedness_label": h_label,
                "handedness_score": h_score,
            })
        return hands_out

    def detect_raw_hands_rich(self, frame_bgr: np.ndarray) -> List[Dict[str, Any]]:
        """Run MediaPipe returning landmarks, 3D world landmarks, finger curls, and handedness."""
        return self._run_mediapipe_rich(frame_bgr)

    def detect_raw_hands(self, frame_bgr: np.ndarray) -> List[List[List[float]]]:
        """Backward-compatible wrapper returning normalized 2D landmark lists."""
        return [h["landmarks"] for h in self._run_mediapipe_rich(frame_bgr)]

    @staticmethod
    def _hand_center(pts: List[List[float]]) -> Tuple[float, float]:
        return (
            float(np.mean([p[0] for p in pts])),
            float(np.mean([p[1] for p in pts])),
        )

    @staticmethod
    def _wrist_xy(pts: List[List[float]]) -> Tuple[float, float]:
        return (float(pts[0][0]), float(pts[0][1]))

    @staticmethod
    def _sample_mask_mean(mask: Optional[np.ndarray], pts: List[List[float]], w: int, h: int) -> float:
        if mask is None:
            return 0.0
        vals: List[float] = []
        for idx in (0, 5, 8, 9, 12, 16, 20):
            px = int(np.clip(round(pts[idx][0] * w), 0, w - 1))
            py = int(np.clip(round(pts[idx][1] * h), 0, h - 1))
            y0, y1 = max(0, py - 4), min(h, py + 5)
            x0, x1 = max(0, px - 4), min(w, px + 5)
            vals.append(float(np.mean(mask[y0:y1, x0:x1])))
        return float(np.mean(vals)) if vals else 0.0

    def _score_hand_role(
        self,
        hand_obj: Dict[str, Any],
        frame_shape: Tuple[int, int],
        pose_arms: Optional[Dict[str, Tuple[float, float, float]]] = None,
        neural_seg: Optional[Dict[str, Any]] = None,
        H_img_to_norm: Optional[np.ndarray] = None,
        left_handed: bool = False,
    ) -> Tuple[float, float]:
        """Return (fretting_score, picking_score) using 4 multimodal anatomical & spatial cues."""
        h, w = frame_shape
        pts = hand_obj["landmarks"]
        fretting_score = 0.0
        picking_score = 0.0

        # Cue 1: PoseLandmarker anatomical arm chain (left_wrist=15 vs right_wrist=16)
        if pose_arms is not None:
            lw = pose_arms.get("left_wrist")
            rw = pose_arms.get("right_wrist")
            if lw and rw and lw[2] >= 0.30 and rw[2] >= 0.30:
                wx, wy = self._wrist_xy(pts)
                d_lw = float(np.hypot(wx - lw[0], wy - lw[1]))
                d_rw = float(np.hypot(wx - rw[0], wy - rw[1]))
                # For a standard right-handed player, subject's LEFT arm frets and RIGHT arm picks.
                # (In pose landmarks, "left_wrist" is ALWAYS the subject's anatomical left wrist even if mirrored!)
                d_fret = d_rw if left_handed else d_lw
                d_pick = d_lw if left_handed else d_rw
                if d_fret + 0.04 < d_pick and d_fret < 0.20:
                    fretting_score += 2.8
                elif d_pick + 0.04 < d_fret and d_pick < 0.20:
                    picking_score += 2.8

        # Cue 2: MediaPipe HandLandmarker handedness (secondary tie-breaker when Pose absent)
        h_label = hand_obj.get("handedness_label")
        h_conf = float(hand_obj.get("handedness_score") or 0.0)
        if pose_arms is None and h_label in ("Left", "Right") and h_conf >= 0.65:
            # Note: MediaPipe Image-mode assumes selfie/mirrored camera!
            # For an unmirrored front-facing camera, viewer's LEFT (player's anatomical RIGHT/picking hand)
            # is labeled "Left" by MediaPipe, and viewer's RIGHT (player's anatomical LEFT/fretting hand) is labeled "Right".
            is_viewer_right = h_label == "Right"
            if left_handed:
                is_fret_mp = not is_viewer_right
            else:
                is_fret_mp = is_viewer_right
            if is_fret_mp:
                fretting_score += 0.9 * h_conf
            else:
                picking_score += 0.9 * h_conf

        # Cue 3: Neural CLIPSeg mask overlap (neck vs body/soundhole)
        if neural_seg is not None and neural_seg.get("neck_prob") is not None:
            p_neck = self._sample_mask_mean(neural_seg.get("neck_prob"), pts, w, h)
            p_head = self._sample_mask_mean(neural_seg.get("head_prob"), pts, w, h)
            p_body = self._sample_mask_mean(neural_seg.get("body_prob"), pts, w, h)
            neck_sig = max(p_neck, p_head * 0.85)
            fretting_score += 3.2 * (neck_sig - p_body)
            picking_score += 3.2 * (p_body - neck_sig)

        # Cue 4: Biomechanical wrist-supination posture (fretting wrist hangs BELOW curled fingertips)
        mean_tip_y = float(np.mean([pts[i][1] for i in FINGERTIP_MAP]))
        wrist_dy = float(pts[0][1]) - mean_tip_y
        if wrist_dy > 0.018:
            fretting_score += 1.8
        elif wrist_dy < -0.006:
            picking_score += 1.4

        # Cue 5: Fretboard homography u-coordinate (when a valid H_img_to_norm exists)
        if H_img_to_norm is not None:
            neck_hits = 0
            bridge_hits = 0
            for lm_idx in FINGERTIP_MAP:
                pts_px = np.array([[[pts[lm_idx][0] * w, pts[lm_idx][1] * h]]], dtype=np.float32)
                uv = cv2.perspectiveTransform(pts_px, H_img_to_norm)[0][0]
                u_val, v_val = float(uv[0]), float(uv[1])
                if -0.15 <= u_val <= 1.25 and -0.45 <= v_val <= 1.45:
                    neck_hits += 1
                elif u_val > 1.28 and -0.65 <= v_val <= 1.65:
                    bridge_hits += 1
            if neck_hits >= 2 and bridge_hits == 0:
                fretting_score += 2.0
            elif bridge_hits >= 2 and neck_hits == 0:
                picking_score += 2.0

        # Cue 6: Temporal continuity inside the same shot
        cx, cy = self._hand_center(pts)
        if self.prev_lh_center is not None:
            d_lh = float(np.hypot(cx - self.prev_lh_center[0], cy - self.prev_lh_center[1]))
            if d_lh < 0.14:
                fretting_score += 0.9 * (1.0 - d_lh / 0.14)
        if self.prev_rh_center is not None:
            d_rh = float(np.hypot(cx - self.prev_rh_center[0], cy - self.prev_rh_center[1]))
            if d_rh < 0.14:
                picking_score += 0.9 * (1.0 - d_rh / 0.14)

        return fretting_score, picking_score

    def _assign_roles(
        self,
        rich_hands: List[Dict[str, Any]],
        frame_shape: Tuple[int, int],
        pose_arms: Optional[Dict[str, Tuple[float, float, float]]] = None,
        neural_seg: Optional[Dict[str, Any]] = None,
        H_img_to_norm: Optional[np.ndarray] = None,
        left_handed: bool = False,
        fretboard_quad: Optional[List[List[float]]] = None,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
        if not rich_hands:
            return None, None

        scores = [
            self._score_hand_role(
                h_obj,
                frame_shape,
                pose_arms=pose_arms,
                neural_seg=neural_seg,
                H_img_to_norm=H_img_to_norm,
                left_handed=left_handed,
            )
            for h_obj in rich_hands
        ]

        if len(rich_hands) >= 2:
            # Pick best distinct pair (i=fretting/left_hand, j=picking/right_hand)
            best_pair = (0, 1)
            best_val = -1e9
            for i in range(len(rich_hands)):
                for j in range(len(rich_hands)):
                    if i == j:
                        continue
                    val = scores[i][0] + scores[j][1]
                    if val > best_val:
                        best_val = val
                        best_pair = (i, j)
            li, ri = best_pair
            if abs(best_val) < 0.15 and fretboard_quad is not None and len(fretboard_quad) == 4:
                # Neutral fallback: compare wrist X relative to nut vs bridge
                nut_x = 0.5 * (fretboard_quad[0][0] + fretboard_quad[3][0])
                ref_x = 0.5 * (fretboard_quad[1][0] + fretboard_quad[2][0])
                neck_on_left = nut_x < ref_x
                x0 = rich_hands[0]["landmarks"][0][0]
                x1 = rich_hands[1]["landmarks"][0][0]
                if neck_on_left:
                    li, ri = (0, 1) if x0 < x1 else (1, 0)
                else:
                    li, ri = (0, 1) if x0 > x1 else (1, 0)
            return rich_hands[li], rich_hands[ri]

        # Single detected hand
        fs, ps = scores[0]
        if fs >= ps:
            return rich_hands[0], None
        return None, rich_hands[0]

    def estimate_hand_roles_prior(
        self,
        frame_bgr: np.ndarray,
        rich_hands: List[Dict[str, Any]],
        pose_arms: Optional[Dict[str, Tuple[float, float, float]]] = None,
        neural_seg: Optional[Dict[str, Any]] = None,
        left_handed: bool = False,
    ) -> Dict[str, Any]:
        """Pre-fretboard role estimate returning pixel centers for Hand-Axis Guided fretboard detection."""
        h, w = frame_bgr.shape[:2]
        lh_obj, rh_obj = self._assign_roles(
            rich_hands,
            (h, w),
            pose_arms=pose_arms,
            neural_seg=neural_seg,
            H_img_to_norm=None,
            left_handed=left_handed,
        )
        fretting_xy: Optional[Tuple[float, float]] = None
        picking_xy: Optional[Tuple[float, float]] = None
        hint_ys: Optional[List[float]] = None
        hint_pts: Optional[List[List[Tuple[float, float]]]] = None

        if lh_obj is not None:
            pts = lh_obj["landmarks"]
            grp = [(pts[idx][0] * w, pts[idx][1] * h) for idx in (8, 12, 16, 20)]
            fretting_xy = (float(np.mean([p[0] for p in grp])), float(np.mean([p[1] for p in grp])))
            hint_pts = [grp]
            hint_ys = [p[1] for p in grp]
        elif rich_hands:
            hint_pts = [
                [(h_o["landmarks"][idx][0] * w, h_o["landmarks"][idx][1] * h) for idx in (8, 12, 16, 20)]
                for h_o in rich_hands
            ]
            hint_ys = [p[1] for g in hint_pts for p in g]

        if rh_obj is not None:
            pts_r = rh_obj["landmarks"]
            picking_xy = (
                float(np.mean([pts_r[idx][0] * w for idx in (0, 5, 9, 13, 17)])),
                float(np.mean([pts_r[idx][1] * h for idx in (0, 5, 9, 13, 17)])),
            )

        return {
            "fretting_hand_xy": fretting_xy,
            "picking_hand_xy": picking_xy,
            "hand_hint_ys": hint_ys,
            "hand_hint_pts": hint_pts,
            "left_hand_obj": lh_obj,
            "right_hand_obj": rh_obj,
        }

    def detect_frame(
        self,
        frame_bgr: np.ndarray,
        fretboard_quad: Optional[List[List[float]]] = None,
        H_img_to_norm: Optional[np.ndarray] = None,
        left_handed: bool = False,
        ref_fret: int = 12,
        is_partial: bool = False,
        demo_hint: Optional[Dict[str, Any]] = None,
        precomputed_mp_hands: Optional[List[List[List[float]]]] = None,
        locked_nut_on_right: Optional[bool] = None,
        precomputed_rich_hands: Optional[List[Dict[str, Any]]] = None,
        pose_arms: Optional[Dict[str, Tuple[float, float, float]]] = None,
        neural_seg: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Detect left/right hands, finger-to-fret projections, barre status, curls, and picking motion."""
        h, w = frame_bgr.shape[:2]

        rich_hands: List[Dict[str, Any]]
        if precomputed_rich_hands is not None:
            rich_hands = precomputed_rich_hands
        elif precomputed_mp_hands is not None:
            rich_hands = [
                {
                    "landmarks": pts,
                    "world_landmarks": None,
                    "finger_curls": None,
                    "handedness_label": None,
                    "handedness_score": 0.0,
                }
                for pts in precomputed_mp_hands
            ]
        else:
            rich_hands = self._run_mediapipe_rich(frame_bgr)

        left_hand: Optional[List[List[float]]] = None
        right_hand: Optional[List[List[float]]] = None
        left_finger_curls: Optional[List[float]] = None

        if rich_hands:
            lh_obj, rh_obj = self._assign_roles(
                rich_hands,
                (h, w),
                pose_arms=pose_arms,
                neural_seg=neural_seg,
                H_img_to_norm=H_img_to_norm,
                left_handed=left_handed,
                fretboard_quad=fretboard_quad,
            )
            if lh_obj is not None:
                left_hand = lh_obj["landmarks"]
                left_finger_curls = lh_obj.get("finger_curls")
            if rh_obj is not None:
                right_hand = rh_obj["landmarks"]
        elif demo_hint is not None:
            left_hand = demo_hint.get("left_hand")
            right_hand = demo_hint.get("right_hand")

        if left_hand is not None:
            self.prev_lh_center = self._hand_center(left_hand)
        if right_hand is not None:
            self.prev_rh_center = self._hand_center(right_hand)

        # Project fretting hand fingertips onto fretboard coordinates
        fretting_fingers: List[Dict[str, Any]] = []
        is_barre = False
        active_window: Optional[Tuple[int, int]] = None

        if left_hand is not None and H_img_to_norm is not None:
            for lm_idx, finger_num in FINGERTIP_MAP.items():
                px = left_hand[lm_idx][0] * w
                py = left_hand[lm_idx][1] * h
                proj = project_point_to_fretboard(
                    (px, py),
                    H_img_to_norm,
                    ref_fret=ref_fret,
                    is_partial=is_partial,
                )
                if proj is not None:
                    s_f, f_f = proj
                    played_f = 0.0 if f_f <= 0.15 else (float(f_f) if is_partial else float(f_f) + 0.35)
                    fretting_fingers.append({
                        "finger": finger_num,
                        "string_float": float(s_f),
                        "fret_float": float(f_f),
                        "played_fret_float": played_f,
                        "string": int(np.clip(round(s_f), 1, 6)),
                        "fret": int(np.clip(round(played_f), 0, 24)),
                    })

            if fretting_fingers:
                frets = [ff["fret"] for ff in fretting_fingers]
                lo = max(1, min(frets) - 1)
                hi = min(24, max(frets) + 1)
                active_window = (lo, hi)

            p5 = np.array(left_hand[5])
            p6 = np.array(left_hand[6])
            p7 = np.array(left_hand[7])
            p8 = np.array(left_hand[8])
            if _angle_deg(p5, p6, p7) > 155.0 and _angle_deg(p6, p7, p8) > 155.0:
                p5_proj = project_point_to_fretboard((p5[0] * w, p5[1] * h), H_img_to_norm, ref_fret, is_partial)
                p8_proj = project_point_to_fretboard((p8[0] * w, p8[1] * h), H_img_to_norm, ref_fret, is_partial)
                if p5_proj and p8_proj and abs(p5_proj[0] - p8_proj[0]) >= 2.3:
                    is_barre = True

        # Estimate picking/strumming direction from right hand cross-string movement
        detected_stroke = "none"
        visual_palm_mute = False
        if right_hand is not None:
            rh_y = float(right_hand[8][1])
            if H_img_to_norm is not None:
                pts = np.array([[[right_hand[8][0] * w, right_hand[8][1] * h]]], dtype=np.float32)
                uv = cv2.perspectiveTransform(pts, H_img_to_norm)[0][0]
                v_pos = float(uv[1])
                if self.prev_rh_v is not None:
                    dv = v_pos - self.prev_rh_v
                    if dv > 0.08:
                        detected_stroke = "down"
                    elif dv < -0.08:
                        detected_stroke = "up"
                self.prev_rh_v = v_pos
                if 0.0 <= v_pos <= 1.0 and 0.95 <= float(uv[0]) <= 1.65:
                    visual_palm_mute = True
            else:
                if self.prev_rh_v is not None:
                    dy = rh_y - self.prev_rh_v
                    if dy > 0.018:
                        detected_stroke = "down"
                    elif dy < -0.018:
                        detected_stroke = "up"
                self.prev_rh_v = rh_y
        else:
            self.prev_rh_v = None

        return {
            "left_hand": left_hand,
            "right_hand": right_hand,
            "left_hand_finger_curls": left_finger_curls,
            "fretting_fingers": fretting_fingers,
            "active_fret_window": active_window,
            "is_barre": is_barre,
            "detected_stroke": detected_stroke,
            "visual_palm_mute": visual_palm_mute,
        }
