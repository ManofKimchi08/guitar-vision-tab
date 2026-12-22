"""MediaPipe HandLandmarker (1.4.0 Tasks API) wrapper for fretting & picking hands."""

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


def _angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    ba = a - b
    bc = c - b
    denom = float(np.linalg.norm(ba) * np.linalg.norm(bc)) + 1e-8
    cos_val = float(np.clip(np.dot(ba, bc) / denom, -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_val)))


class HandTracker:
    """Detects up to two hands via MediaPipe HandLandmarker and assigns guitar roles."""

    def __init__(self, min_confidence: float = 0.30) -> None:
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

    def _run_mediapipe(self, frame_bgr: np.ndarray) -> List[List[List[float]]]:
        if self._landmarker is None:
            return []
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = self._landmarker.detect(mp_img)
        hands_pts: List[List[List[float]]] = []
        for lm_list in (res.hand_landmarks or []):
            hands_pts.append([[float(p.x), float(p.y)] for p in lm_list])
        return hands_pts

    def detect_raw_hands(self, frame_bgr: np.ndarray) -> List[List[List[float]]]:
        """Run raw MediaPipe hand landmark detection so callers can extract neck Y hints."""
        return self._run_mediapipe(frame_bgr)

    @staticmethod
    def _hand_center(pts: List[List[float]]) -> Tuple[float, float]:
        return (
            float(np.mean([p[0] for p in pts])),
            float(np.mean([p[1] for p in pts])),
        )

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
    ) -> Dict[str, Any]:
        """Detect left/right hands, finger-to-fret projections, barre status, and picking motion."""
        h, w = frame_bgr.shape[:2]
        mp_hands = precomputed_mp_hands if precomputed_mp_hands is not None else self._run_mediapipe(frame_bgr)

        left_hand: Optional[List[List[float]]] = None
        right_hand: Optional[List[List[float]]] = None

        if mp_hands:
            # Determine which horizontal side of image corresponds to nut (neck) vs bridge (body)
            neck_on_left = (not locked_nut_on_right) if locked_nut_on_right is not None else (not left_handed)
            if fretboard_quad is not None and len(fretboard_quad) == 4:
                nut_x = 0.5 * (fretboard_quad[0][0] + fretboard_quad[3][0])
                ref_x = 0.5 * (fretboard_quad[1][0] + fretboard_quad[2][0])
                neck_on_left = nut_x < ref_x

            # Sort detected hands by wrist X coordinate
            sorted_hands = sorted(mp_hands, key=lambda pts: pts[0][0])
            if len(sorted_hands) >= 2:
                if neck_on_left:
                    left_hand, right_hand = sorted_hands[0], sorted_hands[-1]
                else:
                    right_hand, left_hand = sorted_hands[0], sorted_hands[-1]
            else:
                single = sorted_hands[0]
                assigned = False

                # Cue 1: Fretboard fingertip projection into neck vs picking/bridge zone
                if H_img_to_norm is not None:
                    neck_hits = 0
                    low_u_hit = 0
                    bridge_hits = 0
                    for lm_idx in FINGERTIP_MAP:
                        pts_px = np.array([[[single[lm_idx][0] * w, single[lm_idx][1] * h]]], dtype=np.float32)
                        uv = cv2.perspectiveTransform(pts_px, H_img_to_norm)[0][0]
                        u_val, v_val = float(uv[0]), float(uv[1])
                        if -0.12 <= u_val <= 1.35 and -0.45 <= v_val <= 1.45:
                            neck_hits += 1
                            if u_val <= 1.15:
                                low_u_hit += 1
                        elif u_val > 1.38 and -0.60 <= v_val <= 1.60:
                            bridge_hits += 1

                    if neck_hits >= 2 or (low_u_hit >= 1 and bridge_hits == 0):
                        left_hand = single
                        assigned = True
                    elif bridge_hits >= 2 and neck_hits == 0:
                        right_hand = single
                        assigned = True

                # Cue 2: Temporal continuity & fretting posture fallback
                if not assigned:
                    cx, cy = self._hand_center(single)
                    dist_lh = float(np.hypot(cx - self.prev_lh_center[0], cy - self.prev_lh_center[1])) if self.prev_lh_center else 9.9
                    dist_rh = float(np.hypot(cx - self.prev_rh_center[0], cy - self.prev_rh_center[1])) if self.prev_rh_center else 9.9
                    if dist_lh <= 0.18 and dist_lh < dist_rh:
                        left_hand = single
                    elif dist_rh <= 0.18 and dist_rh < dist_lh:
                        right_hand = single
                    else:
                        mean_tip_y = float(np.mean([single[i][1] for i in FINGERTIP_MAP]))
                        if single[0][1] > mean_tip_y + 0.02:
                            left_hand = single
                        else:
                            is_neck_side = (cx < 0.58) if neck_on_left else (cx > 0.42)
                            if is_neck_side:
                                left_hand = single
                            else:
                                right_hand = single
        elif demo_hint is not None:
            # Used ONLY for synthetic demo geometric renderings where skin-tone MediaPipe isn't applicable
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

            # Check index finger straightness (5-6-7-8) for barre chord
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
            # Index tip (8) or wrist (0) vertical/cross-string position
            rh_y = float(right_hand[8][1])
            if H_img_to_norm is not None:
                pts = np.array([[[right_hand[8][0] * w, right_hand[8][1] * h]]], dtype=np.float32)
                uv = cv2.perspectiveTransform(pts, H_img_to_norm)[0][0]
                v_pos = float(uv[1])
                if self.prev_rh_v is not None:
                    dv = v_pos - self.prev_rh_v
                    # v=0 is string 6 (Low E), v=1 is string 1 (High E)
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
            "fretting_fingers": fretting_fingers,
            "active_fret_window": active_window,
            "is_barre": is_barre,
            "detected_stroke": detected_stroke,
            "visual_palm_mute": visual_palm_mute,
        }
