"""Open-weights neural guitar semantic segmentation (CLIPSeg ONNX) & pose arm tracking."""

from __future__ import annotations

import json
import logging
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions  # type: ignore
from mediapipe.tasks.python.vision import (  # type: ignore
    PoseLandmarker,
    PoseLandmarkerOptions,
    RunningMode,
)

logger = logging.getLogger(__name__)

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
CLIPSEG_ONNX_PATH = MODELS_DIR / "clipseg_rd64_quantized.onnx"
CLIPSEG_VOCAB_PATH = MODELS_DIR / "clipseg_vocab.json"
CLIPSEG_MERGES_PATH = MODELS_DIR / "clipseg_merges.txt"
POSE_MODEL_PATH = MODELS_DIR / "pose_landmarker_lite.task"
FRETBOARD_KP4_PATH = MODELS_DIR / "fretboard_kp4.pt"
# 실제 기타 이미지 기반 MIT 라이선스 YOLO 모델 가중치 경로
YOLO_GUITAR_DET_PATH = MODELS_DIR / "Guitar-Detection.pt"
YOLO_NECK_KP_BASE_PATH = MODELS_DIR / "Neck-Keypoints.pt"
YOLO_NECK_KP_FINETUNED_PATH = MODELS_DIR / "yolo_neck_kp_finetuned.pt"
YOLO_NECK_OBB_PATH = MODELS_DIR / "Neck-OBB.pt"

GUITAR_PROMPTS = [
    "a guitar fretboard and neck",
    "a guitar headstock with tuning pegs",
    "a guitar body and soundhole",
]

CLIP_BOS_ID = 49406
CLIP_EOS_ID = 49407
CLIP_PAD_ID = 49407
CLIP_MAX_LEN = 77


def _bytes_to_unicode() -> Dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


class _SimpleCLIPTokenizer:
    """Pure-Python byte-level BPE tokenizer matching HuggingFace CLIPTokenizer."""

    def __init__(self, vocab_path: Path, merges_path: Path) -> None:
        self.encoder: Dict[str, int] = json.loads(vocab_path.read_text(encoding="utf-8"))
        self.byte_encoder = _bytes_to_unicode()
        merges_lines = merges_path.read_text(encoding="utf-8").splitlines()
        merges = [tuple(ln.split()) for ln in merges_lines[1:] if len(ln.split()) == 2]
        self.bpe_ranks: Dict[Tuple[str, str], int] = {pair: i for i, pair in enumerate(merges)}
        self.pat = re.compile(
            r"""<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+"""
            if False
            else r"""<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[a-zA-Z]+|[0-9]|[^\s a-zA-Z0-9]+""",
            re.IGNORECASE,
        )
        self._cache: Dict[str, str] = {}

    @staticmethod
    def _get_pairs(word: Tuple[str, ...]) -> set[Tuple[str, str]]:
        return {(word[i], word[i + 1]) for i in range(len(word) - 1)}

    def _bpe(self, token: str) -> str:
        if token in self._cache:
            return self._cache[token]
        word = tuple(token[:-1]) + (token[-1] + "</w>",)
        pairs = self._get_pairs(word)
        if not pairs:
            return token + "</w>"
        while True:
            bigram = min(pairs, key=lambda p: self.bpe_ranks.get(p, float("inf")))
            if bigram not in self.bpe_ranks:
                break
            first, second = bigram
            new_word: List[str] = []
            i = 0
            while i < len(word):
                try:
                    j = word.index(first, i)
                except ValueError:
                    new_word.extend(word[i:])
                    break
                new_word.extend(word[i:j])
                if j < len(word) - 1 and word[j + 1] == second:
                    new_word.append(first + second)
                    i = j + 2
                else:
                    new_word.append(word[j])
                    i = j + 1
            word = tuple(new_word)
            if len(word) == 1:
                break
            pairs = self._get_pairs(word)
        res = " ".join(word)
        self._cache[token] = res
        return res

    def encode_batch(self, texts: List[str], max_len: int = CLIP_MAX_LEN) -> Tuple[np.ndarray, np.ndarray]:
        all_ids: List[List[int]] = []
        all_masks: List[List[int]] = []
        for text in texts:
            clean = " ".join(text.strip().lower().split())
            toks = [CLIP_BOS_ID]
            for m in self.pat.findall(clean):
                encoded = "".join(self.byte_encoder[b] for b in m.encode("utf-8"))
                for bpe_tok in self._bpe(encoded).split(" "):
                    toks.append(self.encoder.get(bpe_tok, CLIP_EOS_ID))
            toks = toks[: max_len - 1]
            toks.append(CLIP_EOS_ID)
            mask = [1] * len(toks)
            pad_n = max_len - len(toks)
            if pad_n > 0:
                toks.extend([CLIP_PAD_ID] * pad_n)
                mask.extend([0] * pad_n)
            all_ids.append(toks)
            all_masks.append(mask)
        return np.array(all_ids, dtype=np.int64), np.array(all_masks, dtype=np.int64)


class NeuralGuitarSegmenter:
    """CLIPSeg ONNX zero-shot semantic segmenter for guitar neck, headstock, and body."""

    def __init__(self, ort_providers: Optional[List[str]] = None) -> None:
        self.session = None
        self.ready = False
        self.active_provider = "none"
        self.input_ids: Optional[np.ndarray] = None
        self.attention_mask: Optional[np.ndarray] = None
        self._input_meta: Dict[str, Any] = {}
        self._output_name: Optional[str] = None

        if not (CLIPSEG_ONNX_PATH.exists() and CLIPSEG_VOCAB_PATH.exists() and CLIPSEG_MERGES_PATH.exists()):
            logger.info("CLIPSeg assets missing under %s; neural segmentation disabled.", MODELS_DIR)
            return

        try:
            import onnxruntime as ort  # type: ignore

            tok = _SimpleCLIPTokenizer(CLIPSEG_VOCAB_PATH, CLIPSEG_MERGES_PATH)
            self.input_ids, self.attention_mask = tok.encode_batch(GUITAR_PROMPTS)

            pref_list = list(ort_providers) if ort_providers else ["CPUExecutionProvider"]
            # Try preferred providers first, falling back cleanly to CPU if quantized ConvInteger fails
            candidates: List[List[str]] = []
            if pref_list != ["CPUExecutionProvider"]:
                candidates.append(pref_list)
            candidates.append(["CPUExecutionProvider"])

            sess_opts = ort.SessionOptions()
            sess_opts.log_severity_level = 3
            sess_opts.intra_op_num_threads = 4

            for provs in candidates:
                try:
                    sess = ort.InferenceSession(str(CLIPSEG_ONNX_PATH), sess_options=sess_opts, providers=provs)
                    meta = {inp.name: inp.type for inp in sess.get_inputs()}
                    out_name = sess.get_outputs()[0].name
                    dummy_img = np.zeros((3, 3, 352, 352), dtype=np.float32)
                    feed = self._build_feed(dummy_img, meta)
                    sess.run([out_name], feed)
                    self.session = sess
                    self._input_meta = meta
                    self._output_name = out_name
                    self.active_provider = sess.get_providers()[0]
                    self.ready = True
                    logger.info("CLIPSeg ONNX ready on %s", self.active_provider)
                    break
                except Exception as exc:
                    logger.warning("CLIPSeg ONNX failed on %s: %s", provs, exc)
        except Exception as exc:
            logger.warning("Failed to initialize NeuralGuitarSegmenter: %s", exc)

    def _build_feed(self, pixel_values: np.ndarray, meta: Dict[str, Any]) -> Dict[str, np.ndarray]:
        feed: Dict[str, np.ndarray] = {}
        ids_base = self.input_ids
        mask_base = self.attention_mask
        assert ids_base is not None and mask_base is not None
        for name, typ in meta.items():
            low = name.lower()
            if "pixel" in low or "image" in low:
                feed[name] = pixel_values.astype(np.float32)
            elif "mask" in low:
                feed[name] = mask_base.astype(np.int32 if "int32" in typ else np.int64)
            elif "input_ids" in low or "token" in low:
                feed[name] = ids_base.astype(np.int32 if "int32" in typ else np.int64)
        return feed

    @staticmethod
    def _preprocess(frame_bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (352, 352), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        norm = (resized - mean) / std
        chw = np.transpose(norm, (2, 0, 1))[None, ...]
        return np.repeat(chw, len(GUITAR_PROMPTS), axis=0).astype(np.float32)

    def segment_guitar(
        self,
        frame_bgr: np.ndarray,
        fretting_pt_xy: Optional[Tuple[float, float]] = None,
        picking_pt_xy: Optional[Tuple[float, float]] = None,
    ) -> Dict[str, Any]:
        """Run 3-prompt guitar segmentation and extract oriented neck PCA geometry."""
        h, w = frame_bgr.shape[:2]
        if not self.ready or self.session is None or self._output_name is None:
            return {"confident": False, "neck_prob": None, "head_prob": None, "body_prob": None}

        try:
            pv = self._preprocess(frame_bgr)
            feed = self._build_feed(pv, self._input_meta)
            logits = self.session.run([self._output_name], feed)[0]
            logits = np.asarray(logits, dtype=np.float32)
            if logits.ndim == 4:
                logits = logits[:, 0, :, :]
            probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))

            p_neck = cv2.resize(probs[0], (w, h), interpolation=cv2.INTER_LINEAR)
            p_head = cv2.resize(probs[1], (w, h), interpolation=cv2.INTER_LINEAR)
            p_body = cv2.resize(probs[2], (w, h), interpolation=cv2.INTER_LINEAR)
        except Exception as exc:
            logger.warning("CLIPSeg inference failed: %s", exc)
            return {"confident": False, "neck_prob": None, "head_prob": None, "body_prob": None}

        peak_neck = float(np.percentile(p_neck, 99.2))
        if peak_neck < 0.24:
            return {
                "confident": False,
                "peak_neck": peak_neck,
                "neck_prob": p_neck,
                "head_prob": p_head,
                "body_prob": p_body,
            }

        # 헤드스톡(p_head)과 기타 바디(p_body) 확률을 지판 확률(p_neck)에서 강력히 차감한다.
        # - 기존에는 p_body만 0.30 가중치로 빼고 p_head를 빼지 않아 슬롯형 클래식 헤드스톡의
        #   흰색 튜닝 롤러가 지판 마스크에 포함되어 상현주가 헤드 끝으로 밀리는 문제가 있었다.
        # - 또한 흰색 스트라토캐스터의 상단 혼/픽가드가 p_neck에 일부 섞여 바디 쪽 폭이 부풀었다.
        m_neck = np.clip(
            p_neck
            - 0.85 * np.maximum(0.0, p_head - 0.18)
            - 0.65 * np.maximum(0.0, p_body - 0.28),
            0.0,
            1.0,
        )
        thr = max(0.24, float(np.percentile(m_neck, 97.5)) * 0.52)
        binary = (m_neck >= thr).astype(np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
        best_lbl = -1
        best_score = -1.0
        min_area = max(120, int(w * h * 0.0025))

        for lbl in range(1, num_labels):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area < min_area:
                continue
            comp_mask = labels == lbl
            mass = float(np.sum(m_neck[comp_mask]))
            bw = max(1.0, float(stats[lbl, cv2.CC_STAT_WIDTH]))
            bh = max(1.0, float(stats[lbl, cv2.CC_STAT_HEIGHT]))
            elong = max(bw / bh, bh / bw)
            elong_bonus = 1.0 + 0.35 * min(4.0, elong - 1.0)

            prox_bonus = 1.0
            if fretting_pt_xy is not None:
                fx, fy = float(fretting_pt_xy[0]), float(fretting_pt_xy[1])
                cx, cy = float(centroids[lbl][0]), float(centroids[lbl][1])
                d = float(np.hypot(cx - fx, cy - fy)) / max(1.0, float(np.hypot(w, h)))
                prox_bonus = 2.6 if d < 0.22 else (1.5 if d < 0.36 else 0.45)

            sc = mass * elong_bonus * prox_bonus
            if sc > best_score:
                best_score = sc
                best_lbl = lbl

        if best_lbl < 0:
            return {
                "confident": False,
                "peak_neck": peak_neck,
                "neck_prob": p_neck,
                "head_prob": p_head,
                "body_prob": p_body,
            }

        ys, xs = np.nonzero(labels == best_lbl)
        wts = (m_neck[ys, xs].astype(np.float64)) ** 2
        w_sum = float(np.sum(wts)) + 1e-9
        pts = np.stack([xs.astype(np.float64), ys.astype(np.float64)], axis=1)
        mean_xy = np.sum(pts * wts[:, None], axis=0) / w_sum
        centered = pts - mean_xy
        cov = (centered.T * wts) @ centered / w_sum
        eigvals, eigvecs = np.linalg.eigh(cov)
        major = eigvecs[:, 1]
        if major[0] < 0.0:
            major = -major
        ang_deg = float(np.degrees(np.arctan2(major[1], major[0])))
        ang_deg = float(np.clip(ang_deg, -85.0, 85.0))
        minor = np.array([-major[1], major[0]], dtype=np.float64)

        u_proj = centered @ major
        v_proj = centered @ minor
        u0, u1 = float(np.percentile(u_proj, 2)), float(np.percentile(u_proj, 98))
        v0, v1 = float(np.percentile(v_proj, 8)), float(np.percentile(v_proj, 92))
        span_along = max(10.0, u1 - u0)
        thickness = float(np.clip(v1 - v0, h * 0.030, h * 0.24))

        end_lo = (float(mean_xy[0] + u0 * major[0]), float(mean_xy[1] + u0 * major[1]))
        end_hi = (float(mean_xy[0] + u1 * major[0]), float(mean_xy[1] + u1 * major[1]))

        # Determine headstock (nut) vs body/soundhole end along PCA axis
        nut_on_right: Optional[bool] = None
        head_xy: Optional[Tuple[float, float]] = None
        body_xy: Optional[Tuple[float, float]] = None
        if float(np.percentile(p_head, 99.0)) >= 0.22:
            hy, hx = np.nonzero(p_head >= max(0.20, float(np.percentile(p_head, 98.5)) * 0.6))
            if len(hx) >= 10:
                hw = p_head[hy, hx]
                head_xy = (float(np.average(hx, weights=hw)), float(np.average(hy, weights=hw)))
        if float(np.percentile(p_body, 99.0)) >= 0.22:
            by, bx = np.nonzero(p_body >= max(0.20, float(np.percentile(p_body, 98.0)) * 0.6))
            if len(bx) >= 20:
                bw_arr = p_body[by, bx]
                body_xy = (float(np.average(bx, weights=bw_arr)), float(np.average(by, weights=bw_arr)))

        if head_xy is not None and body_xy is not None:
            du = ((head_xy[0] - body_xy[0]) * major[0]) + ((head_xy[1] - body_xy[1]) * major[1])
            if abs(du) >= w * 0.08:
                nut_on_right = bool(du > 0.0)
        elif body_xy is not None:
            du = ((mean_xy[0] - body_xy[0]) * major[0]) + ((mean_xy[1] - body_xy[1]) * major[1])
            if abs(du) >= w * 0.06:
                nut_on_right = bool(du > 0.0)
        elif picking_pt_xy is not None:
            du = ((mean_xy[0] - picking_pt_xy[0]) * major[0]) + ((mean_xy[1] - picking_pt_xy[1]) * major[1])
            if abs(du) >= w * 0.06:
                nut_on_right = bool(du > 0.0)

        return {
            "confident": True,
            "peak_neck": peak_neck,
            "neck_prob": p_neck,
            "head_prob": p_head,
            "body_prob": p_body,
            "neck_mask": m_neck,
            "center_xy": (float(mean_xy[0]), float(mean_xy[1])),
            "angle_deg": ang_deg,
            "span_along_px": span_along,
            "thickness_px": thickness,
            "end_lo_xy": end_lo,
            "end_hi_xy": end_hi,
            "head_xy": head_xy,
            "body_xy": body_xy,
            "nut_on_right": nut_on_right,
        }


@lru_cache(maxsize=2)
def get_neural_segmenter(provider_key: str = "cpu") -> NeuralGuitarSegmenter:
    """Process-wide singleton so the ONNX session is only loaded once."""
    provs = ["CPUExecutionProvider"] if provider_key == "cpu" else [provider_key, "CPUExecutionProvider"]
    return NeuralGuitarSegmenter(ort_providers=provs)


class PoseArmTracker:
    """MediaPipe PoseLandmarker wrapper returning normalized upper-body arm landmarks."""

    _KEY_MAP = {
        "left_shoulder": 11,
        "right_shoulder": 12,
        "left_elbow": 13,
        "right_elbow": 14,
        "left_wrist": 15,
        "right_wrist": 16,
    }

    def __init__(self, min_confidence: float = 0.30) -> None:
        self._landmarker: Optional[PoseLandmarker] = None
        if POSE_MODEL_PATH.exists():
            try:
                opts = PoseLandmarkerOptions(
                    base_options=BaseOptions(model_asset_buffer=POSE_MODEL_PATH.read_bytes()),
                    running_mode=RunningMode.IMAGE,
                    num_poses=1,
                    min_pose_detection_confidence=min_confidence,
                    min_pose_presence_confidence=min_confidence,
                    min_tracking_confidence=min_confidence,
                )
                self._landmarker = PoseLandmarker.create_from_options(opts)
            except Exception as exc:
                logger.warning("Failed to initialize MediaPipe PoseLandmarker: %s", exc)

    def close(self) -> None:
        if self._landmarker is not None:
            try:
                self._landmarker.close()
            except Exception:
                pass
            self._landmarker = None

    def detect_arms(self, frame_bgr: np.ndarray) -> Optional[Dict[str, Tuple[float, float, float]]]:
        if self._landmarker is None:
            return None
        try:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            res = self._landmarker.detect(mp_img)
            if not res.pose_landmarks:
                return None
            lms = res.pose_landmarks[0]
            out: Dict[str, Tuple[float, float, float]] = {}
            for name, idx in self._KEY_MAP.items():
                p = lms[idx]
                vis = float(getattr(p, "visibility", 1.0) or 0.0)
                out[name] = (float(p.x), float(p.y), vis)
            return out
        except Exception:
            return None


class FretboardCornerDetector:
    """Dedicated 4-corner fretboard keypoint TorchScript detector (fretboard_kp4.pt)."""

    IN_W = 256
    IN_H = 96
    OUT_W = 128
    OUT_H = 48

    def __init__(self, device: str = "cpu") -> None:
        self.model = None
        self.ready = False
        self.device = "cpu"
        if not FRETBOARD_KP4_PATH.exists():
            logger.info("fretboard_kp4.pt missing at %s; dedicated keypoint detector disabled.", FRETBOARD_KP4_PATH)
            return
        try:
            import torch

            if device == "cuda" and torch.cuda.is_available():
                self.device = "cuda"
            self.model = torch.jit.load(str(FRETBOARD_KP4_PATH), map_location=self.device)
            self.model.eval()
            dummy = torch.zeros((1, 6, self.IN_H, self.IN_W), dtype=torch.float32, device=self.device)
            with torch.no_grad():
                _ = self.model(dummy)
            self.ready = True
            logger.info("FretboardCornerDetector ready on %s", self.device)
        except Exception as exc:
            logger.warning("Failed to load fretboard_kp4.pt: %s", exc)

    def predict_corners_in_strip(
        self,
        rot_gray: np.ndarray,
        M: np.ndarray,
        M_inv: np.ndarray,
        x_left: float,
        x_right: float,
        y_top: float,
        y_bot: float,
        neural_prior: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Predict 4 fretboard corners [nut_top, ref12_top, ref12_bot, nut_bot] inside an oriented strip ROI."""
        if not self.ready or self.model is None:
            return None
        h, w = rot_gray.shape[:2]
        span_x = max(24.0, x_right - x_left)
        span_y = max(12.0, y_bot - y_top)
        yc = 0.5 * (y_top + y_bot)

        rx0 = max(0, int(round(x_left - 0.18 * span_x)))
        rx1 = min(w, int(round(x_right + 0.18 * span_x)))
        ry0 = max(0, int(round(yc - 1.35 * span_y)))
        ry1 = min(h, int(round(yc + 1.35 * span_y)))
        if (rx1 - rx0) < 28 or (ry1 - ry0) < 16:
            return None

        crop_g = rot_gray[ry0:ry1, rx0:rx1]
        g_res = cv2.resize(crop_g, (self.IN_W, self.IN_H), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        soby = np.abs(cv2.Sobel(g_res, cv2.CV_32F, 0, 1, ksize=3))
        sobx = np.abs(cv2.Sobel(g_res, cv2.CV_32F, 1, 0, ksize=3))
        soby = np.clip(soby / max(1e-4, float(np.percentile(soby, 99.0))), 0.0, 1.0)
        sobx = np.clip(sobx / max(1e-4, float(np.percentile(sobx, 99.0))), 0.0, 1.0)

        def _warp_prob(key: str) -> np.ndarray:
            if neural_prior is None or neural_prior.get(key) is None:
                return np.zeros((self.IN_H, self.IN_W), dtype=np.float32)
            p_img = neural_prior[key].astype(np.float32)
            rot_p = cv2.warpAffine(p_img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
            p_crop = rot_p[ry0:ry1, rx0:rx1]
            return cv2.resize(p_crop, (self.IN_W, self.IN_H), interpolation=cv2.INTER_LINEAR).astype(np.float32)

        p_neck = _warp_prob("neck_prob")
        p_head = _warp_prob("head_prob")
        p_body = _warp_prob("body_prob")

        inp = np.stack([g_res, soby, sobx, p_neck, p_head, p_body], axis=0)[None, ...].astype(np.float32)

        try:
            import torch

            with torch.no_grad():
                t_in = torch.from_numpy(inp).to(self.device)
                logits = self.model(t_in)[0]
                probs = torch.sigmoid(logits).cpu().numpy()
        except Exception:
            return None

        roi_w = float(rx1 - rx0)
        roi_h = float(ry1 - ry0)
        sx = roi_w / float(self.OUT_W)
        sy = roi_h / float(self.OUT_H)

        rot_corners: List[List[float]] = []
        confs: List[float] = []
        for ci in range(4):
            hm = probs[ci]
            peak_val = float(np.max(hm))
            confs.append(peak_val)
            py, px = np.unravel_index(int(np.argmax(hm)), (self.OUT_H, self.OUT_W))
            y0p, y1p = max(0, py - 1), min(self.OUT_H, py + 2)
            x0p, x1p = max(0, px - 1), min(self.OUT_W, px + 2)
            patch = hm[y0p:y1p, x0p:x1p]
            wsum = float(np.sum(patch)) + 1e-8
            xs_p = np.arange(x0p, x1p, dtype=np.float32)[None, :]
            ys_p = np.arange(y0p, y1p, dtype=np.float32)[:, None]
            spx = float(np.sum(patch * xs_p) / wsum)
            spy = float(np.sum(patch * ys_p) / wsum)
            rot_corners.append([rx0 + spx * sx, ry0 + spy * sy])

        mask_prob = probs[4]
        my, mx = np.nonzero(mask_prob >= 0.45)
        tight_yt: Optional[float] = None
        tight_yb: Optional[float] = None
        if len(my) >= 20:
            tight_yt = float(ry0 + np.percentile(my, 5) * sy)
            tight_yb = float(ry0 + np.percentile(my, 95) * sy)

        arr_rot = np.array([rot_corners], dtype=np.float32)
        arr_img = cv2.transform(arr_rot, M_inv)[0]
        img_corners = [[float(p[0]), float(p[1])] for p in arr_img]

        mean_conf = float(np.mean(confs))
        min_conf = float(np.min(confs))
        return {
            "rot_corners": rot_corners,
            "img_corners": img_corners,
            "confidences": confs,
            "mean_conf": mean_conf,
            "min_conf": min_conf,
            "tight_y_top": tight_yt,
            "tight_y_bot": tight_yb,
        }


@lru_cache(maxsize=2)
def get_fretboard_corner_detector(device_key: str = "cpu") -> FretboardCornerDetector:
    """전용 4모서리 합성 키포인트 모델 싱글톤 반환."""
    return FretboardCornerDetector(device=device_key)


class YoloFretboardPoseDetector:
    """실제 기타 이미지로 학습된 YOLO 검출·4점 포즈·OBB 앙상블 지판 검출기.

    구성 모델 (출처: MaksymMaryniuk/Guitar-Analyzer, MIT License + 로컬 파인튜닝):
    1) `Guitar-Detection.pt`: 프레임 내 기타 전체 바운딩 박스(AABB)를 찾아 지판 해상도를 높이는 크롭 검출기.
    2) `yolo_neck_kp_finetuned.pt`(없으면 `Neck-Keypoints.pt` 폴백):
       기타 크롭 및 전체 프레임에서 지판 4모서리 [body_top, nut_top, nut_bot, body_bot]를 예측.
    3) `Neck-OBB.pt`: 클래식 슬롯 헤드스톡이나 근접 샷에서 매우 안정적인 회전 바운딩 박스(OBB) 보조 검출기.

    출력 좌표 규약 (`GuitarVisionTab` 표준):
    - `corners_img`: [[nut_6E_x, nut_6E_y], [end_6E_x, end_6E_y], [end_1e_x, end_1e_y], [nut_1e_x, nut_1e_y]]
      * index 0, 3: 상현주(Nut) 상단(6E측), 하단(1e측)
      * index 1, 2: 실제 지판 목재가 끝나는 바디 접합부(사운드홀/픽업 직전) 상단(6E측), 하단(1e측)
    - 합성 테스트 도형(단순 직선/사각형)에서는 `confident=False`를 반환하므로 기존 12-TET Hough 경로가
      자연스럽게 동작하여 하위 호환성을 100% 보장한다.
    """

    def __init__(self, device_key: str = "auto") -> None:
        self.ready = False
        self.device = "cpu"
        self.gd_model: Any = None
        self.nk_model: Any = None
        self.obb_model: Any = None
        self.active_nk_name: str = "none"

        nk_path = YOLO_NECK_KP_FINETUNED_PATH if YOLO_NECK_KP_FINETUNED_PATH.exists() else YOLO_NECK_KP_BASE_PATH
        has_any_neck = nk_path.exists() or YOLO_NECK_OBB_PATH.exists()
        if not has_any_neck:
            logger.info("YOLO 지판 가중치가 없어 YoloFretboardPoseDetector를 비활성화합니다.")
            return

        try:
            import torch
            from ultralytics import YOLO

            if device_key != "cpu" and torch.cuda.is_available():
                self.device = "cuda:0"
            else:
                self.device = "cpu"

            if YOLO_GUITAR_DET_PATH.exists():
                self.gd_model = YOLO(str(YOLO_GUITAR_DET_PATH))
            if nk_path.exists():
                self.nk_model = YOLO(str(nk_path))
                self.active_nk_name = nk_path.name
            if YOLO_NECK_OBB_PATH.exists():
                self.obb_model = YOLO(str(YOLO_NECK_OBB_PATH))

            self.ready = (self.nk_model is not None) or (self.obb_model is not None)
            logger.info(
                "YoloFretboardPoseDetector 준비 완료 (device=%s, nk=%s, obb=%s, gd=%s)",
                self.device,
                self.active_nk_name,
                self.obb_model is not None,
                self.gd_model is not None,
            )
        except Exception as exc:
            logger.warning("YoloFretboardPoseDetector 초기화 실패: %s", exc)
            self.ready = False

    @staticmethod
    def _normalize_neck_quad(
        raw_pts: np.ndarray,
        w: int,
        h: int,
        nut_on_right_hint: Optional[bool] = None,
        fretting_pt_xy: Optional[Tuple[float, float]] = None,
        picking_pt_xy: Optional[Tuple[float, float]] = None,
        semantic_order_nk: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """4개 모서리 좌표를 물리적 [nut_6E, end_6E, end_1e, nut_1e] 순서로 정규화하고 종횡비를 검증한다.

        Args:
            raw_pts: shape (4, 2) 예측 좌표 배열.
            w, h: 원본 프레임 폭/높이.
            nut_on_right_hint: 샷 수준에서 확정된 상현주 방향(True=우측, False=좌측).
            fretting_pt_xy: 운지 손(보통 왼손) 중심 좌표. 항상 상현주 쪽에 위치한다.
            picking_pt_xy: 피킹 손(보통 오른손) 중심 좌표. 항상 바디 쪽에 위치한다.
            semantic_order_nk: `Neck-Keypoints.pt` 네이티브 순서([body_top, nut_top, nut_bot, body_bot]) 여부.
        """
        pts = np.asarray(raw_pts, dtype=np.float64).reshape(4, 2)
        if not np.all(np.isfinite(pts)):
            return None

        # 4개 점의 공분산 고유벡터로 지판 길이 방향 주축(major)을 추출한다.
        center = pts.mean(axis=0)
        centered = pts - center
        _, eigvecs = np.linalg.eigh(centered.T @ centered)
        major = eigvecs[:, 1]
        if major[0] < 0.0:
            major = -major

        proj = centered @ major
        idx_sorted = np.argsort(proj)
        pair_left = pts[idx_sorted[:2]]
        pair_right = pts[idx_sorted[2:]]

        # 각 끝 변 내에서 이미지 Y가 작은 점을 상단(6E측), 큰 점을 하단(1e측)으로 정렬
        pair_left = pair_left[np.argsort(pair_left[:, 1])]
        pair_right = pair_right[np.argsort(pair_right[:, 1])]

        mid_left = pair_left.mean(axis=0)
        mid_right = pair_right.mean(axis=0)
        h_left = float(np.linalg.norm(pair_left[1] - pair_left[0]))
        h_right = float(np.linalg.norm(pair_right[1] - pair_right[0]))

        # 상현주 방향(nut_on_right) 결정 우선순위:
        # 1) 외부 샷 합의 힌트 -> 2) 양손 물리 위치 -> 3) NK 의미론적 순서 -> 4) 지판 폭 테이퍼
        nut_on_right: Optional[bool] = None
        if nut_on_right_hint is not None:
            nut_on_right = bool(nut_on_right_hint)
        elif fretting_pt_xy is not None and picking_pt_xy is not None:
            d_f_right = float(np.hypot(fretting_pt_xy[0] - mid_right[0], fretting_pt_xy[1] - mid_right[1]))
            d_f_left = float(np.hypot(fretting_pt_xy[0] - mid_left[0], fretting_pt_xy[1] - mid_left[1]))
            d_p_right = float(np.hypot(picking_pt_xy[0] - mid_right[0], picking_pt_xy[1] - mid_right[1]))
            d_p_left = float(np.hypot(picking_pt_xy[0] - mid_left[0], picking_pt_xy[1] - mid_left[1]))
            if (d_f_right + d_p_left) + w * 0.04 < (d_f_left + d_p_right):
                nut_on_right = True
            elif (d_f_left + d_p_right) + w * 0.04 < (d_f_right + d_p_left):
                nut_on_right = False
        if nut_on_right is None and semantic_order_nk:
            nk_body_mid = 0.5 * (pts[0] + pts[3])
            nk_nut_mid = 0.5 * (pts[1] + pts[2])
            if abs(nk_nut_mid[0] - nk_body_mid[0]) > w * 0.03:
                nut_on_right = bool(nk_nut_mid[0] > nk_body_mid[0])
        if nut_on_right is None:
            # 상현주 쪽 폭(h_nut)은 항상 바디 접합부 폭(h_end)보다 좁다.
            nut_on_right = bool(h_right <= h_left)

        if nut_on_right:
            nut_top, nut_bot = pair_right[0], pair_right[1]
            end_top, end_bot = pair_left[0], pair_left[1]
        else:
            nut_top, nut_bot = pair_left[0], pair_left[1]
            end_top, end_bot = pair_right[0], pair_right[1]

        nut_mid = 0.5 * (nut_top + nut_bot)
        end_mid = 0.5 * (end_top + end_bot)
        length_px = float(np.linalg.norm(end_mid - nut_mid))
        h_nut = float(np.linalg.norm(nut_bot - nut_top))
        h_end = float(np.linalg.norm(end_bot - end_top))
        h_mid = 0.5 * (h_nut + h_end)

        # 물리적 기타 지판 종횡비·테이퍼 및 최소 길이 게이트
        # - 바디 혼/픽가드를 잘못 포함한 박스는 aspect > 0.175에서 즉시 기각된다.
        # - 실제 기타 지판의 바디측/상현주측 폭 비율(테이퍼)은 클래식 ~1.19, 일렉 ~1.33,
        #   원근 왜곡을 감안해도 0.85~1.56 범위 안이다. 흰색 픽가드로 하단 모서리가 흘러내린
        #   오검출(taper ≈ 2.0)을 이 물리 불변식 게이트로 원천 차단한다.
        if length_px < w * 0.14:
            return None
        aspect = h_mid / max(1e-6, length_px)
        if not (0.040 <= aspect <= 0.175):
            return None
        taper = h_end / max(1e-6, h_nut)
        if not (0.85 <= taper <= 1.56):
            return None

        # 출력 순서: [nut_6E, end_6E, end_1e, nut_1e]
        corners_img = [
            [float(nut_top[0]), float(nut_top[1])],
            [float(end_top[0]), float(end_top[1])],
            [float(end_bot[0]), float(end_bot[1])],
            [float(nut_bot[0]), float(nut_bot[1])],
        ]
        # 상현주 -> 지판 끝 방향 벡터의 각도
        ang_rad = float(np.arctan2(end_mid[1] - nut_mid[1], end_mid[0] - nut_mid[0]))
        return {
            "corners_img": corners_img,
            "nut_on_right": bool(nut_on_right),
            "length_px": length_px,
            "h_nut_px": h_nut,
            "h_end_px": h_end,
            "aspect": aspect,
            "angle_rad": ang_rad,
        }

    def detect_fretboard(
        self,
        frame_bgr: np.ndarray,
        fretting_pt_xy: Optional[Tuple[float, float]] = None,
        picking_pt_xy: Optional[Tuple[float, float]] = None,
        force_nut_on_right: Optional[bool] = None,
        conf_thresh: float = 0.24,
    ) -> Dict[str, Any]:
        """프레임에서 기타 지판 4모서리를 검출한다.

        전략:
        1) `Guitar-Detection.pt`로 기타 ROI를 찾아 패딩 크롭(640x480) 후 `nk_model` 추론.
        2) 전체 프레임에서 `nk_model` 직접 추론 (근접 샷이나 기타 박스 미검출 대비).
        3) 전체 프레임에서 `obb_model`(`Neck-OBB.pt`) 추론 (슬롯형 클래식 기타 및 어두운 무대 강점).
        4) 물리적 종횡비 게이트와 양손 위치 일관성을 통과한 후보 중 가장 높은 점수의 결과를 선택.
        """
        if not self.ready or frame_bgr is None or frame_bgr.size == 0:
            return {"confident": False, "corners_img": None, "confidence": 0.0, "source": "none"}

        h, w = frame_bgr.shape[:2]
        candidates: List[Dict[str, Any]] = []

        # (1) Guitar-Detection 크롭 후 YOLO-Pose 추론
        if self.gd_model is not None and self.nk_model is not None:
            try:
                res_g = self.gd_model.predict(frame_bgr, conf=0.20, verbose=False, device=self.device)[0]
                if len(res_g.boxes) > 0:
                    bi = int(res_g.boxes.conf.argmax())
                    x1, y1, x2, y2 = [float(v) for v in res_g.boxes.xyxy[bi].cpu().numpy()]
                    pad = 20
                    cx1, cy1 = max(0, int(x1 - pad)), max(0, int(y1 - pad))
                    cx2, cy2 = min(w, int(x2 + pad)), min(h, int(y2 + pad))
                    if (cx2 - cx1) >= 60 and (cy2 - cy1) >= 40:
                        crop_r = cv2.resize(frame_bgr[cy1:cy2, cx1:cx2], (640, 480))
                        rk = self.nk_model.predict(crop_r, conf=conf_thresh, verbose=False, device=self.device)[0]
                        if rk.keypoints is not None and len(rk.keypoints.xy) > 0 and len(rk.boxes) > 0:
                            ki = int(rk.boxes.conf.argmax())
                            conf = float(rk.boxes.conf[ki].cpu().item())
                            kpts = rk.keypoints.xy[ki].cpu().numpy()
                            sx, sy = (cx2 - cx1) / 640.0, (cy2 - cy1) / 480.0
                            orig_kpts = np.stack([kpts[:, 0] * sx + cx1, kpts[:, 1] * sy + cy1], axis=1)
                            norm = self._normalize_neck_quad(
                                orig_kpts, w, h,
                                nut_on_right_hint=force_nut_on_right,
                                fretting_pt_xy=fretting_pt_xy,
                                picking_pt_xy=picking_pt_xy,
                                semantic_order_nk=True,
                            )
                            if norm is not None:
                                norm["confidence"] = conf
                                # 중·원거리 샷(크롭 면적 < 프레임 72%)에서 고해상도 크롭 추론 신뢰도가 충분하면
                                # 전체 프레임을 640px로 축소한 추론(픽가드 팽창 위험)보다 우선 선택한다.
                                crop_area_frac = ((cx2 - cx1) * (cy2 - cy1)) / max(1.0, float(w * h))
                                norm["score"] = conf * (1.22 if (crop_area_frac < 0.72 and conf >= 0.45) else 1.06)
                                norm["source"] = f"yolo_nk_crop:{self.active_nk_name}"
                                candidates.append(norm)
            except Exception as exc:
                logger.debug("YOLO crop pose 추론 생략: %s", exc)

        # (2) 전체 프레임 YOLO-Pose 추론
        if self.nk_model is not None:
            try:
                rf = self.nk_model.predict(frame_bgr, conf=conf_thresh, verbose=False, device=self.device)[0]
                if rf.keypoints is not None and len(rf.keypoints.xy) > 0 and len(rf.boxes) > 0:
                    ki = int(rf.boxes.conf.argmax())
                    conf = float(rf.boxes.conf[ki].cpu().item())
                    kpts = rf.keypoints.xy[ki].cpu().numpy()
                    norm = self._normalize_neck_quad(
                        kpts, w, h,
                        nut_on_right_hint=force_nut_on_right,
                        fretting_pt_xy=fretting_pt_xy,
                        picking_pt_xy=picking_pt_xy,
                        semantic_order_nk=True,
                    )
                    if norm is not None:
                        norm["confidence"] = conf
                        norm["score"] = conf * 1.00
                        norm["source"] = f"yolo_nk_full:{self.active_nk_name}"
                        candidates.append(norm)
            except Exception as exc:
                logger.debug("YOLO full pose 추론 생략: %s", exc)

        # (3) 전체 프레임 YOLO-OBB 추론 (슬롯형 클래식 헤드스톡 배제 및 어두운 무대에 강점)
        if self.obb_model is not None:
            try:
                ro = self.obb_model.predict(frame_bgr, conf=max(conf_thresh, 0.28), verbose=False, device=self.device)[0]
                if ro.obb is not None and len(ro.obb) > 0:
                    oi = int(ro.obb.conf.argmax())
                    conf = float(ro.obb.conf[oi].cpu().item())
                    pts_obb = ro.obb.xyxyxyxy[oi].cpu().numpy()
                    norm = self._normalize_neck_quad(
                        pts_obb, w, h,
                        nut_on_right_hint=force_nut_on_right,
                        fretting_pt_xy=fretting_pt_xy,
                        picking_pt_xy=picking_pt_xy,
                        semantic_order_nk=False,
                    )
                    if norm is not None:
                        norm["confidence"] = conf
                        norm["score"] = conf
                        norm["source"] = "yolo_obb_full"
                        candidates.append(norm)
            except Exception as exc:
                logger.debug("YOLO OBB 추론 생략: %s", exc)

        if not candidates:
            return {"confident": False, "corners_img": None, "confidence": 0.0, "source": "none"}

        # 운지 손 중심이 검출된 지판 폴리곤 근처에 있는지 교차 검증한다.
        # - 실제 배경(창틀·책장·벽면 등) 오검출이 운지 손에서 화면 대각선의 18% 이상 멀리 떨어진 경우
        #   하드 게이트로 기각하여 합성/복잡 배경 테스트와 실영상 모두에서 안전성을 보장한다.
        if fretting_pt_xy is not None:
            fx, fy = float(fretting_pt_xy[0]), float(fretting_pt_xy[1])
            diag = max(1.0, float(np.hypot(w, h)))
            filtered: List[Dict[str, Any]] = []
            for c in candidates:
                poly = np.asarray(c["corners_img"], dtype=np.float32)
                dist = abs(float(cv2.pointPolygonTest(poly, (fx, fy), True)))
                if dist <= max(c["h_end_px"] * 1.1, diag * 0.05):
                    c["score"] *= 1.25
                    filtered.append(c)
                elif dist <= diag * 0.18:
                    c["score"] *= 0.65
                    filtered.append(c)
            candidates = filtered

        if not candidates:
            return {"confident": False, "corners_img": None, "confidence": 0.0, "source": "none"}

        best = max(candidates, key=lambda c: float(c["score"]))
        best["confident"] = True
        best.pop("score", None)
        return best


@lru_cache(maxsize=2)
def get_yolo_fretboard_detector(device_key: str = "auto") -> YoloFretboardPoseDetector:
    """실제 기타 이미지 학습 YOLO 지판 검출기 프로세스 싱글톤 반환."""
    return YoloFretboardPoseDetector(device_key=device_key)
