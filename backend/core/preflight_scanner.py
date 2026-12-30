"""Fast 2-3s pre-flight visibility & audio diagnostic scanner."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import librosa
import numpy as np
import soundfile as sf

from .models import (
    STANDARD_TUNING_MIDI,
    TUNING_LABELS,
    TUNING_PRESETS,
    DiagnosticWarning,
    PreflightReport,
    open_map_to_midi_list,
)
from .vision_fretboard import build_grid_from_quad, detect_fretboard_frame
from .vision_hands import HandTracker
from .vision_neural import PoseArmTracker, get_neural_segmenter, get_yolo_fretboard_detector


def quick_estimate_bass_tuning(audio_path: Path) -> Tuple[str, str, List[int]]:
    """Detect low sub-standard bass fundamentals (C2/D2/Eb2) via YIN + FFT fundamental check."""
    try:
        y, sr = sf.read(str(audio_path), dtype="float32")
    except Exception:
        return "standard", TUNING_LABELS["standard"], list(STANDARD_TUNING_MIDI)
    if y.ndim > 1:
        y = np.mean(y, axis=1)
    y = y[: min(len(y), int(15 * sr))]
    if len(y) < 8192 or float(np.max(np.abs(y))) < 1e-4:
        return "standard", TUNING_LABELS["standard"], list(STANDARD_TUNING_MIDI)

    frame_len = 4096
    hop = 1024
    f0 = librosa.yin(y, fmin=61.0, fmax=340.0, sr=sr, frame_length=frame_len, hop_length=hop)
    rms = librosa.feature.rms(y=y, frame_length=frame_len, hop_length=hop)[0]
    n_frames = min(len(f0), len(rms))
    f0 = f0[:n_frames]
    rms = rms[:n_frames]
    rms_thresh = max(1e-3, float(np.percentile(rms, 45)))

    detected_midis: set[int] = set()
    for target_midi in (36, 37, 38, 39, 40):
        target_hz = 440.0 * (2.0 ** ((target_midi - 69.0) / 12.0))
        run_start = -1
        for i in range(n_frames):
            hz = float(f0[i])
            ok = False
            if rms[i] >= rms_thresh and hz > 0.0:
                midi_f = 69.0 + 12.0 * np.log2(hz / 440.0)
                if abs(midi_f - target_midi) <= 0.30:
                    ok = True
            if ok:
                if run_start < 0:
                    run_start = i
            else:
                if run_start >= 0 and (i - run_start) >= 5:
                    if _verify_fft_fundamental(y, sr, run_start * hop, i * hop + frame_len, target_hz):
                        detected_midis.add(target_midi)
                        break
                run_start = -1
        if run_start >= 0 and (n_frames - run_start) >= 5 and target_midi not in detected_midis:
            if _verify_fft_fundamental(y, sr, run_start * hop, n_frames * hop + frame_len, target_hz):
                detected_midis.add(target_midi)

    if 36 in detected_midis:
        return "drop_c", TUNING_LABELS["drop_c"], open_map_to_midi_list(TUNING_PRESETS["drop_c"])
    if 38 in detected_midis:
        return "drop_d", "Drop D / DADGAD 계열 (D2 저음 감지)", open_map_to_midi_list(TUNING_PRESETS["drop_d"])
    if 39 in detected_midis and 40 not in detected_midis:
        return "half_step_down", TUNING_LABELS["half_step_down"], open_map_to_midi_list(TUNING_PRESETS["half_step_down"])
    return "standard", TUNING_LABELS["standard"], list(STANDARD_TUNING_MIDI)


def _verify_fft_fundamental(y: np.ndarray, sr: int, i0: int, i1: int, target_hz: float) -> bool:
    seg = y[max(0, i0) : min(len(y), i1)]
    if len(seg) < 1024:
        return False
    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) ** 2
    freqs = np.fft.rfftfreq(len(seg), d=1.0 / sr)
    e1 = float(np.sum(spec[(freqs >= target_hz * 0.93) & (freqs <= target_hz * 1.07)]))
    e2 = float(np.sum(spec[(freqs >= target_hz * 1.86) & (freqs <= target_hz * 2.14)])) + 1e-9
    return e1 >= 0.08 * e2


def quick_audio_profile(audio_path: Path) -> tuple[str, bool]:
    """Quickly classify guitar timbre and check for heavy backing track (drums/bass)."""
    y, sr = sf.read(str(audio_path), dtype="float32")
    if y.ndim > 1:
        y = np.mean(y, axis=1)
    max_samples = min(len(y), int(12 * sr))
    y = y[:max_samples]
    if len(y) < 2048 or float(np.max(np.abs(y))) < 1e-4:
        return "acoustic", False

    rms = float(np.sqrt(np.mean(y ** 2)) + 1e-9)
    peak = float(np.max(np.abs(y)))
    crest = peak / rms

    spec = np.abs(np.fft.rfft(y * np.hanning(len(y))))
    freqs = np.fft.rfftfreq(len(y), d=1.0 / sr)
    total_e = float(np.sum(spec ** 2) + 1e-9)
    sub_bass_ratio = float(np.sum(spec[freqs < 72.0] ** 2) / total_e)
    high_harm_ratio = float(np.sum(spec[(freqs >= 1800.0) & (freqs <= 6000.0)] ** 2) / total_e)

    low_body_ratio = float(np.sum(spec[(freqs >= 80.0) & (freqs <= 260.0)] ** 2) / total_e)

    y_harm, y_perc = librosa.effects.hpss(y)
    perc_ratio = float(np.sum(y_perc ** 2) / (np.sum(y_harm ** 2) + np.sum(y_perc ** 2) + 1e-9))

    if (crest < 2.2) or (crest < 5.5 and high_harm_ratio > 0.08):
        guitar_type = "electric_high_gain"
    elif perc_ratio > 0.20 or (low_body_ratio > 0.45 and high_harm_ratio < 0.06 and crest > 3.2):
        guitar_type = "acoustic"
    else:
        guitar_type = "electric_clean"

    backing_detected = bool(sub_bass_ratio > 0.16 and perc_ratio > 0.34)
    return guitar_type, backing_detected


def run_preflight_scan(
    session_id: str,
    session_dir: Path,
    left_handed: bool = False,
    max_samples: int = 32,
) -> PreflightReport:
    video_path = session_dir / "video.mp4"
    audio_path = session_dir / "audio.wav"
    preview_path = session_dir / "preview.jpg"

    cap = cv2.VideoCapture(str(video_path))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)

    sample_indices = (
        np.linspace(0, max(0, total_frames - 1), num=min(max_samples, max(1, total_frames)), dtype=int)
        if total_frames > 0
        else np.array([0], dtype=int)
    )

    demo_lm_path = session_dir / "demo_landmarks.json"
    demo_lm_data = json.loads(demo_lm_path.read_text(encoding="utf-8")) if demo_lm_path.exists() else None

    hand_tracker = HandTracker()
    pose_tracker = PoseArmTracker()
    neural_seg = get_neural_segmenter("cpu")
    # 사전 진단 스캔에도 실제 기타 이미지 YOLO 지판 검출기를 연동해 일관된 가시성 판정 수행
    yolo_det = get_yolo_fretboard_detector("auto")
    cached_neural: Optional[dict] = None
    last_neural_i = -999
    full_count = 0
    partial_count = 0
    lh_count = 0
    rh_count = 0
    unusable_count = 0
    cut_count = 0

    prev_hist: Optional[np.ndarray] = None
    prev_small: Optional[np.ndarray] = None
    prev_mean_g = 0.0
    sample_quad: Optional[List[List[float]]] = None
    best_preview_frame: Optional[np.ndarray] = None
    best_preview_score = -1.0

    try:
        for s_loop_i, idx in enumerate(sample_indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if not ok or frame is None:
                continue

            gray_pf = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            mean_g = float(np.mean(gray_pf))
            small_g = cv2.resize(gray_pf, (64, 36)).astype(np.float32)
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
            cv2.normalize(hist, hist)
            is_cut_pf = False
            if prev_hist is not None and prev_small is not None and prev_mean_g >= 18.0 and mean_g >= 18.0:
                corr = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL))
                spatial_diff = float(np.mean(np.abs((small_g - mean_g) - (prev_small - prev_mean_g))))
                if corr < 0.48 or spatial_diff > 24.0:
                    cut_count += 1
                    is_cut_pf = True
                    cached_neural = None
                    hand_tracker.reset_temporal_state()
            prev_hist = hist
            prev_small = small_g
            prev_mean_g = mean_g

            t_sec = idx / max(1.0, fps)
            demo_hint = None
            if demo_lm_data:
                demo_hint = min(demo_lm_data, key=lambda d: abs(d["time_sec"] - t_sec))

            rich_hands = hand_tracker.detect_raw_hands_rich(frame)
            pose_arms = pose_tracker.detect_arms(frame) if rich_hands else None
            if neural_seg.ready and (cached_neural is None or is_cut_pf or (s_loop_i - last_neural_i) >= 4):
                pre_roles_0 = hand_tracker.estimate_hand_roles_prior(
                    frame, rich_hands, pose_arms=pose_arms, neural_seg=None, left_handed=left_handed
                )
                cached_neural = neural_seg.segment_guitar(
                    frame,
                    fretting_pt_xy=pre_roles_0["fretting_hand_xy"],
                    picking_pt_xy=pre_roles_0["picking_hand_xy"],
                )
                last_neural_i = s_loop_i

            role_prior = hand_tracker.estimate_hand_roles_prior(
                frame, rich_hands, pose_arms=pose_arms, neural_seg=cached_neural, left_handed=left_handed
            )
            h_img, w_img = frame.shape[:2]
            hand_hint_ys = role_prior["hand_hint_ys"]
            hand_hint_pts = role_prior["hand_hint_pts"]
            if not rich_hands and demo_hint and demo_hint.get("left_hand"):
                lh_demo = demo_hint["left_hand"]
                hand_hint_pts = [[(lh_demo[lm_idx][0] * w_img, lh_demo[lm_idx][1] * h_img) for lm_idx in (8, 12, 16, 20)]]
                hand_hint_ys = [lh_demo[lm_idx][1] * h_img for lm_idx in (8, 12, 16, 20)]

            # MediaPipe 손 검출이 비어 있고 demo_landmarks 등 손 힌트 좌표만 존재하는 경우에도
            # 운지 손 근접 게이트가 동작하도록 중앙값 좌표를 유효 운지 손 중심으로 전달한다.
            eff_fretting_xy = role_prior["fretting_hand_xy"]
            if eff_fretting_xy is None and hand_hint_pts and hand_hint_pts[0]:
                pts0 = hand_hint_pts[0]
                eff_fretting_xy = (
                    float(np.median([p[0] for p in pts0])),
                    float(np.median([p[1] for p in pts0])),
                )

            yolo_p = None
            if yolo_det.ready:
                yolo_p = yolo_det.detect_fretboard(
                    frame,
                    fretting_pt_xy=eff_fretting_xy,
                    picking_pt_xy=role_prior["picking_hand_xy"],
                )

            fb = detect_fretboard_frame(
                frame,
                hand_hint_ys=hand_hint_ys,
                hand_hint_pts=hand_hint_pts,
                fretting_hand_xy=eff_fretting_xy,
                picking_hand_xy=role_prior["picking_hand_xy"],
                neural_prior=cached_neural,
                yolo_prior=yolo_p,
            )
            if fb["visibility"] == "full":
                full_count += 1
            elif fb["visibility"] == "partial":
                partial_count += 1

            grid = (
                build_grid_from_quad(fb["quad"], max_u_end=fb.get("max_u_end"))
                if fb.get("quad") is not None
                else None
            )
            hands = hand_tracker.detect_frame(
                frame,
                fretboard_quad=fb.get("quad"),
                H_img_to_norm=grid["H_img_to_norm"] if grid is not None else None,
                left_handed=left_handed,
                is_partial=(fb["visibility"] == "partial" and not fb.get("partial_12tet", False)),
                demo_hint=demo_hint,
                precomputed_rich_hands=rich_hands,
                pose_arms=pose_arms,
                neural_seg=cached_neural,
                locked_nut_on_right=bool(fb.get("nut_on_right", False)) if fb.get("quad") is not None else None,
            )
            has_lh = hands["left_hand"] is not None
            has_rh = hands["right_hand"] is not None
            if has_lh:
                lh_count += 1
            if has_rh:
                rh_count += 1

            if fb["visibility"] == "none" and not has_lh and not has_rh:
                unusable_count += 1

            score = (
                (2.0 if fb["visibility"] == "full" else (1.0 if fb["visibility"] == "partial" else 0.0))
                + (1.0 if has_lh else 0.0)
                + (1.0 if has_rh else 0.0)
            )
            if score > best_preview_score:
                best_preview_score = score
                best_preview_frame = frame.copy()
                if fb.get("quad"):
                    sample_quad = fb["quad"]
    finally:
        cap.release()
        hand_tracker.close()
        pose_tracker.close()

    if best_preview_frame is not None:
        cv2.imwrite(str(preview_path), best_preview_frame)

    n = max(1, len(sample_indices))
    full_rate = round(full_count / n, 3)
    partial_rate = round(partial_count / n, 3)
    lh_rate = round(lh_count / n, 3)
    rh_rate = round(rh_count / n, 3)
    unusable_ratio = round(unusable_count / n, 3)

    if full_rate >= 0.40:
        fb_vis = "full"
    elif (full_rate + partial_rate) >= 0.25:
        fb_vis = "partial"
    else:
        fb_vis = "none"

    guitar_type, backing_detected = quick_audio_profile(audio_path)
    det_tuning, det_tuning_label, det_tuning_midi = quick_estimate_bass_tuning(audio_path)

    warnings: List[DiagnosticWarning] = []
    if det_tuning != "standard":
        warnings.append(DiagnosticWarning(
            code="ALTERNATE_TUNING",
            severity="warning",
            title="변칙 튜닝(저음역 개방현 변화) 감지",
            message=f"정튜닝 최저음(E2)보다 낮은 저음이 지속 감지되었습니다: {det_tuning_label}.",
            fallback_strategy="분석 설정의 기타 튜닝을 '자동 감지 (영상+오디오 역산)'로 두면 손 위치와 음높이를 대조해 6줄 튜닝을 자동 판별합니다.",
        ))
    if fb_vis == "none":
        warnings.append(DiagnosticWarning(
            code="NO_FRETBOARD",
            severity="warning",
            title="기타 지판(프렛보드)이 선명히 식별되지 않음",
            message="영상에서 기타 넥/지판 윤곽이 충분히 검출되지 않았습니다(화질 저하, 어두운 조명 또는 전신 원거리 촬영 가능성).",
            fallback_strategy="첫 프레임에서 지판 4점을 직접 지정하시거나, 오디오 피치 및 인체공학 운지 최적화 유추 모드로 채보를 진행할 수 있습니다.",
        ))
    elif fb_vis == "partial":
        warnings.append(DiagnosticWarning(
            code="PARTIAL_FRETBOARD",
            severity="warning",
            title="기타 지판 일부만 화면에 노출됨 (너트/바디 잘림)",
            message=f"지판 전체 대신 일부 프렛 구간만 보입니다(전체 지판 비율 {int(full_rate*100)}%, 부분 비율 {int(partial_rate*100)}%).",
            fallback_strategy="화면 내 프렛선 간격 비율과 오디오 단일 기준음을 역산하는 '부분 지판 상대 위치 유추' 모드가 자동 적용됩니다.",
        ))

    if lh_rate < 0.45:
        warnings.append(DiagnosticWarning(
            code="LOW_LEFT_HAND",
            severity="warning",
            title="왼손(운지 손) 가시성 부족",
            message=f"전체 샘플 프레임 중 왼손 검출률이 {int(lh_rate*100)}%입니다(가림, 컷 전환 또는 원거리 촬영).",
            fallback_strategy="손이 보이지 않는 구간은 전후 포지션 보간 및 손가락 이동거리 최소화(Viterbi 인체공학) 유추로 운지를 생성하고 악보에 '유추 구간'으로 표시합니다.",
        ))

    if rh_rate < 0.45:
        warnings.append(DiagnosticWarning(
            code="LOW_RIGHT_HAND",
            severity="warning",
            title="오른손(스트로크/피킹 손) 미노출 또는 가시성 부족",
            message=f"오른손 검출률이 {int(rh_rate*100)}%로 낮아 피킹 궤적을 직접 추적하기 어렵습니다.",
            fallback_strategy="코드 발음 미세 시차(저음현↔고음현 ms 차이)와 박자 강약 패턴으로 다운(↓)/업(↑) 스트로크를 유추합니다.",
        ))

    if cut_count >= 2 or unusable_ratio > 0.25:
        warnings.append(DiagnosticWarning(
            code="CUT_TRANSITIONS",
            severity="warning",
            title="멀티캠 컷 편집 또는 가려진 구간 감지",
            message=f"급격한 화면 전환({cut_count}회) 또는 비가시 프레임({int(unusable_ratio*100)}%)이 포함되어 있습니다.",
            fallback_strategy="화면 전환 구간은 오디오 전용 분석 + 직전/직후 손 포지션 보간을 통해 연속성을 유지합니다.",
        ))

    if backing_detected:
        warnings.append(DiagnosticWarning(
            code="BACKING_TRACK",
            severity="warning",
            title="드럼·베이스 등 원곡 반주 혼입 감지",
            message="기타 외의 강한 저역(베이스) 및 타악기(드럼) 성분이 함께 들립니다.",
            fallback_strategy="분석 옵션에서 'Demucs 반주 분리'를 켜면 기타 트랙만 분리하여 훨씬 정확하게 채보할 수 있습니다.",
        ))

    has_warnings = any(w.severity == "warning" for w in warnings)

    report = PreflightReport(
        session_id=session_id,
        sampled_frames=n,
        fretboard_visibility=fb_vis,  # type: ignore[arg-type]
        fretboard_full_rate=full_rate,
        fretboard_partial_rate=partial_rate,
        left_hand_detection_rate=lh_rate,
        right_hand_detection_rate=rh_rate,
        cut_transition_count=cut_count,
        unusable_frame_ratio=unusable_ratio,
        detected_guitar_type=guitar_type,  # type: ignore[arg-type]
        detected_tuning=det_tuning,
        detected_tuning_label=det_tuning_label,
        detected_tuning_midi=det_tuning_midi,
        backing_track_detected=backing_detected,
        has_warnings=has_warnings,
        warnings=warnings,
        preview_image_url=f"/api/media/{session_id}/preview",
        sample_quad=sample_quad,
    )
    (session_dir / "preflight.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return report
