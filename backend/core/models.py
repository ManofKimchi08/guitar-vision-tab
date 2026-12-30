"""Pydantic schemas, constants, and tuning tables for GuitarVisionTab."""

from __future__ import annotations

from typing import Dict, List, Literal, Optional, Tuple
from pydantic import BaseModel, Field

NOTE_NAMES_SHARP: List[str] = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
STANDARD_TUNING_MIDI: List[int] = [40, 45, 50, 55, 59, 64]

# String convention everywhere:
#   string 1 = High E (E4, MIDI 64 in Standard Tuning)
#   string 6 = Low  E (E2, MIDI 40 in Standard Tuning)
TUNING_PRESETS: Dict[str, Dict[int, int]] = {
    "standard": {1: 64, 2: 59, 3: 55, 4: 50, 5: 45, 6: 40},
    "drop_d": {1: 64, 2: 59, 3: 55, 4: 50, 5: 45, 6: 38},
    "half_step_down": {1: 63, 2: 58, 3: 54, 4: 49, 5: 44, 6: 39},
    "full_step_down": {1: 62, 2: 57, 3: 53, 4: 48, 5: 43, 6: 38},
    "drop_c": {1: 62, 2: 57, 3: 53, 4: 48, 5: 43, 6: 36},
    "dadgad": {1: 62, 2: 57, 3: 55, 4: 50, 5: 45, 6: 38},
    "open_d": {1: 62, 2: 57, 3: 54, 4: 50, 5: 45, 6: 38},
    "open_g": {1: 62, 2: 59, 3: 55, 4: 50, 5: 43, 6: 38},
    "facgce": {1: 64, 2: 60, 3: 55, 4: 48, 5: 45, 6: 41},
}

TUNING_LABELS: Dict[str, str] = {
    "auto": "자동 감지 (영상+오디오 역산)",
    "standard": "Standard (E A D G B E)",
    "drop_d": "Drop D (D A D G B E)",
    "half_step_down": "Half-Step Down (Eb Ab Db Gb Bb Eb)",
    "full_step_down": "Full-Step Down (D G C F A D)",
    "drop_c": "Drop C (C G C F A D)",
    "dadgad": "DADGAD (D A D G A D)",
    "open_d": "Open D (D A D F# A D)",
    "open_g": "Open G (D G D G B D)",
    "facgce": "FACGCE (F A C G C E)",
    "custom": "직접 지정 (6줄 커스텀)",
}


def midi_list_to_open_map(midi_6_to_1: List[int]) -> Dict[int, int]:
    """Convert [string_6_low .. string_1_high] MIDI list to {1: high .. 6: low} dict."""
    if len(midi_6_to_1) != 6:
        raise ValueError("커스텀 튜닝은 6번줄~1번줄까지 6개 음정이어야 합니다.")
    clamped = [max(28, min(76, int(m))) for m in midi_6_to_1]
    return {6 - i: clamped[i] for i in range(6)}


def open_map_to_midi_list(open_map: Dict[int, int]) -> List[int]:
    """Convert {1: high .. 6: low} dict to [string_6_low .. string_1_high] MIDI list."""
    return [int(open_map[s]) for s in (6, 5, 4, 3, 2, 1)]


def format_tuning_notes(midi_6_to_1: List[int]) -> str:
    """Format 6-string MIDI list into readable SPN names e.g. 'D2 A2 D3 F#3 A3 D4'."""
    parts: List[str] = []
    for m in midi_6_to_1:
        mi = int(m)
        parts.append(f"{NOTE_NAMES_SHARP[mi % 12]}{(mi // 12) - 1}")
    return " ".join(parts)


def resolve_open_tuning_map(
    tuning: str,
    custom_tuning_midi: Optional[List[int]] = None,
) -> Dict[int, int]:
    """Resolve active {string_num: open_midi} tuning map from preset name or custom MIDI list."""
    if custom_tuning_midi and len(custom_tuning_midi) == 6 and (
        tuning == "custom" or tuning not in TUNING_PRESETS
    ):
        return midi_list_to_open_map(custom_tuning_midi)
    return dict(TUNING_PRESETS.get(tuning, TUNING_PRESETS["standard"]))

INFERENCE_SOURCE_LABELS: Dict[str, str] = {
    "audio_visual_fused": "오디오+양손 비전 융합",
    "partial_fret_anchored": "부분 지판 오디오 역산",
    "missing_left_hand_ergonomic": "왼손 미노출 인체공학 유추",
    "missing_right_hand_microtiming": "오른손 미노출 발음시차 유추",
    "audio_only_interpolated": "컷전환/비가시 구간 보간 유추",
    "user_edited": "사용자 수동 수정",
}


class DeviceStatus(BaseModel):
    requested_mode: Literal["auto", "gpu", "cpu"] = "auto"
    active_backend: str = "cpu"
    device_name: str = "CPU"
    ort_providers: List[str] = Field(default_factory=lambda: ["CPUExecutionProvider"])
    torch_device: str = "cpu"
    gpu_available: bool = False
    details: str = ""


class MediaMeta(BaseModel):
    session_id: str
    source_type: Literal["upload", "youtube", "demo"]
    title: str
    duration_sec: float
    fps: float
    width: int
    height: int
    has_video: bool = True
    has_audio: bool = True
    clip_start_sec: Optional[float] = None
    clip_end_sec: Optional[float] = None


class DiagnosticWarning(BaseModel):
    code: str
    severity: Literal["warning", "info"] = "warning"
    title: str
    message: str
    fallback_strategy: str


class PreflightReport(BaseModel):
    session_id: str
    sampled_frames: int
    fretboard_visibility: Literal["full", "partial", "none"]
    fretboard_full_rate: float
    fretboard_partial_rate: float
    left_hand_detection_rate: float
    right_hand_detection_rate: float
    cut_transition_count: int
    unusable_frame_ratio: float
    detected_guitar_type: Literal["acoustic", "electric_clean", "electric_high_gain"]
    detected_tuning: str = "standard"
    detected_tuning_label: str = "Standard (E A D G B E)"
    detected_tuning_midi: List[int] = Field(default_factory=lambda: list(STANDARD_TUNING_MIDI))
    backing_track_detected: bool
    has_warnings: bool
    warnings: List[DiagnosticWarning] = Field(default_factory=list)
    preview_image_url: str = ""
    sample_quad: Optional[List[List[float]]] = None


class FretAlternative(BaseModel):
    string: int
    fret: int


class TabNoteEvent(BaseModel):
    id: str
    time_sec: float
    duration_sec: float
    midi_pitch: int
    note_name: str
    string: int = Field(ge=1, le=6)
    fret: int = Field(ge=0, le=24)
    finger: int = Field(default=0, ge=0, le=4)
    stroke: Literal["down", "up", "none"] = "none"
    techniques: List[str] = Field(default_factory=list)
    bend_semitones: float = 0.0
    chord_name: Optional[str] = None
    confidence: float = 0.85
    visual_confidence: float = 0.0
    is_inferred: bool = False
    inference_source: str = "audio_visual_fused"
    alternatives: List[FretAlternative] = Field(default_factory=list)


class ChordTimelineItem(BaseModel):
    time_sec: float
    duration_sec: float
    chord_name: str
    is_inferred: bool = False


class VisionOverlayFrame(BaseModel):
    time_sec: float
    fretboard_quad: Optional[List[List[float]]] = None
    fret_lines: List[List[List[float]]] = Field(default_factory=list)
    string_lines: List[List[List[float]]] = Field(default_factory=list)
    left_hand_landmarks: Optional[List[List[float]]] = None
    right_hand_landmarks: Optional[List[List[float]]] = None
    left_hand_finger_curls: Optional[List[float]] = None
    fretboard_confidence: float = 0.0
    active_fret_window: Optional[Tuple[int, int]] = None
    fret_offset: int = 0
    is_barre: bool = False
    detected_stroke: Literal["down", "up", "none"] = "none"
    visibility_mode: str = "full"


class TranscriptionRequest(BaseModel):
    guitar_type: Literal["auto", "acoustic", "electric_clean", "electric_high_gain"] = "auto"
    tuning: str = "standard"
    custom_tuning_midi: Optional[List[int]] = None
    capo: int = Field(default=0, ge=0, le=12)
    left_handed: bool = False
    use_demucs: bool = False
    device_mode: Literal["auto", "gpu", "cpu"] = "auto"
    manual_quad: Optional[List[List[float]]] = None
    manual_quad_time_sec: float = 0.0
    manual_ref_fret: int = Field(default=12, ge=3, le=20)


class NoteUpdateRequest(BaseModel):
    string: Optional[int] = Field(default=None, ge=1, le=6)
    fret: Optional[int] = Field(default=None, ge=0, le=24)
    stroke: Optional[Literal["down", "up", "none"]] = None
    techniques: Optional[List[str]] = None
    finger: Optional[int] = Field(default=None, ge=0, le=4)


class TranscriptionResult(BaseModel):
    session_id: str
    title: str
    bpm: float
    guitar_type: str
    tuning: str
    tuning_label: str = "Standard (E A D G B E)"
    tuning_midi: List[int] = Field(default_factory=lambda: list(STANDARD_TUNING_MIDI))
    tuning_auto_detected: bool = False
    capo: int
    left_handed: bool
    device_used: DeviceStatus
    preflight: Optional[PreflightReport] = None
    notes: List[TabNoteEvent]
    chords_timeline: List[ChordTimelineItem]
    vision_overlays: List[VisionOverlayFrame]
    alphatex: str
    inferred_note_count: int
    total_note_count: int


class JobStatus(BaseModel):
    session_id: str
    status: Literal["queued", "running", "completed", "failed"]
    stage: str = ""
    percent: int = 0
    error: Optional[str] = None
    result: Optional[TranscriptionResult] = None
