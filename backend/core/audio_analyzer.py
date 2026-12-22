"""Audio analysis for acoustic & electric guitar: timbre classification, Demucs isolation,
Basic Pitch ONNX transcription, high-gain overtone suppression, playing techniques, and micro-timing strum."""

from __future__ import annotations

import logging
import pathlib
from typing import Any, Dict, List, Optional, Tuple

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import butter, filtfilt

from .device_manager import resolve_device
from .models import DeviceStatus

logger = logging.getLogger(__name__)

# Timbre-specific Basic Pitch inference thresholds
TIMBRE_PARAMS: Dict[str, Dict[str, Any]] = {
    "acoustic": {
        "onset_threshold": 0.46,
        "frame_threshold": 0.30,
        "minimum_note_length": 55.0,
        "min_freq": 60.0,
        "max_freq": 1400.0,
    },
    "electric_clean": {
        "onset_threshold": 0.50,
        "frame_threshold": 0.33,
        "minimum_note_length": 55.0,
        "min_freq": 60.0,
        "max_freq": 1600.0,
    },
    "electric_high_gain": {
        "onset_threshold": 0.58,
        "frame_threshold": 0.40,
        "minimum_note_length": 60.0,
        "min_freq": 60.0,
        "max_freq": 1800.0,
    },
}


def classify_guitar_timbre(y: np.ndarray, sr: int) -> str:
    """Classify guitar audio into acoustic, electric_clean, or electric_high_gain."""
    if len(y) < 2048 or float(np.max(np.abs(y))) < 1e-4:
        return "acoustic"

    sample = y[: min(len(y), int(15 * sr))].astype(np.float32)
    rms = float(np.sqrt(np.mean(sample ** 2)) + 1e-9)
    peak = float(np.max(np.abs(sample)))
    crest = peak / rms

    # Spectral energy distribution
    win = np.hanning(len(sample))
    spec = np.abs(np.fft.rfft(sample * win))
    freqs = np.fft.rfftfreq(len(sample), d=1.0 / sr)
    total_e = float(np.sum(spec ** 2) + 1e-9)
    high_harm_ratio = float(np.sum(spec[(freqs >= 1800.0) & (freqs <= 6000.0)] ** 2) / total_e)
    low_body_ratio = float(np.sum(spec[(freqs >= 80.0) & (freqs <= 260.0)] ** 2) / total_e)

    # Zero-crossing & spectral flatness
    flatness = float(np.mean(librosa.feature.spectral_flatness(y=sample)))
    _, y_perc = librosa.effects.hpss(sample)
    perc_ratio = float(np.sum(y_perc ** 2) / (np.sum(sample ** 2) + 1e-9))

    # High-gain distorted electric: heavily compressed crest factor or rich upper harmonics
    if (crest < 2.2) or (crest < 5.6 and high_harm_ratio > 0.08) or (crest < 4.5 and flatness > 0.015):
        return "electric_high_gain"
    if perc_ratio > 0.20 or (low_body_ratio > 0.45 and high_harm_ratio < 0.06 and crest > 3.2):
        return "acoustic"
    return "electric_clean"


def highpass_filter(y: np.ndarray, sr: int, cutoff_hz: float = 70.0) -> np.ndarray:
    if len(y) < 32:
        return y
    nyq = 0.5 * sr
    norm = min(0.95, max(0.001, cutoff_hz / nyq))
    b, a = butter(4, norm, btype="high", analog=False)
    return filtfilt(b, a, y).astype(np.float32)


def isolate_guitar_demucs(audio_path: Path, out_path: Path, device_status: DeviceStatus) -> Path:
    """Optionally isolate the guitar stem using Demucs htdemucs_6s."""
    try:
        import torch  # type: ignore
        from demucs.apply import apply_model  # type: ignore
        from demucs.pretrained import get_model  # type: ignore

        y, sr = sf.read(str(audio_path), dtype="float32")
        if y.ndim == 1:
            stereo = np.stack([y, y], axis=0)
        else:
            stereo = y[:, :2].T

        model = get_model("htdemucs_6s")
        target_sr = model.samplerate
        if sr != target_sr:
            stereo = np.stack([
                librosa.resample(stereo[0], orig_sr=sr, target_sr=target_sr),
                librosa.resample(stereo[1], orig_sr=sr, target_sr=target_sr),
            ], axis=0)

        dev = device_status.torch_device if (device_status.torch_device == "cuda" and torch.cuda.is_available()) else "cpu"
        model.to(dev)
        wav_t = torch.from_numpy(stereo).unsqueeze(0).to(dev)
        with torch.no_grad():
            sources = apply_model(model, wav_t, device=dev, shifts=0, split=True, progress=False)[0]

        src_names = list(model.sources)
        if "guitar" in src_names:
            guitar_idx = src_names.index("guitar")
            stem = sources[guitar_idx].cpu().numpy()
        else:
            # Fallback to 'other' stem if model lacks explicit guitar stem
            other_idx = src_names.index("other") if "other" in src_names else 0
            stem = sources[other_idx].cpu().numpy()

        mono = np.mean(stem, axis=0).astype(np.float32)
        sf.write(str(out_path), mono, target_sr)
        return out_path
    except Exception as exc:
        logger.warning("Demucs guitar isolation failed (%s); falling back to original audio.", exc)
        return audio_path


def suppress_high_gain_overtones(raw_notes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Remove distortion-induced +12 (octave) and +19 (12th) harmonic ghost notes."""
    if not raw_notes:
        return raw_notes

    ordered = sorted(raw_notes, key=lambda n: (n["start_sec"], -n["amplitude"]))
    kept: List[Dict[str, Any]] = []
    for cand in ordered:
        is_ghost = False
        for base in kept:
            if abs(cand["start_sec"] - base["start_sec"]) <= 0.035:
                interval = cand["midi_pitch"] - base["midi_pitch"]
                if interval in (12, 19, 24) and cand["amplitude"] < base["amplitude"] * 0.65:
                    is_ghost = True
                    break
        if not is_ghost:
            kept.append(cand)
    return kept


def _estimate_strum_direction_audio(y: np.ndarray, sr: int, onset_sec: float) -> str:
    """Infer strum direction from micro-timing arrival lag between low strings (80-240Hz) and high strings (320-1100Hz)."""
    i0 = max(0, int((onset_sec - 0.015) * sr))
    i1 = min(len(y), int((onset_sec + 0.050) * sr))
    seg = y[i0:i1]
    if len(seg) < 128:
        return "none"

    nyq = 0.5 * sr
    b_lo, a_lo = butter(3, [80.0 / nyq, min(0.95, 240.0 / nyq)], btype="band")
    b_hi, a_hi = butter(3, [320.0 / nyq, min(0.95, 1100.0 / nyq)], btype="band")

    e_lo = np.abs(filtfilt(b_lo, a_lo, seg))
    e_hi = np.abs(filtfilt(b_hi, a_hi, seg))

    t_axis = np.arange(len(seg), dtype=np.float64) / sr
    sum_lo = float(np.sum(e_lo))
    sum_hi = float(np.sum(e_hi))
    if sum_lo < 1e-4 or sum_hi < 1e-4:
        return "none"

    c_lo = float(np.sum(t_axis * e_lo) / sum_lo)
    c_hi = float(np.sum(t_axis * e_hi) / sum_hi)
    dt_ms = (c_hi - c_lo) * 1000.0

    # Positive dt_ms => low strings struck first => downstroke
    if dt_ms > 2.8:
        return "down"
    if dt_ms < -2.8:
        return "up"
    return "none"


def _run_basic_pitch_onnx(
    wav_path: Path,
    params: Dict[str, Any],
    device_status: DeviceStatus,
) -> List[Dict[str, Any]]:
    import basic_pitch  # type: ignore
    import onnxruntime as ort  # type: ignore
    from basic_pitch.inference import Model, predict  # type: ignore

    onnx_path = pathlib.Path(basic_pitch.__file__).parent / "saved_models/icassp_2022/nmp.onnx"
    bp_model = Model(onnx_path)

    sess_opts = ort.SessionOptions()
    sess_opts.log_severity_level = 3
    try:
        bp_model.model = ort.InferenceSession(
            str(onnx_path),
            sess_options=sess_opts,
            providers=device_status.ort_providers,
        )
    except Exception as exc:
        logger.warning("Falling back to CPUExecutionProvider for Basic Pitch ONNX: %s", exc)
        bp_model.model = ort.InferenceSession(
            str(onnx_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )

    _, _, note_events = predict(
        str(wav_path),
        model_or_model_path=bp_model,
        onset_threshold=float(params["onset_threshold"]),
        frame_threshold=float(params["frame_threshold"]),
        minimum_note_length=float(params["minimum_note_length"]),
        minimum_frequency=float(params["min_freq"]),
        maximum_frequency=float(params["max_freq"]),
        multiple_pitch_bends=True,
        melodia_trick=True,
    )

    out: List[Dict[str, Any]] = []
    for start_t, end_t, pitch, amp, pitch_bend in note_events:
        midi = int(round(pitch))
        if midi < 36 or midi > 92:
            continue
        bends = [float(x) for x in pitch_bend] if pitch_bend is not None else []
        out.append({
            "start_sec": float(start_t),
            "end_sec": float(max(start_t + 0.05, end_t)),
            "duration_sec": float(max(0.05, end_t - start_t)),
            "midi_pitch": midi,
            "amplitude": float(amp),
            "pitch_bends": bends,
        })
    return out


def _annotate_techniques(
    notes: List[Dict[str, Any]],
    y: np.ndarray,
    sr: int,
    bpm: float,
) -> List[Dict[str, Any]]:
    if not notes:
        return notes

    hop = 512
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr, hop_length=hop)[0]
    flatness = librosa.feature.spectral_flatness(y=y, hop_length=hop)[0]

    notes = sorted(notes, key=lambda n: (n["start_sec"], n["midi_pitch"]))

    # Group chords within 38ms for micro-timing strum direction
    chord_groups: List[List[int]] = []
    cur_group: List[int] = []
    for idx, n in enumerate(notes):
        if not cur_group:
            cur_group = [idx]
        elif abs(n["start_sec"] - notes[cur_group[0]]["start_sec"]) <= 0.038:
            cur_group.append(idx)
        else:
            chord_groups.append(cur_group)
            cur_group = [idx]
    if cur_group:
        chord_groups.append(cur_group)

    beat_sec = 60.0 / max(40.0, bpm)

    for grp in chord_groups:
        t0 = notes[grp[0]]["start_sec"]
        audio_strum = _estimate_strum_direction_audio(y, sr, t0) if len(grp) >= 2 else "none"
        for idx in grp:
            notes[idx]["audio_strum"] = audio_strum

    for i, n in enumerate(notes):
        techniques: List[str] = []
        bend_semis = 0.0
        bends = n.get("pitch_bends") or []
        if len(bends) >= 4:
            # Basic Pitch pitch_bends are in 1/3 semitone bins around 0
            semis = np.array(bends, dtype=np.float32) / 3.0
            max_b = float(np.max(semis))
            min_b = float(np.min(semis))
            if max_b >= 0.45:
                techniques.append("bend")
                bend_semis = round(max_b * 2.0) / 2.0
            elif (max_b - min_b) >= 0.35 and np.std(semis) >= 0.12:
                # Check oscillation sign flips for vibrato
                centered = semis - np.mean(semis)
                zero_cross = int(np.sum(np.diff(np.signbit(centered))))
                if zero_cross >= 3:
                    techniques.append("vibrato")

        # Spectral frame inspection at note onset
        f_idx = min(len(onset_env) - 1, max(0, int((n["start_sec"] * sr) / hop)))
        f_end = min(len(onset_env), f_idx + max(2, int((0.09 * sr) / hop)))
        local_centroid = float(np.mean(centroid[f_idx:f_end])) if f_end > f_idx else 1500.0
        local_flat = float(np.mean(flatness[f_idx:f_end])) if f_end > f_idx else 0.05

        if n["duration_sec"] < 0.14 and local_flat > 0.30:
            techniques.append("dead_note")
        elif n["midi_pitch"] < 60 and local_centroid < 920.0 and n["duration_sec"] < 0.35:
            techniques.append("palm_mute")

        # Legato (hammer-on / pull-off / slide) relative to immediate predecessor
        if i > 0:
            prev = notes[i - 1]
            gap = n["start_sec"] - prev["start_sec"]
            dp = n["midi_pitch"] - prev["midi_pitch"]
            if 0.045 <= gap <= min(0.32, beat_sec * 0.6) and 1 <= abs(dp) <= 7:
                prev_f = min(len(onset_env) - 1, max(0, int((prev["start_sec"] * sr) / hop)))
                cur_pk = float(np.max(onset_env[max(0, f_idx - 1): min(len(onset_env), f_idx + 2)]))
                prv_pk = float(np.max(onset_env[max(0, prev_f - 1): min(len(onset_env), prev_f + 2)])) + 1e-6
                if cur_pk < 0.55 * prv_pk:
                    techniques.append("hammer_on" if dp > 0 else "pull_off")
                elif len(prev.get("pitch_bends") or []) >= 2:
                    prev_tail = float(prev["pitch_bends"][-1]) / 3.0
                    if (dp > 0 and prev_tail > 0.35) or (dp < 0 and prev_tail < -0.35):
                        techniques.append("slide_up" if dp > 0 else "slide_down")

        n["techniques"] = techniques
        n["bend_semitones"] = float(bend_semis)

    return notes


def analyze_audio(
    session_dir: Path,
    guitar_type_override: str = "auto",
    use_demucs: bool = False,
    device_status: Optional[DeviceStatus] = None,
) -> Dict[str, Any]:
    """Run full audio analysis returning BPM, detected guitar type, and raw note events."""
    dev = device_status or resolve_device("auto")
    orig_wav = session_dir / "audio.wav"
    if not orig_wav.exists():
        raise FileNotFoundError(f"Audio file missing: {orig_wav}")

    work_wav = orig_wav
    if use_demucs:
        work_wav = isolate_guitar_demucs(orig_wav, session_dir / "audio_isolated.wav", dev)

    y, sr = sf.read(str(work_wav), dtype="float32")
    if y.ndim > 1:
        y = np.mean(y, axis=1)

    detected_type = (
        classify_guitar_timbre(y, sr)
        if guitar_type_override == "auto"
        else guitar_type_override
    )
    if detected_type not in TIMBRE_PARAMS:
        detected_type = "acoustic"

    # Filtered temporary wav for cleaner pitch inference (55Hz preserves Drop C / D2 fundamentals)
    y_filt = highpass_filter(y, sr, cutoff_hz=55.0)
    filt_wav = session_dir / "audio_filtered.wav"
    sf.write(str(filt_wav), y_filt, sr)

    params = TIMBRE_PARAMS[detected_type]
    raw_notes = _run_basic_pitch_onnx(filt_wav, params, dev)

    if detected_type == "electric_high_gain":
        raw_notes = suppress_high_gain_overtones(raw_notes)

    # BPM estimation
    try:
        tempo_arr, _ = librosa.beat.beat_track(y=y_filt, sr=sr)
        bpm_val = float(np.atleast_1d(tempo_arr)[0])
        if not (45.0 <= bpm_val <= 220.0):
            bpm_val = 120.0
    except Exception:
        bpm_val = 120.0
    bpm_val = round(bpm_val, 1)

    annotated_notes = _annotate_techniques(raw_notes, y_filt, sr, bpm_val)

    return {
        "guitar_type": detected_type,
        "bpm": bpm_val,
        "notes": annotated_notes,
        "duration_sec": float(len(y) / max(1, sr)),
    }
