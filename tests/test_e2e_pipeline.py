"""End-to-end verification suite for GuitarVisionTab."""

from __future__ import annotations

import json
import shutil
import subprocess
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

import cv2
import guitarpro  # type: ignore
import numpy as np
import pretty_midi  # type: ignore
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from backend.api.server import app
from backend.core.audio_analyzer import analyze_audio, classify_guitar_timbre, suppress_high_gain_overtones
from backend.core.device_manager import resolve_device
from backend.core.fusion_inference import extract_video_observations, fuse_audio_and_vision
from backend.core.media_ingest import (
    WORKSPACE_SESSIONS,
    _fret_x_ratio,
    _karplus_strong,
    _midi_to_hz,
    _normalize_media,
    create_session_dir,
    generate_demo_session,
    ingest_youtube_video,
    parse_time_spec,
    validate_time_range,
)
from backend.core.preflight_scanner import run_preflight_scan

ROOT_DIR = Path(__file__).resolve().parent.parent
client = TestClient(app)


def _wait_for_job(session_id: str, timeout_sec: float = 90.0) -> dict:
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        resp = client.get(f"/api/jobs/{session_id}")
        assert resp.status_code == 200, resp.text
        data = resp.json()
        if data["status"] == "completed":
            return data
        if data["status"] == "failed":
            raise AssertionError(f"Job failed: {data.get('error')}")
        time.sleep(0.4)
    raise TimeoutError(f"Job {session_id} timed out after {timeout_sec}s")


def test_assets_and_static_serving() -> None:
    task_file = ROOT_DIR / "backend" / "models" / "hand_landmarker.task"
    assert task_file.exists() and task_file.stat().st_size > 7_000_000

    at_js = ROOT_DIR / "frontend" / "vendor" / "alphatab" / "alphaTab.min.js"
    bravura = ROOT_DIR / "frontend" / "vendor" / "alphatab" / "font" / "Bravura.woff2"
    sf2 = ROOT_DIR / "frontend" / "vendor" / "alphatab" / "soundfont" / "sonivox.sf2"
    assert at_js.exists() and bravura.exists() and sf2.exists()

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "GuitarVisionTab" in r_home.text
    assert 'id="settings-modal-root"' in r_home.text
    assert 'id="btn-open-settings"' in r_home.text
    assert 'id="minifret-pane"' in r_home.text

    for static_path in (
        "/css/styles.css",
        "/js/app.js",
        "/js/SourceInput.js",
        "/js/SettingsModal.js",
        "/js/Fretboard3DHand.js",
        "/js/SyncTabViewer.js",
        "/js/SyncVideoPlayer.js",
        "/js/MiniFretboard.js",
        "/js/DiagnosticModal.js",
        "/vendor/alphatab/alphaTab.min.js",
    ):
        r_mod = client.get(static_path)
        assert r_mod.status_code == 200, f"Failed static route: {static_path}"
        if static_path == "/js/Fretboard3DHand.js":
            assert "Fretboard3DHandGL" in r_mod.text
        if static_path == "/js/SyncTabViewer.js":
            assert "3D 손·지판" in r_mod.text
        if static_path == "/js/SyncVideoPlayer.js":
            assert "% 3 !== 0" in r_mod.text
            assert "fret_offset" in r_mod.text


def test_hardware_device_switching() -> None:
    auto_dev = resolve_device("auto")
    assert auto_dev.gpu_available is True
    assert ("cuda" in auto_dev.active_backend) or ("directml" in auto_dev.active_backend)

    cpu_dev = resolve_device("cpu")
    assert cpu_dev.active_backend == "cpu"
    assert cpu_dev.ort_providers == ["CPUExecutionProvider"]
    assert cpu_dev.torch_device == "cpu"

    r_api = client.get("/api/system/devices")
    assert r_api.status_code == 200
    assert r_api.json()["auto_detected"]["gpu_available"] is True


def test_acoustic_vs_high_gain_classification_and_overtone_suppression() -> None:
    sr = 22050
    t = np.linspace(0, 1.5, int(sr * 1.5), endpoint=False, dtype=np.float32)

    # Acoustic-like sharp pluck decay with strong fundamental + body resonance
    env = np.exp(-t * 4.5)
    sig_ac = (env * (np.sin(2 * np.pi * 110 * t) + 0.3 * np.sin(2 * np.pi * 220 * t))).astype(np.float32)
    # Add short transient click
    sig_ac[:60] += np.linspace(0.8, 0.0, 60, dtype=np.float32)

    # High-gain electric: heavily compressed & saturated upper harmonics
    raw_el = np.sin(2 * np.pi * 220 * t) + 0.6 * np.sin(2 * np.pi * 440 * t) + 0.4 * np.sin(2 * np.pi * 880 * t)
    sig_hg = np.tanh(10.0 * raw_el).astype(np.float32)

    assert classify_guitar_timbre(sig_ac, sr) == "acoustic"
    assert classify_guitar_timbre(sig_hg, sr) == "electric_high_gain"

    filtered = suppress_high_gain_overtones([
        {"start_sec": 0.10, "end_sec": 0.6, "duration_sec": 0.5, "midi_pitch": 45, "amplitude": 0.90},
        {"start_sec": 0.11, "end_sec": 0.5, "duration_sec": 0.4, "midi_pitch": 57, "amplitude": 0.35},  # +12 ghost
        {"start_sec": 0.11, "end_sec": 0.4, "duration_sec": 0.3, "midi_pitch": 64, "amplitude": 0.25},  # +19 ghost
        {"start_sec": 0.80, "end_sec": 1.2, "duration_sec": 0.4, "midi_pitch": 52, "amplitude": 0.75},
    ])
    pitches = [n["midi_pitch"] for n in filtered]
    assert pitches == [45, 52]


def test_partial_missing_rh_warnings_and_inference_e2e() -> None:
    r_ing = client.post("/api/ingest/demo", json={"variant": "partial_missing_rh"})
    assert r_ing.status_code == 200, r_ing.text
    sid = r_ing.json()["session_id"]

    r_pf = client.post(f"/api/preflight/{sid}", json={"left_handed": False})
    assert r_pf.status_code == 200, r_pf.text
    pf = r_pf.json()
    assert pf["has_warnings"] is True
    assert len(pf["warnings"]) >= 2
    codes = {w["code"] for w in pf["warnings"]}
    assert "LOW_RIGHT_HAND" in codes

    r_tr = client.post(
        f"/api/transcribe/{sid}",
        json={"guitar_type": "auto", "tuning": "standard", "capo": 0, "device_mode": "auto"},
    )
    assert r_tr.status_code == 202 or r_tr.status_code == 200
    job = _wait_for_job(sid)
    res = job["result"]
    assert res["total_note_count"] >= 4
    assert res["inferred_note_count"] >= 1
    assert any(n["is_inferred"] for n in res["notes"])
    for n in res["notes"]:
        assert 1 <= n["string"] <= 6
        assert 0 <= n["fret"] <= 24


def test_full_pipeline_gpu_cpu_edit_and_all_exports(tmp_path: Path) -> None:
    r_ing = client.post("/api/ingest/demo", json={"variant": "full"})
    assert r_ing.status_code == 200
    sid = r_ing.json()["session_id"]

    r_pf = client.post(f"/api/preflight/{sid}", json={"left_handed": False})
    assert r_pf.status_code == 200
    pf = r_pf.json()
    assert pf["fretboard_visibility"] == "full"

    # Run on GPU mode
    client.post(
        f"/api/transcribe/{sid}",
        json={"guitar_type": "acoustic", "tuning": "standard", "capo": 0, "device_mode": "gpu"},
    )
    job_gpu = _wait_for_job(sid)
    res_gpu = job_gpu["result"]
    assert res_gpu["device_used"]["gpu_available"] is True
    assert len(res_gpu["notes"]) >= 4
    assert len(res_gpu["chords_timeline"]) >= 1
    assert len(res_gpu["vision_overlays"]) >= 10
    assert "\\tempo" in res_gpu["alphatex"]

    # Run on CPU mode
    client.post(
        f"/api/transcribe/{sid}",
        json={"guitar_type": "acoustic", "tuning": "standard", "capo": 0, "device_mode": "cpu"},
    )
    job_cpu = _wait_for_job(sid)
    assert job_cpu["result"]["device_used"]["active_backend"] == "cpu"
    assert len(job_cpu["result"]["notes"]) >= 4

    # One-click alternative edit via PATCH
    notes = job_cpu["result"]["notes"]
    editable = next((n for n in notes if len(n["alternatives"]) >= 1), None)
    assert editable is not None
    alt = editable["alternatives"][0]
    r_patch = client.patch(
        f"/api/result/{sid}/notes/{editable['id']}",
        json={"string": alt["string"], "fret": alt["fret"]},
    )
    assert r_patch.status_code == 200
    updated_note = next(n for n in r_patch.json()["notes"] if n["id"] == editable["id"])
    assert updated_note["string"] == alt["string"]
    assert updated_note["fret"] == alt["fret"]
    assert updated_note["inference_source"] == "user_edited"

    # Export 1: Guitar Pro .gp5
    r_gp5 = client.get(f"/api/export/{sid}/gp5")
    assert r_gp5.status_code == 200
    gp5_file = tmp_path / "out.gp5"
    gp5_file.write_bytes(r_gp5.content)
    parsed_gp = guitarpro.parse(str(gp5_file))
    assert len(parsed_gp.tracks[0].strings) == 6
    assert len(parsed_gp.tracks[0].measures) >= 1

    # Export 2: MusicXML
    r_xml = client.get(f"/api/export/{sid}/musicxml")
    assert r_xml.status_code == 200
    root_xml = ET.fromstring(r_xml.content)
    assert root_xml.find(".//fret") is not None
    assert root_xml.find(".//string") is not None

    # Export 3: PDF
    r_pdf = client.get(f"/api/export/{sid}/pdf")
    assert r_pdf.status_code == 200
    assert r_pdf.content.startswith(b"%PDF-1.")
    assert len(r_pdf.content) > 1500

    # Export 4: MIDI
    r_mid = client.get(f"/api/export/{sid}/mid")
    assert r_mid.status_code == 200
    mid_file = tmp_path / "out.mid"
    mid_file.write_bytes(r_mid.content)
    pm = pretty_midi.PrettyMIDI(str(mid_file))
    assert len(pm.instruments) >= 1
    assert len(pm.instruments[0].notes) >= 4


def test_youtube_time_range_parsing_validation_and_trimming() -> None:
    assert parse_time_spec(None) is None
    assert parse_time_spec("") is None
    assert parse_time_spec("45.5") == 45.5
    assert parse_time_spec("01:15") == 75.0
    assert parse_time_spec("1:02:03") == 3723.0
    assert parse_time_spec("1m30s") == 90.0

    with pytest.raises(ValueError):
        parse_time_spec("bad-time")
    with pytest.raises(ValueError):
        parse_time_spec("01:75")

    assert validate_time_range(None, None) == (None, None)
    assert validate_time_range(10.0, 25.0, total_duration=100.0) == (10.0, 25.0)
    assert validate_time_range(10.0, 120.0, total_duration=60.0) == (10.0, 60.0)

    with pytest.raises(ValueError):
        validate_time_range(30.0, 20.0, total_duration=100.0)
    with pytest.raises(ValueError):
        validate_time_range(10.0, 10.5, total_duration=100.0)
    with pytest.raises(ValueError):
        validate_time_range(70.0, 80.0, total_duration=60.0)

    # API validation error check for inverted range
    r_bad = client.post(
        "/api/ingest/youtube",
        json={"url": "https://youtu.be/dQw4w9WgXcQ", "start_time": "02:00", "end_time": "01:00"},
    )
    assert r_bad.status_code == 400

    # Real FFmpeg trimming check on generated 8.0s demo video
    demo_meta = generate_demo_session("full")
    demo_vid = WORKSPACE_SESSIONS / demo_meta.session_id / "video.mp4"
    trim_sid, trim_dir = create_session_dir()
    trimmed_meta = _normalize_media(
        demo_vid,
        trim_dir,
        "Trimmed Test [00:01 ~ 00:05]",
        "youtube",
        trim_sid,
        trim_start_sec=1.5,
        trim_end_sec=5.0,
        clip_start_meta=1.5,
        clip_end_meta=5.0,
    )
    assert 3.2 <= trimmed_meta.duration_sec <= 3.8
    assert trimmed_meta.clip_start_sec == 1.5
    assert trimmed_meta.clip_end_sec == 5.0
    audio_y, audio_sr = sf.read(str(trim_dir / "audio.wav"), dtype="float32")
    audio_dur = len(audio_y) / audio_sr
    assert 3.2 <= audio_dur <= 3.8

    # Mocked yt-dlp test verifying download_ranges + fallback trim when full video returned
    captured_opts: list[dict] = []

    class FakeYDL:
        def __init__(self, opts: dict) -> None:
            self.opts = opts
            captured_opts.append(opts)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def extract_info(self, url: str, download: bool = True):
            if download:
                out_file = Path(self.opts["outtmpl"].replace("%(ext)s", "mp4"))
                shutil.copy2(demo_vid, out_file)
            return {"title": "Mock Guitar Solo", "duration": 8.0, "ext": "mp4"}

        def prepare_filename(self, info: dict) -> str:
            return self.opts["outtmpl"].replace("%(ext)s", "mp4")

    with patch("yt_dlp.YoutubeDL", FakeYDL):
        yt_meta = ingest_youtube_video(
            "https://www.youtube.com/watch?v=test12345",
            start_time="0:02",
            end_time="0:05",
        )

    assert len(captured_opts) == 2
    assert "download_ranges" in captured_opts[1]
    assert captured_opts[1].get("force_keyframes_at_cuts") is True
    assert "[00:02 ~ 00:05]" in yt_meta.title
    assert yt_meta.clip_start_sec == 2.0
    assert yt_meta.clip_end_sec == 5.0
    assert 2.7 <= yt_meta.duration_sec <= 3.3


def test_front_facing_right_nut_clutter_and_mid_neck_fretting() -> None:
    """Verify front-facing right-nut orientation, background clutter rejection, single-hand retention, and 5th-8th fret placement."""
    sid, session_dir = create_session_dir()
    sr = 44100
    dur = 3.0
    fps = 30.0
    w, h = 1280, 720

    # Audio: F major (5s:8f F3=53, 4s:7f A3=57, 3s:5f C4=60, 2s:6f F4=65) + melody A4=69 (1s:5f), F4=65 (2s:6f)
    audio = np.zeros(int(dur * sr), dtype=np.float64)
    chord_notes = [(5, 8, 53, 4), (4, 7, 57, 3), (3, 5, 60, 1), (2, 6, 65, 2)]
    for idx, (_s, _f, midi, _fg) in enumerate(chord_notes):
        t0 = 0.25 + idx * 0.012
        sig = _karplus_strong(_midi_to_hz(midi), 1.15, sr=sr)
        i0 = int(t0 * sr)
        audio[i0 : min(len(audio), i0 + len(sig))] += sig[: max(0, len(audio) - i0)] * 0.30
    for t0, midi in [(1.55, 69), (2.15, 65)]:
        sig = _karplus_strong(_midi_to_hz(midi), 0.60, sr=sr)
        i0 = int(t0 * sr)
        audio[i0 : min(len(audio), i0 + len(sig))] += sig[: max(0, len(audio) - i0)] * 0.35
    audio = ((audio / (np.max(np.abs(audio)) or 1.0)) * 0.85).astype(np.float32)
    wav_path = session_dir / "audio.wav"
    sf.write(str(wav_path), audio, sr)

    # Video: Right-side nut (x=960), left-side 12F (x=540) + soundhole (x=420), -3 deg neck slope at y=510..585
    nut_x = 960.0
    fret12_x = 540.0
    slope = float(np.tan(np.radians(-3.0)))  # slight upward right slope -> y(x)

    def neck_ys(x: float) -> tuple[float, float]:
        dy = (x - fret12_x) * slope
        return 510.0 + dy, 585.0 + dy

    raw_vid = session_dir / "ff_raw.avi"
    writer = cv2.VideoWriter(str(raw_vid), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    demo_lm: list[dict] = []

    tip_map = {1: 8, 2: 12, 3: 16, 4: 20}
    for fidx in range(int(dur * fps)):
        t = fidx / fps
        frame = np.full((h, w, 3), (38, 42, 48), dtype=np.uint8)

        # Clutter 1: Bright window frame grid at top (y=120..240)
        cv2.rectangle(frame, (680, 120), (1160, 240), (195, 205, 215), 2)
        for wy in (150, 180, 210):
            cv2.line(frame, (680, wy), (1160, wy), (200, 210, 220), 2)
        for wx in range(740, 1140, 80):
            cv2.line(frame, (wx, 120), (wx, 240), (190, 200, 210), 2)

        # Clutter 2: White vertical radiator bars below neck (y=615..715)
        for rx in range(640, 960, 48):
            cv2.rectangle(frame, (rx, 615), (rx + 18, 715), (210, 210, 215), -1)

        # Guitar body & dark soundhole on LEFT
        cv2.ellipse(frame, (360, 560), (170, 125), 0, 0, 360, (112, 68, 34), -1)
        cv2.circle(frame, (415, 550), 46, (20, 18, 16), -1)

        # Bright slotted headstock openings on RIGHT (beyond nut_x=960)
        cv2.rectangle(frame, (960, 485), (1120, 580), (48, 32, 22), -1)
        cv2.rectangle(frame, (1010, 502), (1095, 555), (195, 200, 205), -1)

        # Neck quad tilted -3 deg
        yt_nut, yb_nut = neck_ys(nut_x)
        yt_12, yb_12 = neck_ys(fret12_x)
        yt_end, yb_end = neck_ys(455.0)
        poly = np.array([
            [int(round(nut_x)), int(round(yt_nut))],
            [455, int(round(yt_end))],
            [455, int(round(yb_end))],
            [int(round(nut_x)), int(round(yb_nut))],
        ], dtype=np.int32)
        cv2.fillConvexPoly(frame, poly, (68, 42, 28))

        # Nut (white) & frets 1..15
        cv2.line(frame, (int(round(nut_x)), int(round(yt_nut))), (int(round(nut_x)), int(round(yb_nut))), (240, 240, 236), 5)
        for n in range(1, 16):
            fx = nut_x - _fret_x_ratio(n, 12) * (nut_x - fret12_x)
            fyt, fyb = neck_ys(fx)
            if fx > 460:
                cv2.line(frame, (int(round(fx)), int(round(fyt)) + 2), (int(round(fx)), int(round(fyb)) - 2), (208, 212, 220), 2)

        # 6 Strings
        for s in range(6, 0, -1):
            v = (6 - s) / 5.0
            sy_nut = yt_nut + v * (yb_nut - yt_nut)
            sy_end = yt_end + v * (yb_end - yt_end)
            cv2.line(frame, (int(round(nut_x)), int(round(sy_nut))), (370, int(round(sy_end))), (215, 215, 225), 2 if s >= 4 else 1)

        # Single visible fretting hand (right_hand occluded -> None), pressing 5th-8th fret
        active_notes = [(1, 5, 69, 1)] if 1.4 <= t <= 2.0 else ([(2, 6, 65, 2)] if t > 2.0 else chord_notes)
        mean_fx = float(np.mean([nut_x - _fret_x_ratio(max(0.5, f - 0.5), 12) * (nut_x - fret12_x) for _s, f, _m, _fg in active_notes]))
        palm_x, palm_y = mean_fx, 645.0
        lh_pts = [[palm_x / w, palm_y / h] for _ in range(21)]
        for s, f, _m, fg in active_notes:
            fx = nut_x - _fret_x_ratio(max(0.4, f - 0.45), 12) * (nut_x - fret12_x)
            fyt, fyb = neck_ys(fx)
            sy = fyt + ((6 - s) / 5.0) * (fyb - fyt)
            cv2.circle(frame, (int(round(fx)), int(round(sy))), 8, (218, 175, 145), -1)
            idx = tip_map[fg]
            lh_pts[idx] = [fx / w, sy / h]
            lh_pts[idx - 1] = [fx / w, (sy + 18) / h]
            lh_pts[idx - 2] = [palm_x / w, (palm_y - 12) / h]

        demo_lm.append({
            "time_sec": round(t, 4),
            "left_hand": lh_pts,
            "right_hand": None,
        })
        writer.write(frame)

    writer.release()
    (session_dir / "demo_landmarks.json").write_text(json.dumps(demo_lm), encoding="utf-8")

    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(raw_vid), "-i", str(wav_path),
            "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-shortest", str(session_dir / "video.mp4"),
        ],
        check=True,
        capture_output=True,
    )

    pf = run_preflight_scan(sid, session_dir, left_handed=False)
    assert pf.fretboard_visibility == "full"
    assert pf.sample_quad is not None
    # Nut must be detected on the RIGHT side (nut_x > ref12_x) and away from top window clutter
    assert pf.sample_quad[0][0] > pf.sample_quad[1][0]
    assert 475.0 <= pf.sample_quad[0][1] <= 610.0
    assert pf.left_hand_detection_rate >= 0.75

    dev = resolve_device("cpu")
    audio_data = analyze_audio(session_dir, guitar_type_override="acoustic", device_status=dev)
    observations, overlays = extract_video_observations(session_dir, left_handed=False)
    fused = fuse_audio_and_vision(sid, audio_data, observations, overlays, pf, tuning="standard", capo=0)

    notes = fused["notes"]
    assert len(notes) >= 4
    opening_frets = [n.fret for n in notes if n.time_sec <= 1.2]
    assert opening_frets
    assert 5.0 <= float(np.median(opening_frets)) <= 8.0
    a3_notes = [n for n in notes if n.time_sec <= 1.2 and n.midi_pitch == 57]
    if a3_notes:
        assert a3_notes[0].fret == 7 and a3_notes[0].string == 4


def test_alternate_custom_and_auto_tuning_e2e(tmp_path: Path) -> None:
    """Verify DADGAD bass+vision auto-detection, custom 6-string tuning API/exports, and PATCH consistency."""
    sid, session_dir = create_session_dir()
    sr = 44100
    dur = 4.2
    fps = 30.0
    w, h = 960, 540

    # Audio in DADGAD [D2=38, A2=45, D3=50, G3=55, A3=57, D4=62]:
    #  - t=0.20s: open 6th string D2 (38)
    #  - t=1.10s: 1st string 5F G4 (67)
    #  - t=2.00s: 2nd string 5F D4 (62)
    #  - t=2.90s: 3rd string 4F B3 (59) -> uniquely separates DADGAD from Full-Step Down / Open D / Open G
    audio = np.zeros(int(dur * sr), dtype=np.float64)
    events = [
        (0.20, 0.75, 38, None),
        (1.10, 0.75, 67, (1, 5, 1)),
        (2.00, 0.75, 62, (2, 5, 1)),
        (2.90, 0.90, 59, (3, 4, 1)),
    ]
    for t0, ndur, midi, _tip in events:
        sig = _karplus_strong(_midi_to_hz(midi), ndur, sr=sr)
        i0 = int(t0 * sr)
        audio[i0 : min(len(audio), i0 + len(sig))] += sig[: max(0, len(audio) - i0)] * 0.45
    audio = ((audio / (np.max(np.abs(audio)) or 1.0)) * 0.88).astype(np.float32)
    wav_path = session_dir / "audio.wav"
    sf.write(str(wav_path), audio, sr)

    nut_x, fret12_x, top_y, bot_y = 120, 580, 200, 330
    raw_vid = session_dir / "alt_raw.avi"
    writer = cv2.VideoWriter(str(raw_vid), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    demo_lm: list[dict] = []

    for fidx in range(int(dur * fps)):
        t = fidx / fps
        frame = np.full((h, w, 3), (22, 26, 36), dtype=np.uint8)
        cv2.ellipse(frame, (730, 265), (165, 130), 0, 0, 360, (120, 74, 38), -1)
        cv2.circle(frame, (675, 265), 48, (25, 20, 18), -1)
        cv2.rectangle(frame, (nut_x, top_y), (675, bot_y), (74, 46, 30), -1)
        cv2.line(frame, (nut_x, top_y), (nut_x, bot_y), (238, 238, 232), 5)
        for n in range(1, 16):
            fx = int(round(nut_x + _fret_x_ratio(n, 12) * (fret12_x - nut_x)))
            if fx < 670:
                cv2.line(frame, (fx, top_y + 2), (fx, bot_y - 2), (205, 210, 218), 2)
        for s in range(6, 0, -1):
            sy = int(round(top_y + ((6 - s) / 5.0) * (bot_y - top_y)))
            cv2.line(frame, (nut_x, sy), (788, sy), (215, 215, 225), 2 if s >= 4 else 1)

        lh_pts = None
        if 1.00 <= t < 1.90:
            active_tip = (1, 5, 1)
        elif 1.90 <= t < 2.80:
            active_tip = (2, 5, 1)
        elif t >= 2.80:
            active_tip = (3, 4, 1)
        else:
            active_tip = None
        if active_tip is not None:
            s, f, _fg = active_tip
            fx = nut_x + _fret_x_ratio(max(0.4, f - 0.45), 12) * (fret12_x - nut_x)
            sy = top_y + ((6 - s) / 5.0) * (bot_y - top_y)
            palm_x, palm_y = fx, bot_y + 70
            lh_pts = [[palm_x / w, (palm_y + 20) / h] for _ in range(21)]
            lh_pts[8] = [fx / w, sy / h]
            lh_pts[7] = [fx / w, (sy + 18) / h]
            lh_pts[6] = [palm_x / w, (palm_y - 10) / h]

        demo_lm.append({"time_sec": round(t, 4), "left_hand": lh_pts, "right_hand": None})
        writer.write(frame)

    writer.release()
    (session_dir / "demo_landmarks.json").write_text(json.dumps(demo_lm), encoding="utf-8")
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(raw_vid), "-i", str(wav_path),
            "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-shortest", str(session_dir / "video.mp4"),
        ],
        check=True,
        capture_output=True,
    )

    from backend.core.models import MediaMeta
    meta = MediaMeta(
        session_id=sid, source_type="demo", title="DADGAD Auto Test",
        duration_sec=dur, fps=fps, width=w, height=h, has_video=True, has_audio=True,
    )
    (session_dir / "meta.json").write_text(meta.model_dump_json(indent=2), encoding="utf-8")

    # 1. Preflight bass tuning check
    pf = run_preflight_scan(sid, session_dir, left_handed=False)
    assert pf.detected_tuning != "standard"
    assert "ALTERNATE_TUNING" in {w_item.code for w_item in pf.warnings}

    # 2. Multimodal auto-tuning transcription
    dev = resolve_device("cpu")
    audio_data = analyze_audio(session_dir, guitar_type_override="acoustic", device_status=dev)
    observations, overlays = extract_video_observations(session_dir, left_handed=False)
    fused = fuse_audio_and_vision(sid, audio_data, observations, overlays, pf, tuning="auto", capo=0)
    assert fused["resolved_tuning"] == "dadgad"
    g4_notes = [n for n in fused["notes"] if n.midi_pitch == 67]
    assert g4_notes and g4_notes[0].string == 1 and g4_notes[0].fret == 5

    # 3. Custom 6-string tuning API + GP5 / MusicXML exports + PATCH consistency
    custom_midi = [38, 45, 50, 55, 59, 62]  # Double Drop D
    r_tr = client.post(
        f"/api/transcribe/{sid}",
        json={
            "guitar_type": "acoustic",
            "tuning": "custom",
            "custom_tuning_midi": custom_midi,
            "capo": 0,
            "device_mode": "cpu",
        },
    )
    assert r_tr.status_code in (200, 202)
    job = _wait_for_job(sid)
    res = job["result"]
    assert res["tuning"] == "custom"
    assert res["tuning_midi"] == custom_midi

    r_gp5 = client.get(f"/api/export/{sid}/gp5")
    assert r_gp5.status_code == 200
    gp5_file = tmp_path / "custom.gp5"
    gp5_file.write_bytes(r_gp5.content)
    parsed_gp = guitarpro.parse(str(gp5_file))
    assert parsed_gp.tracks[0].strings[0].value == 62
    assert parsed_gp.tracks[0].strings[5].value == 38

    r_xml = client.get(f"/api/export/{sid}/musicxml")
    assert r_xml.status_code == 200
    root_xml = ET.fromstring(r_xml.content)
    line1_tuning = root_xml.find(".//staff-tuning[@line='1']")
    assert line1_tuning is not None and line1_tuning.findtext("tuning-step") == "D"

    editable = next((n for n in res["notes"] if len(n["alternatives"]) >= 1), None)
    assert editable is not None
    alt = editable["alternatives"][0]
    r_patch = client.patch(
        f"/api/result/{sid}/notes/{editable['id']}",
        json={"string": alt["string"], "fret": alt["fret"]},
    )
    assert r_patch.status_code == 200
    patched_note = next(n for n in r_patch.json()["notes"] if n["id"] == editable["id"])
    assert patched_note["midi_pitch"] == editable["midi_pitch"]


def test_headless_nut_cutoff_and_multicut_shot_tracking() -> None:
    """Verify per-shot cut segmentation, headless (nut cutoff) 12-TET anchoring, and true fret recovery."""
    sid, session_dir = create_session_dir()
    sr = 44100
    dur = 4.0
    fps = 30.0
    w, h = 1280, 720

    # Audio:
    #  Shot 0 (0.0..2.0s): C4=60 (3s:5f) + F4=65 (2s:6f)
    #  Shot 1 (2.0..4.0s): D4=62 (3s:7f) + G4=67 (2s:8f)
    audio = np.zeros(int(dur * sr), dtype=np.float64)
    for t0, midis in [(0.35, [60, 65]), (2.35, [62, 67])]:
        for idx, midi in enumerate(midis):
            sig = _karplus_strong(_midi_to_hz(midi), 1.20, sr=sr)
            i0 = int((t0 + idx * 0.012) * sr)
            audio[i0 : min(len(audio), i0 + len(sig))] += sig[: max(0, len(audio) - i0)] * 0.35
    audio = ((audio / (np.max(np.abs(audio)) or 1.0)) * 0.85).astype(np.float32)
    wav_path = session_dir / "audio.wav"
    sf.write(str(wav_path), audio, sr)

    # Shot 0 geometry: full front-facing right-nut neck at y=510..585, -2 deg
    s0_nut_x, s0_12_x = 960.0, 540.0
    s0_slope = float(np.tan(np.radians(-2.0)))

    def s0_ys(x: float) -> tuple[float, float]:
        dy = (x - s0_12_x) * s0_slope
        return 510.0 + dy, 585.0 + dy

    # Shot 1 geometry: zoomed headless close-up (Fret 4 at x=24 .. Fret 13 at x=1140), +10 deg, true perpendicular fretwires
    s1_scale_len = (1140.0 - 24.0) / ((2.0 ** (-4.0 / 12.0)) - (2.0 ** (-13.0 / 12.0)))
    s1_virt_nut_x = 24.0 - s1_scale_len * (1.0 - (2.0 ** (-4.0 / 12.0)))
    s1_theta = np.radians(10.0)
    s1_cos, s1_sin = float(np.cos(s1_theta)), float(np.sin(s1_theta))
    s1_half_h = 62.5
    s1_slope = float(np.tan(s1_theta))

    def s1_fret_x(f: float) -> float:
        return s1_virt_nut_x + s1_scale_len * (1.0 - (2.0 ** (-f / 12.0)))

    def s1_pt(fx: float, v: float) -> tuple[float, float]:
        # Real guitar fretwires lie perpendicular to the string axis
        cy = 252.5 + (fx - 640.0) * s1_slope
        off = (2.0 * v - 1.0) * s1_half_h
        return fx - off * s1_sin, cy + off * s1_cos

    raw_vid = session_dir / "mc_raw.avi"
    writer = cv2.VideoWriter(str(raw_vid), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    demo_lm: list[dict] = []

    for fidx in range(int(dur * fps)):
        t = fidx / fps
        if t < 2.0:
            frame = np.full((h, w, 3), (32, 38, 48), dtype=np.uint8)
            cv2.ellipse(frame, (360, 560), (170, 125), 0, 0, 360, (112, 68, 34), -1)
            cv2.circle(frame, (415, 550), 46, (20, 18, 16), -1)
            yt_nut, yb_nut = s0_ys(s0_nut_x)
            yt_end, yb_end = s0_ys(455.0)
            poly = np.array([
                [int(round(s0_nut_x)), int(round(yt_nut))],
                [455, int(round(yt_end))],
                [455, int(round(yb_end))],
                [int(round(s0_nut_x)), int(round(yb_nut))],
            ], dtype=np.int32)
            cv2.fillConvexPoly(frame, poly, (68, 42, 28))
            cv2.line(frame, (int(round(s0_nut_x)), int(round(yt_nut))), (int(round(s0_nut_x)), int(round(yb_nut))), (240, 240, 236), 5)
            for n in range(1, 16):
                fx = s0_nut_x - _fret_x_ratio(n, 12) * (s0_nut_x - s0_12_x)
                fyt, fyb = s0_ys(fx)
                if fx > 460:
                    cv2.line(frame, (int(round(fx)), int(round(fyt)) + 2), (int(round(fx)), int(round(fyb)) - 2), (208, 212, 220), 2)
            for s in range(6, 0, -1):
                v = (6 - s) / 5.0
                cv2.line(frame, (int(round(s0_nut_x)), int(round(yt_nut + v * (yb_nut - yt_nut)))), (370, int(round(yt_end + v * (yb_end - yt_end)))), (215, 215, 225), 2 if s >= 4 else 1)

            notes_vis = [(3, 5, 8), (2, 6, 12)]
            lh_pts = [[700.0 / w, 640.0 / h] for _ in range(21)]
            for s, f, lm_idx in notes_vis:
                fx = s0_nut_x - _fret_x_ratio(f - 0.45, 12) * (s0_nut_x - s0_12_x)
                fyt, fyb = s0_ys(fx)
                sy = fyt + ((6 - s) / 5.0) * (fyb - fyt)
                lh_pts[lm_idx] = [fx / w, sy / h]
                lh_pts[lm_idx - 1] = [fx / w, (sy + 18) / h]
                lh_pts[lm_idx - 2] = [700.0 / w, 625.0 / h]
            demo_lm.append({"time_sec": round(t, 4), "left_hand": lh_pts, "right_hand": None})
        else:
            # Shot 1: Warm distinct background + zoomed headless neck tilted +10 deg with perpendicular fretwires
            frame = np.full((h, w, 3), (68, 56, 44), dtype=np.uint8)
            p_tl = s1_pt(-40.0, 0.0)
            p_tr = s1_pt(float(w + 40), 0.0)
            p_br = s1_pt(float(w + 40), 1.0)
            p_bl = s1_pt(-40.0, 1.0)
            poly = np.array([
                [int(round(p_tl[0])), int(round(p_tl[1]))],
                [int(round(p_tr[0])), int(round(p_tr[1]))],
                [int(round(p_br[0])), int(round(p_br[1]))],
                [int(round(p_bl[0])), int(round(p_bl[1]))],
            ], dtype=np.int32)
            cv2.fillConvexPoly(frame, poly, (64, 38, 24))
            for n in range(4, 14):
                fx = s1_fret_x(float(n))
                pt_top = s1_pt(fx, 0.02)
                pt_bot = s1_pt(fx, 0.98)
                cv2.line(
                    frame,
                    (int(round(pt_top[0])), int(round(pt_top[1]))),
                    (int(round(pt_bot[0])), int(round(pt_bot[1]))),
                    (220, 224, 232),
                    3,
                )
            for s in range(6, 0, -1):
                v = (6 - s) / 5.0
                ps = s1_pt(-40.0, v)
                pe = s1_pt(float(w + 40), v)
                cv2.line(
                    frame,
                    (int(round(ps[0])), int(round(ps[1]))),
                    (int(round(pe[0])), int(round(pe[1]))),
                    (225, 225, 235),
                    2,
                )

            notes_vis = [(3, 7, 8), (2, 8, 12)]
            lh_pts = [[480.0 / w, 380.0 / h] for _ in range(21)]
            for s, f, lm_idx in notes_vis:
                fx = s1_fret_x(float(f) - 0.45)
                px_tip, py_tip = s1_pt(fx, (6 - s) / 5.0)
                lh_pts[lm_idx] = [px_tip / w, py_tip / h]
                lh_pts[lm_idx - 1] = [px_tip / w, (py_tip + 20) / h]
                lh_pts[lm_idx - 2] = [480.0 / w, 360.0 / h]
            demo_lm.append({"time_sec": round(t, 4), "left_hand": lh_pts, "right_hand": None})

        writer.write(frame)

    writer.release()
    (session_dir / "demo_landmarks.json").write_text(json.dumps(demo_lm), encoding="utf-8")
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(raw_vid), "-i", str(wav_path),
            "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-shortest", str(session_dir / "video.mp4"),
        ],
        check=True,
        capture_output=True,
    )

    dev = resolve_device("cpu")
    audio_data = analyze_audio(session_dir, guitar_type_override="acoustic", device_status=dev)
    observations, overlays = extract_video_observations(session_dir, left_handed=False)

    assert observations[0]["shot_id"] == 0
    assert observations[-1]["shot_id"] >= 1
    shot0_obs = [o for o in observations if o["time_sec"] < 1.8 and o["visibility"] != "none"]
    shot1_obs = [o for o in observations if o["time_sec"] > 2.2 and o["visibility"] != "none"]
    assert shot0_obs and all(o["visibility"] == "full" for o in shot0_obs)
    assert shot1_obs and any(o["visibility"] == "partial" and o.get("partial_12tet") for o in shot1_obs)

    fused = fuse_audio_and_vision(sid, audio_data, observations, overlays, None, tuning="standard", capo=0)
    notes = fused["notes"]
    s0_notes = [n for n in notes if n.time_sec < 1.8]
    s1_notes = [n for n in notes if n.time_sec > 2.1]
    assert s0_notes and s1_notes
    c4 = next((n for n in s0_notes if n.midi_pitch == 60), None)
    f4 = next((n for n in s0_notes if n.midi_pitch == 65), None)
    d4 = next((n for n in s1_notes if n.midi_pitch == 62), None)
    g4 = next((n for n in s1_notes if n.midi_pitch == 67), None)
    assert c4 is not None and c4.string == 3 and c4.fret == 5
    assert f4 is not None and f4.string == 2 and f4.fret == 6
    assert d4 is not None and d4.string == 3 and d4.fret == 7
    assert g4 is not None and g4.string == 2 and g4.fret == 8
    assert overlays and all(isinstance(ov.fret_offset, int) and ov.fret_offset >= 0 for ov in overlays)
