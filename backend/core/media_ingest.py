"""Media ingestion (local upload, yt-dlp YouTube download, FFmpeg extraction, and synthetic demos)."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import soundfile as sf

from .models import MediaMeta

WORKSPACE_SESSIONS = Path(__file__).resolve().parent.parent / "workspace" / "sessions"


def create_session_dir(session_id: Optional[str] = None) -> Tuple[str, Path]:
    sid = session_id or uuid.uuid4().hex[:12]
    sdir = WORKSPACE_SESSIONS / sid
    sdir.mkdir(parents=True, exist_ok=True)
    return sid, sdir


def probe_media(video_path: Path) -> Dict[str, Any]:
    cmd = [
        "ffprobe",
        "-v", "quiet",
        "-print_format", "json",
        "-show_format",
        "-show_streams",
        str(video_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(res.stdout)
    v_stream = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in data.get("streams", []) if s.get("codec_type") == "audio"), None)

    duration = float(data.get("format", {}).get("duration") or 0.0)
    fps = 30.0
    width = 960
    height = 540
    if v_stream:
        width = int(v_stream.get("width") or 960)
        height = int(v_stream.get("height") or 540)
        rate_str = v_stream.get("r_frame_rate") or "30/1"
        if "/" in rate_str:
            num, den = rate_str.split("/", 1)
            if float(den) > 0:
                fps = float(num) / float(den)
        if duration <= 0 and v_stream.get("duration"):
            duration = float(v_stream["duration"])

    return {
        "duration_sec": round(duration, 3),
        "fps": round(fps, 3),
        "width": width,
        "height": height,
        "has_video": v_stream is not None,
        "has_audio": a_stream is not None,
        "vcodec": v_stream.get("codec_name") if v_stream else None,
    }


def parse_time_spec(val: Optional[Union[str, float, int]]) -> Optional[float]:
    """Parse seconds ('75', '1:15', '0:01:15', '1m15s') into float seconds."""
    if val is None:
        return None
    if isinstance(val, (int, float)):
        sec = float(val)
        if sec < 0 or not math.isfinite(sec):
            raise ValueError("시간은 0 이상이어야 합니다.")
        return sec

    s = str(val).strip().lower()
    if not s:
        return None

    # Pure numeric seconds
    if re.fullmatch(r"\d+(?:\.\d+)?", s):
        return float(s)

    # YouTube style: e.g. 1h2m3s, 1m15s, 45s
    m_yt = re.fullmatch(r"(?:(\d+)h)?(?:(\d+)m)?(?:(\d+(?:\.\d+)?)s)?", s)
    if m_yt and any(m_yt.groups()):
        h = float(m_yt.group(1) or 0)
        m = float(m_yt.group(2) or 0)
        sec = float(m_yt.group(3) or 0)
        return h * 3600.0 + m * 60.0 + sec

    # Colon format: MM:SS or HH:MM:SS
    parts = s.split(":")
    if len(parts) in (2, 3) and all(re.fullmatch(r"\d+(?:\.\d+)?", p) for p in parts):
        nums = [float(p) for p in parts]
        if len(nums) == 2:
            if nums[1] >= 60.0:
                raise ValueError("초(SS) 값은 60 미만이어야 합니다.")
            return nums[0] * 60.0 + nums[1]
        if nums[1] >= 60.0 or nums[2] >= 60.0:
            raise ValueError("분/초 값은 60 미만이어야 합니다.")
        return nums[0] * 3600.0 + nums[1] * 60.0 + nums[2]

    raise ValueError("시간 형식은 '분:초'(예: 1:15), '시:분:초'(예: 0:01:15) 또는 초 단위 숫자여야 합니다.")


def format_time_mmss(sec: float) -> str:
    total = max(0, int(round(sec)))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def validate_time_range(
    start_sec: Optional[float],
    end_sec: Optional[float],
    total_duration: Optional[float] = None,
) -> Tuple[Optional[float], Optional[float]]:
    if start_sec is None and end_sec is None:
        return None, None

    eff_start = float(start_sec or 0.0)
    eff_end = float(end_sec) if end_sec is not None else None

    if total_duration is not None and total_duration > 0:
        if eff_start >= total_duration:
            raise ValueError(
                f"시작 시간({format_time_mmss(eff_start)})이 영상 전체 길이({format_time_mmss(total_duration)}) 이상입니다."
            )
        if eff_end is not None and eff_end > total_duration:
            eff_end = float(total_duration)

    if eff_end is not None:
        if eff_end <= eff_start:
            raise ValueError("종료 시간은 시작 시간보다 커야 합니다.")
        if (eff_end - eff_start) < 1.0:
            raise ValueError("최소 1초 이상의 구간을 설정해 주세요.")

    return eff_start, eff_end


def _normalize_media(
    raw_path: Path,
    session_dir: Path,
    title: str,
    source_type: str,
    sid: str,
    trim_start_sec: Optional[float] = None,
    trim_end_sec: Optional[float] = None,
    clip_start_meta: Optional[float] = None,
    clip_end_meta: Optional[float] = None,
) -> MediaMeta:
    info = probe_media(raw_path)
    video_out = session_dir / "video.mp4"
    audio_out = session_dir / "audio.wav"

    has_trim = (trim_start_sec is not None) or (trim_end_sec is not None)
    vcodec = (info.get("vcodec") or "").lower()
    needs_transcode = has_trim or (raw_path.suffix.lower() != ".mp4") or (vcodec not in ("h264", "avc1")) or (info["height"] > 1080)

    if needs_transcode:
        vf = "scale=-2:min(1080\\,ih)"
        cmd: List[str] = ["ffmpeg", "-y"]
        ss = max(0.0, float(trim_start_sec or 0.0))
        if has_trim:
            cmd.extend(["-ss", f"{ss:.3f}"])
        cmd.extend(["-i", str(raw_path)])
        if has_trim and trim_end_sec is not None:
            dur = max(0.5, float(trim_end_sec) - ss)
            cmd.extend(["-t", f"{dur:.3f}"])
        cmd.extend([
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
            "-vf", vf,
            "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart",
            str(video_out),
        ])
        subprocess.run(cmd, check=True, capture_output=True)
    else:
        if raw_path.resolve() != video_out.resolve():
            shutil.copy2(raw_path, video_out)

    if info["has_audio"]:
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(video_out),
                "-vn", "-ac", "1", "-ar", "44100", "-acodec", "pcm_s16le",
                str(audio_out),
            ],
            check=True,
            capture_output=True,
        )
    else:
        # Generate silent audio so downstream pipeline still works gracefully
        silent = np.zeros(int(max(1.0, info["duration_sec"]) * 44100), dtype=np.float32)
        sf.write(str(audio_out), silent, 44100)

    final_info = probe_media(video_out)
    meta = MediaMeta(
        session_id=sid,
        source_type=source_type,  # type: ignore[arg-type]
        title=title,
        duration_sec=final_info["duration_sec"],
        fps=final_info["fps"],
        width=final_info["width"],
        height=final_info["height"],
        has_video=final_info["has_video"],
        has_audio=info["has_audio"],
        clip_start_sec=clip_start_meta,
        clip_end_sec=clip_end_meta,
    )
    (session_dir / "meta.json").write_text(meta.model_dump_json(indent=2), encoding="utf-8")
    return meta


def ingest_local_video(src_path: Path, original_filename: str) -> MediaMeta:
    sid, session_dir = create_session_dir()
    raw_dest = session_dir / f"raw{Path(original_filename).suffix or '.mp4'}"
    shutil.copy2(src_path, raw_dest)
    title = Path(original_filename).stem or "Uploaded Guitar Video"
    return _normalize_media(raw_dest, session_dir, title, "upload", sid)


def _strip_ansi(text: str) -> str:
    return re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", text).strip()


def ingest_youtube_video(
    url: str,
    start_time: Optional[Union[str, float, int]] = None,
    end_time: Optional[Union[str, float, int]] = None,
) -> MediaMeta:
    cleaned = url.strip()
    if not any(h in cleaned.lower() for h in ("youtube.com/", "youtu.be/")):
        raise ValueError("유효한 YouTube URL(youtube.com 또는 youtu.be)을 입력해 주세요.")

    req_start = parse_time_spec(start_time)
    req_end = parse_time_spec(end_time)
    validate_time_range(req_start, req_end)

    # Ensure venv Scripts directory (containing deno.exe) is on PATH
    scripts_dir = str(Path(sys.executable).resolve().parent)
    if scripts_dir not in os.environ.get("PATH", ""):
        os.environ["PATH"] = scripts_dir + os.pathsep + os.environ.get("PATH", "")

    deno_exe = Path(scripts_dir) / ("deno.exe" if os.name == "nt" else "deno")

    import yt_dlp  # type: ignore
    from yt_dlp.utils import download_range_func  # type: ignore

    sid, session_dir = create_session_dir()
    outtmpl = str(session_dir / "raw_yt.%(ext)s")
    base_opts: Dict[str, Any] = {
        "format": "bestvideo[height<=720]+bestaudio/best[height<=720]/best",
        "merge_output_format": "mp4",
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "nocolor": True,
        "retries": 3,
        "fragment_retries": 3,
        "outtmpl": outtmpl,
    }
    if deno_exe.exists():
        base_opts["js_runtimes"] = {"deno": {"path": str(deno_exe)}}

    # Probe duration first so range validation can check against video length
    try:
        with yt_dlp.YoutubeDL(base_opts) as ydl_probe:
            meta_info = ydl_probe.extract_info(cleaned, download=False)
    except Exception as exc:
        raise RuntimeError(_strip_ansi(str(exc))) from exc

    total_dur = float(meta_info.get("duration") or 0.0) or None
    title = str(meta_info.get("title") or "YouTube Guitar Video")

    eff_start, eff_end = validate_time_range(req_start, req_end, total_duration=total_dur)
    has_range = eff_start is not None or eff_end is not None

    trimmed_by_ytdlp = False
    downloaded: Optional[Path] = None

    if has_range:
        end_lbl = (
            format_time_mmss(eff_end)
            if eff_end is not None
            else (format_time_mmss(total_dur) if total_dur else "끝")
        )
        title = f"{title} [{format_time_mmss(eff_start or 0.0)} ~ {end_lbl}]"

        ranged_opts = dict(base_opts)
        ranged_opts["download_ranges"] = download_range_func(
            None,
            [(eff_start or 0.0, eff_end if eff_end is not None else float("inf"))],
        )
        ranged_opts["force_keyframes_at_cuts"] = True
        try:
            with yt_dlp.YoutubeDL(ranged_opts) as ydl:
                info = ydl.extract_info(cleaned, download=True)
                cand = Path(ydl.prepare_filename(info))
                if not cand.exists():
                    cands = list(session_dir.glob("raw_yt.*"))
                    cand = cands[0] if cands else cand
                if cand.exists():
                    downloaded = cand
                    trimmed_by_ytdlp = True
        except Exception:
            for partial in session_dir.glob("raw_yt.*"):
                partial.unlink(missing_ok=True)
            downloaded = None
            trimmed_by_ytdlp = False

    if downloaded is None:
        try:
            with yt_dlp.YoutubeDL(base_opts) as ydl:
                info = ydl.extract_info(cleaned, download=True)
                cand = Path(ydl.prepare_filename(info))
                if not cand.exists():
                    cands = list(session_dir.glob("raw_yt.*"))
                    if not cands:
                        raise RuntimeError("유튜브 영상 다운로드 파일을 찾을 수 없습니다.")
                    cand = cands[0]
                downloaded = cand
        except Exception as exc:
            raise RuntimeError(_strip_ansi(str(exc))) from exc

    trim_start_arg: Optional[float] = None
    trim_end_arg: Optional[float] = None
    if has_range:
        if not trimmed_by_ytdlp:
            trim_start_arg = eff_start
            trim_end_arg = eff_end
        elif eff_end is not None:
            dl_dur = probe_media(downloaded)["duration_sec"]
            expected_dur = eff_end - (eff_start or 0.0)
            if dl_dur > expected_dur + 2.5:
                trim_start_arg = eff_start
                trim_end_arg = eff_end

    return _normalize_media(
        downloaded,
        session_dir,
        title,
        "youtube",
        sid,
        trim_start_sec=trim_start_arg,
        trim_end_sec=trim_end_arg,
        clip_start_meta=eff_start,
        clip_end_meta=eff_end,
    )


# ---------------------------------------------------------------------------
# Synthetic Guitar Video & Karplus-Strong Audio Demo Generator
# ---------------------------------------------------------------------------

def _karplus_strong(freq_hz: float, duration_sec: float, sr: int = 44100, decay: float = 0.9965, brightness: float = 0.5) -> np.ndarray:
    n_samples = int(duration_sec * sr)
    period = max(2, int(round(sr / max(40.0, freq_hz))))
    rng = np.random.default_rng(int(freq_hz * 100))
    buf = rng.uniform(-1.0, 1.0, size=period).astype(np.float64)
    # Soften initial pluck noise
    for _ in range(2):
        buf = 0.5 * buf + 0.5 * np.roll(buf, 1)

    out = np.zeros(n_samples, dtype=np.float64)
    for i in range(n_samples):
        idx = i % period
        nxt = (i + 1) % period
        val = buf[idx]
        out[i] = val
        buf[idx] = decay * ((1.0 - brightness) * val + brightness * buf[nxt])

    # Fade out cleanly
    fade = min(400, n_samples // 6)
    if fade > 0:
        out[-fade:] *= np.linspace(1.0, 0.0, fade)
    return out


def _midi_to_hz(midi: float) -> float:
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


def _synthesize_demo_audio(sr: int = 44100, duration_sec: float = 8.0) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """Generate clean acoustic-like chord progression (C - G - Am - E) + melody notes."""
    y = np.zeros(int(duration_sec * sr), dtype=np.float64)

    # Chord sequence: (start_sec, dur_sec, stroke_dir, chord_name, [(string, fret, midi, finger)])
    events: List[Dict[str, Any]] = [
        {
            "start": 0.25, "dur": 1.35, "stroke": "down", "chord": "C",
            "notes": [(5, 3, 48, 3), (4, 2, 50, 2), (3, 0, 55, 0), (2, 1, 60, 1), (1, 0, 64, 0)],
        },
        {
            "start": 1.75, "dur": 1.35, "stroke": "up", "chord": "G",
            "notes": [(6, 3, 43, 2), (5, 2, 47, 1), (4, 0, 50, 0), (3, 0, 55, 0), (2, 0, 59, 0), (1, 3, 67, 3)],
        },
        {
            "start": 3.25, "dur": 1.35, "stroke": "down", "chord": "Am",
            "notes": [(5, 0, 45, 0), (4, 2, 52, 2), (3, 2, 57, 3), (2, 1, 60, 1), (1, 0, 64, 0)],
        },
        {
            "start": 4.75, "dur": 0.90, "stroke": "down", "chord": "Em",
            "notes": [(6, 0, 40, 0), (5, 2, 47, 2), (4, 2, 52, 3), (3, 0, 55, 0), (2, 0, 59, 0), (1, 0, 64, 0)],
        },
        # Single-note melody lick in 5th-7th position
        {"start": 5.80, "dur": 0.55, "stroke": "down", "chord": None, "notes": [(3, 5, 60, 1)]},
        {"start": 6.40, "dur": 0.55, "stroke": "up", "chord": None, "notes": [(3, 7, 62, 3)]},
        {"start": 7.00, "dur": 0.85, "stroke": "down", "chord": None, "notes": [(2, 5, 64, 1)]},
    ]

    for ev in events:
        notes_ordered = sorted(ev["notes"], key=lambda x: x[0], reverse=(ev["stroke"] == "down"))
        # Realistic strum stagger: 12ms per string so micro-timing strum detector also learns it
        stagger = 0.012 if len(notes_ordered) > 1 else 0.0
        for idx, (_s, _f, midi, _finger) in enumerate(notes_ordered):
            t0 = ev["start"] + idx * stagger
            start_sample = int(t0 * sr)
            sig = _karplus_strong(_midi_to_hz(midi), ev["dur"], sr=sr)
            end_sample = min(len(y), start_sample + len(sig))
            y[start_sample:end_sample] += sig[: end_sample - start_sample] * 0.28

    peak = np.max(np.abs(y)) or 1.0
    y = (y / peak) * 0.88
    return y.astype(np.float32), events


def _fret_x_ratio(fret: float, total_frets: int = 12) -> float:
    max_d = 1.0 - (2.0 ** (-total_frets / 12.0))
    if fret <= 0:
        return 0.0
    d = 1.0 - (2.0 ** (-fret / 12.0))
    return float(d / max_d)


def generate_demo_session(variant: str = "full") -> MediaMeta:
    """Create a realistic synthetic demo session ('full' or 'partial_missing_rh')."""
    if variant not in ("full", "partial_missing_rh"):
        variant = "full"

    sid, session_dir = create_session_dir()
    sr = 44100
    duration_sec = 8.0
    fps = 30.0
    width, height = 960, 540

    y, events = _synthesize_demo_audio(sr=sr, duration_sec=duration_sec)
    raw_wav = session_dir / "demo_audio.wav"
    sf.write(str(raw_wav), y, sr)

    raw_vid = session_dir / "demo_raw.avi"
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(raw_vid), fourcc, fps, (width, height))

    total_frames = int(duration_sec * fps)
    demo_landmarks_frames: List[Dict[str, Any]] = []

    for fidx in range(total_frames):
        t = fidx / fps
        frame = np.full((height, width, 3), (22, 26, 36), dtype=np.uint8)

        # Determine active chord/note event
        active_ev = None
        for ev in events:
            if ev["start"] <= t <= ev["start"] + ev["dur"]:
                active_ev = ev
                break

        is_cutaway = (variant == "partial_missing_rh" and 3.4 <= t <= 5.2)
        if is_cutaway:
            # Simulate a cutaway shot to audience/face (darkened textured frame with no fretboard)
            cv2.rectangle(frame, (0, 0), (width, height), (34, 30, 42), -1)
            cv2.circle(frame, (480, 220), 65, (65, 58, 72), -1)
            cv2.putText(frame, "Cutaway Camera Shot", (330, 340), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (180, 175, 195), 2)
            writer.write(frame)
            continue

        if variant == "full":
            nut_x = 120
            fret12_x = 580
            top_y = 200
            bot_y = 330
            # Guitar body & sound hole on right side
            cv2.ellipse(frame, (730, 265), (165, 130), 0, 0, 360, (120, 74, 38), -1)
            cv2.ellipse(frame, (730, 265), (165, 130), 0, 0, 360, (185, 135, 85), 3)
            cv2.circle(frame, (675, 265), 48, (25, 20, 18), -1)
            cv2.circle(frame, (675, 265), 52, (205, 165, 105), 2)
            # Bridge
            cv2.rectangle(frame, (780, 200), (796, 330), (45, 30, 22), -1)
            # Headstock & Nut on left
            cv2.rectangle(frame, (30, 192), (120, 338), (52, 34, 24), -1)
            # Fretboard wood
            cv2.rectangle(frame, (nut_x, top_y), (675, bot_y), (74, 46, 30), -1)
            cv2.line(frame, (nut_x, top_y), (nut_x, bot_y), (238, 238, 232), 5)  # Nut
            cv2.line(frame, (nut_x, top_y), (675, top_y), (210, 180, 140), 2)
            cv2.line(frame, (nut_x, bot_y), (675, bot_y), (210, 180, 140), 2)
            # 12 frets
            for n in range(1, 16):
                fx = int(round(nut_x + _fret_x_ratio(n, 12) * (fret12_x - nut_x)))
                if fx < 670:
                    cv2.line(frame, (fx, top_y + 2), (fx, bot_y - 2), (205, 210, 218), 2)
            # 6 Strings (string 6 top -> string 1 bottom)
            for s in range(6, 0, -1):
                sy = int(round(top_y + ((6 - s) / 5.0) * (bot_y - top_y)))
                thickness = 2 if s >= 4 else 1
                cv2.line(frame, (nut_x, sy), (788, sy), (215, 215, 225), thickness)

            # Visual fretting fingers & synthetic landmarks for full demo
            lh_pts = None
            rh_pts = None
            if active_ev is not None:
                fretted = [n for n in active_ev["notes"] if n[1] > 0]
                if fretted:
                    mean_fx = np.mean([
                        nut_x + _fret_x_ratio(max(0.5, f - 0.5), 12) * (fret12_x - nut_x)
                        for _s, f, _m, _fg in fretted
                    ])
                    palm_x, palm_y = int(mean_fx), bot_y + 70
                    # Draw palm & fingertips
                    cv2.ellipse(frame, (palm_x, palm_y), (40, 26), 0, 0, 360, (195, 152, 122), -1)
                    lh_pts = [[palm_x / width, (palm_y + 25) / height] for _ in range(21)]
                    tip_map = {1: 8, 2: 12, 3: 16, 4: 20}
                    for s, f, _m, finger in fretted:
                        fx = int(round(nut_x + _fret_x_ratio(max(0.4, f - 0.45), 12) * (fret12_x - nut_x)))
                        sy = int(round(top_y + ((6 - s) / 5.0) * (bot_y - top_y)))
                        cv2.line(frame, (palm_x, palm_y - 10), (fx, sy), (195, 152, 122), 9)
                        cv2.circle(frame, (fx, sy), 9, (220, 175, 145), -1)
                        lm_idx = tip_map.get(finger, 8)
                        lh_pts[lm_idx] = [fx / width, sy / height]
                        lh_pts[lm_idx - 1] = [fx / width, (sy + 18) / height]
                        lh_pts[lm_idx - 2] = [palm_x / width, (palm_y - 10) / height]

                # Right hand strum motion across soundhole
                dt = t - active_ev["start"]
                strum_prog = min(1.0, max(0.0, dt / 0.14))
                if active_ev["stroke"] == "down":
                    rh_y = int(top_y - 18 + strum_prog * (bot_y - top_y + 36))
                else:
                    rh_y = int(bot_y + 18 - strum_prog * (bot_y - top_y + 36))
                rh_x = 695
                cv2.circle(frame, (rh_x, rh_y), 22, (205, 160, 130), -1)
                rh_pts = [[rh_x / width, rh_y / height] for _ in range(21)]
                rh_pts[8] = [(rh_x - 10) / width, rh_y / height]

            demo_landmarks_frames.append({
                "time_sec": round(t, 4),
                "left_hand": lh_pts,
                "right_hand": rh_pts,
                "fretboard_quad": [[nut_x, top_y], [fret12_x, top_y], [fret12_x, bot_y], [nut_x, bot_y]],
            })
        else:
            # partial_missing_rh: tightly cropped middle fretboard (fret 1..10), no nut, no bridge, no right hand
            top_y = 140
            bot_y = 390
            cv2.rectangle(frame, (0, top_y), (width, bot_y), (74, 46, 30), -1)
            cv2.line(frame, (0, top_y), (width, top_y), (210, 180, 140), 3)
            cv2.line(frame, (0, bot_y), (width, bot_y), (210, 180, 140), 3)
            for n in range(1, 9):
                fx = int(round((n / 9.0) * width))
                cv2.line(frame, (fx, top_y + 3), (fx, bot_y - 3), (205, 210, 218), 3)
            for s in range(6, 0, -1):
                sy = int(round(top_y + ((6 - s) / 5.0) * (bot_y - top_y)))
                cv2.line(frame, (0, sy), (width, sy), (215, 215, 225), 2)

        writer.write(frame)

    writer.release()

    if variant == "full":
        (session_dir / "demo_landmarks.json").write_text(
            json.dumps(demo_landmarks_frames), encoding="utf-8"
        )

    video_out = session_dir / "video.mp4"
    audio_out = session_dir / "audio.wav"
    shutil.copy2(raw_wav, audio_out)

    subprocess.run(
        [
            "ffmpeg", "-y",
            "-i", str(raw_vid),
            "-i", str(raw_wav),
            "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k",
            "-shortest", "-movflags", "+faststart",
            str(video_out),
        ],
        check=True,
        capture_output=True,
    )

    info = probe_media(video_out)
    title = (
        "데모: 통기타 양손·지판 선명 연주"
        if variant == "full"
        else "데모: 오른손 미노출 + 부분 지판 + 컷편집"
    )
    meta = MediaMeta(
        session_id=sid,
        source_type="demo",
        title=title,
        duration_sec=info["duration_sec"],
        fps=info["fps"],
        width=info["width"],
        height=info["height"],
        has_video=True,
        has_audio=True,
    )
    (session_dir / "meta.json").write_text(meta.model_dump_json(indent=2), encoding="utf-8")
    return meta
