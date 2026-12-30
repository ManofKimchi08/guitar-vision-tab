"""FastAPI server for GuitarVisionTab audio-visual guitar transcription."""

from __future__ import annotations

import json
import re
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ..core.audio_analyzer import analyze_audio
from ..core.device_manager import resolve_device
from ..core.exporter import export_gp5, export_midi, export_musicxml, export_pdf, to_alphatex
from ..core.fusion_inference import (
    candidates_for_pitch,
    extract_video_observations,
    fuse_audio_and_vision,
    midi_to_name,
)
from ..core.media_ingest import (
    WORKSPACE_SESSIONS,
    generate_demo_session,
    ingest_local_video,
    ingest_youtube_video,
)
from ..core.models import (
    FretAlternative,
    JobStatus,
    MediaMeta,
    NoteUpdateRequest,
    PreflightReport,
    TranscriptionRequest,
    TranscriptionResult,
    resolve_open_tuning_map,
)
from ..core.preflight_scanner import run_preflight_scan

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
FRONTEND_DIR = ROOT_DIR / "frontend"
VENDOR_DIR = FRONTEND_DIR / "vendor"
# 사용자가 웹 UI의 '4점 보정' 기능으로 입력한 실제 프레임과 좌표를 축적하는 능동 학습 폴더
USER_CALIBRATION_DIR = ROOT_DIR / "backend" / "data" / "user_calibration"

app = FastAPI(title="GuitarVisionTab API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_no_cache_headers(request: Request, call_next):
    response = await call_next(request)
    path = request.url.path
    if not path.startswith("/vendor/") and (
        path == "/" or path.startswith(("/js/", "/css/")) or path.endswith((".html", ".js", ".css"))
    ):
        response.headers["Cache-Control"] = "no-cache, must-revalidate"
    return response

EXECUTOR = ThreadPoolExecutor(max_workers=2)
JOBS: Dict[str, JobStatus] = {}


class YoutubeIngestBody(BaseModel):
    url: str
    start_time: Optional[str] = None
    end_time: Optional[str] = None


class DemoIngestBody(BaseModel):
    variant: str = "full"


class PreflightBody(BaseModel):
    left_handed: bool = False


def _session_dir(session_id: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_-]{4,48}", session_id):
        raise HTTPException(status_code=400, detail="Invalid session_id")
    base = WORKSPACE_SESSIONS.resolve()
    sdir = (base / session_id).resolve()
    if not sdir.is_relative_to(base):
        raise HTTPException(status_code=400, detail="Invalid session path")
    if not sdir.exists():
        raise HTTPException(status_code=404, detail=f"Session not found: {session_id}")
    return sdir


def _load_meta(sdir: Path) -> MediaMeta:
    meta_path = sdir / "meta.json"
    if not meta_path.exists():
        raise HTTPException(status_code=404, detail="Session metadata missing")
    return MediaMeta.model_validate_json(meta_path.read_text(encoding="utf-8"))


def _load_result(sdir: Path) -> TranscriptionResult:
    res_path = sdir / "result.json"
    if not res_path.exists():
        raise HTTPException(status_code=404, detail="Transcription result not ready yet")
    return TranscriptionResult.model_validate_json(res_path.read_text(encoding="utf-8"))


def _save_result_and_exports(sdir: Path, result: TranscriptionResult) -> None:
    result.alphatex = to_alphatex(result)
    result.inferred_note_count = sum(1 for n in result.notes if n.is_inferred)
    result.total_note_count = len(result.notes)
    (sdir / "result.json").write_text(result.model_dump_json(indent=2), encoding="utf-8")
    exports_dir = sdir / "exports"
    exports_dir.mkdir(exist_ok=True)
    export_gp5(result, exports_dir / "score.gp5")


@app.get("/api/system/devices")
def get_system_devices(mode: str = "auto") -> Dict[str, Any]:
    dev_auto = resolve_device("auto")
    dev_sel = resolve_device(mode)
    return {
        "selected": dev_sel.model_dump(),
        "auto_detected": dev_auto.model_dump(),
        "modes": [
            {"id": "auto", "label": f"자동 감지 ({dev_auto.device_name})"},
            {"id": "gpu", "label": f"GPU 가속 우선 ({dev_auto.device_name})"},
            {"id": "cpu", "label": "CPU 전용 모드"},
        ],
    }


@app.post("/api/ingest/upload")
async def api_ingest_upload(file: UploadFile = File(...)) -> Dict[str, Any]:
    suffix = Path(file.filename or "video.mp4").suffix or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = Path(tmp.name)
    try:
        meta = ingest_local_video(tmp_path, file.filename or "video.mp4")
    finally:
        tmp_path.unlink(missing_ok=True)
    return {"session_id": meta.session_id, "meta": meta.model_dump()}


@app.post("/api/ingest/youtube")
def api_ingest_youtube(body: YoutubeIngestBody) -> Dict[str, Any]:
    try:
        meta = ingest_youtube_video(body.url, start_time=body.start_time, end_time=body.end_time)
        return {"session_id": meta.session_id, "meta": meta.model_dump()}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/ingest/demo")
def api_ingest_demo(body: DemoIngestBody) -> Dict[str, Any]:
    meta = generate_demo_session(body.variant)
    return {"session_id": meta.session_id, "meta": meta.model_dump()}


@app.post("/api/preflight/{session_id}")
def api_preflight(session_id: str, body: PreflightBody = PreflightBody()) -> PreflightReport:
    sdir = _session_dir(session_id)
    return run_preflight_scan(session_id, sdir, left_handed=body.left_handed)


def _save_user_calibration_sample(
    sdir: Path,
    req: TranscriptionRequest,
    guitar_type: Optional[str] = None,
) -> Optional[Path]:
    """사용자가 UI에서 입력한 `4점 보정` 좌표와 해당 시점 프레임을 능동 학습 폴더에 자동 저장한다.

    저장 파일 (backend/data/user_calibration/<session_id>_<timestamp>.*):
    - .jpg : `manual_quad_time_sec` 시점의 원본 비디오 프레임
    - .json: `manual_quad`, `manual_ref_fret`, `guitar_type`, `left_handed` 메타데이터
    - .txt : YOLO-Pose 4키포인트 정규화 라벨 (`0=body_top, 1=nut_top, 2=nut_bot, 3=body_bot`)

    본 채보 작업에 영향을 주지 않도록 어떤 예외가 발생하더라도 경고만 남기고 None을 반환한다.
    """
    if req.manual_quad is None or len(req.manual_quad) != 4:
        return None
    video_path = sdir / "video.mp4"
    if not video_path.exists():
        return None

    try:
        cap = cv2.VideoCapture(str(video_path))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        target_idx = int(round(max(0.0, float(req.manual_quad_time_sec or 0.0)) * fps))
        if total_frames > 0:
            target_idx = min(total_frames - 1, target_idx)
        cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
        ok, frame = cap.read()
        cap.release()
        if not ok or frame is None:
            return None

        USER_CALIBRATION_DIR.mkdir(parents=True, exist_ok=True)
        stamp = f"{sdir.name}_{int(time.time())}"
        img_path = USER_CALIBRATION_DIR / f"{stamp}.jpg"
        meta_path = USER_CALIBRATION_DIR / f"{stamp}.json"
        lbl_path = USER_CALIBRATION_DIR / f"{stamp}.txt"

        cv2.imwrite(str(img_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 94])
        meta = {
            "session_id": sdir.name,
            "time_sec": float(req.manual_quad_time_sec or 0.0),
            "manual_quad": req.manual_quad,
            "manual_ref_fret": int(req.manual_ref_fret),
            "guitar_type": guitar_type or req.guitar_type,
            "left_handed": bool(req.left_handed),
            "image_size": [int(frame.shape[1]), int(frame.shape[0])],
        }
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

        # manual_quad [nut_6E, ref12_6E, ref12_1e, nut_1e]를 Neck-Keypoints.pt 규약
        # [body_top, nut_top, nut_bot, body_bot]으로 변환해 YOLO-Pose .txt 라벨도 함께 기록
        h_f, w_f = frame.shape[:2]
        mq = np.asarray(req.manual_quad, dtype=np.float64)
        kpts = np.stack([mq[1], mq[0], mq[3], mq[2]], axis=0)
        xs = np.clip(kpts[:, 0], 0.0, float(w_f))
        ys = np.clip(kpts[:, 1], 0.0, float(h_f))
        x_min, x_max = max(0.0, float(xs.min()) - 4.0), min(float(w_f), float(xs.max()) + 4.0)
        y_min, y_max = max(0.0, float(ys.min()) - 4.0), min(float(h_f), float(ys.max()) + 4.0)
        cx = (0.5 * (x_min + x_max)) / float(w_f)
        cy = (0.5 * (y_min + y_max)) / float(h_f)
        bw = (x_max - x_min) / float(w_f)
        bh = (y_max - y_min) / float(h_f)
        parts = [f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"]
        for px, py in kpts:
            vis = 2 if (0.0 <= px <= w_f and 0.0 <= py <= h_f) else 1
            parts.append(f"{np.clip(px / w_f, 0.0, 1.0):.6f} {np.clip(py / h_f, 0.0, 1.0):.6f} {vis}")
        lbl_path.write_text(" ".join(parts) + "\n", encoding="utf-8")
        return meta_path
    except Exception:
        return None


def _run_transcription_job(session_id: str, req: TranscriptionRequest) -> None:
    sdir = WORKSPACE_SESSIONS / session_id
    try:
        JOBS[session_id] = JobStatus(
            session_id=session_id,
            status="running",
            stage="실행 장치 확인 중...",
            percent=5,
        )
        dev_status = resolve_device(req.device_mode)
        meta = _load_meta(sdir)

        pf_path = sdir / "preflight.json"
        preflight: Optional[PreflightReport] = None
        if pf_path.exists():
            preflight = PreflightReport.model_validate_json(pf_path.read_text(encoding="utf-8"))

        JOBS[session_id].stage = (
            "Demucs 반주 분리 및 오디오 채보 중..."
            if req.use_demucs
            else "오디오 음원 분석 및 주법 추출 중..."
        )
        JOBS[session_id].percent = 25
        audio_data = analyze_audio(
            sdir,
            guitar_type_override=req.guitar_type,
            use_demucs=req.use_demucs,
            device_status=dev_status,
        )

        JOBS[session_id].stage = "지판 격자 정합 및 양손 관절 비전 추적 중..."
        JOBS[session_id].percent = 58
        # 사용자가 4점 보정 좌표를 제공한 경우 향후 YOLO-Pose 파인튜닝을 위해 능동 학습 샘플로 자동 저장
        if req.manual_quad is not None and len(req.manual_quad) == 4:
            _save_user_calibration_sample(sdir, req, guitar_type=audio_data.get("guitar_type"))
        observations, overlays = extract_video_observations(
            sdir,
            left_handed=req.left_handed,
            manual_quad=req.manual_quad,
            manual_quad_time_sec=req.manual_quad_time_sec,
            manual_ref_fret=req.manual_ref_fret,
            sample_fps=15.0,
        )

        JOBS[session_id].stage = "오디오-비전 융합(Viterbi) 및 결측 구간 유추 중..."
        JOBS[session_id].percent = 82
        fused = fuse_audio_and_vision(
            session_id=session_id,
            audio_data=audio_data,
            observations=observations,
            overlays=overlays,
            preflight=preflight,
            tuning=req.tuning,
            custom_tuning_midi=req.custom_tuning_midi,
            capo=req.capo,
            left_handed=req.left_handed,
            bpm=audio_data["bpm"],
        )

        JOBS[session_id].stage = "타브 악보 및 Guitar Pro 파일 생성 중..."
        JOBS[session_id].percent = 94
        result = TranscriptionResult(
            session_id=session_id,
            title=meta.title,
            bpm=float(audio_data["bpm"]),
            guitar_type=audio_data["guitar_type"],
            tuning=fused["resolved_tuning"],
            tuning_label=fused["tuning_label"],
            tuning_midi=fused["tuning_midi"],
            tuning_auto_detected=fused["tuning_auto_detected"],
            capo=req.capo,
            left_handed=req.left_handed,
            device_used=dev_status,
            preflight=preflight,
            notes=fused["notes"],
            chords_timeline=fused["chords_timeline"],
            vision_overlays=overlays,
            alphatex="",
            inferred_note_count=fused["inferred_note_count"],
            total_note_count=fused["total_note_count"],
        )
        _save_result_and_exports(sdir, result)

        JOBS[session_id] = JobStatus(
            session_id=session_id,
            status="completed",
            stage="채보 완료",
            percent=100,
            result=result,
        )
    except Exception as exc:
        JOBS[session_id] = JobStatus(
            session_id=session_id,
            status="failed",
            stage="오류 발생",
            percent=100,
            error=str(exc),
        )


@app.post("/api/transcribe/{session_id}")
def api_transcribe(
    session_id: str,
    req: TranscriptionRequest,
    background_tasks: BackgroundTasks,
) -> JobStatus:
    _session_dir(session_id)
    job = JobStatus(
        session_id=session_id,
        status="queued",
        stage="작업 대기 중...",
        percent=0,
    )
    JOBS[session_id] = job
    EXECUTOR.submit(_run_transcription_job, session_id, req)
    return job


@app.get("/api/jobs/{session_id}")
def api_job_status(session_id: str) -> JobStatus:
    if session_id in JOBS:
        return JOBS[session_id]
    sdir = _session_dir(session_id)
    res_path = sdir / "result.json"
    if res_path.exists():
        res = _load_result(sdir)
        return JobStatus(session_id=session_id, status="completed", stage="완료", percent=100, result=res)
    raise HTTPException(status_code=404, detail="Job not found")


@app.patch("/api/result/{session_id}/notes/{note_id}")
def api_update_note(session_id: str, note_id: str, patch: NoteUpdateRequest) -> TranscriptionResult:
    sdir = _session_dir(session_id)
    result = _load_result(sdir)
    open_map = resolve_open_tuning_map(result.tuning, result.tuning_midi)

    target = next((n for n in result.notes if n.id == note_id), None)
    if target is None:
        raise HTTPException(status_code=404, detail=f"Note not found: {note_id}")

    old_string = target.string

    if patch.string is not None:
        target.string = patch.string
    if patch.fret is not None:
        target.fret = patch.fret
    if patch.stroke is not None:
        target.stroke = patch.stroke
    if patch.techniques is not None:
        target.techniques = patch.techniques
    if patch.finger is not None:
        target.finger = patch.finger

    # Keep midi_pitch & note_name consistent with new (string, fret)
    target.midi_pitch = open_map[target.string] + result.capo + target.fret
    target.note_name = midi_to_name(target.midi_pitch)
    target.is_inferred = False
    target.inference_source = "user_edited"
    target.alternatives = [
        FretAlternative(string=cs, fret=cf)
        for cs, cf in candidates_for_pitch(target.midi_pitch, result.tuning, result.capo, open_map=open_map)
        if not (cs == target.string and cf == target.fret)
    ]

    # Resolve any same-slice string collision with another note
    slice_notes = [n for n in result.notes if abs(n.time_sec - target.time_sec) <= 0.045]
    used_strings = {n.string for n in slice_notes if n.id != target.id}
    used_strings.add(target.string)
    for other in slice_notes:
        if other.id == target.id or other.string != target.string:
            continue
        other_cands = candidates_for_pitch(other.midi_pitch, result.tuning, result.capo, open_map=open_map)
        # Prefer old_string first if free, then any unused string
        chosen = next((c for c in other_cands if c[0] == old_string and c[0] not in used_strings), None)
        if chosen is None:
            chosen = next((c for c in other_cands if c[0] not in used_strings), None)
        if chosen is not None:
            other.string, other.fret = chosen
            used_strings.add(other.string)
            other.alternatives = [
                FretAlternative(string=cs, fret=cf)
                for cs, cf in other_cands
                if not (cs == other.string and cf == other.fret)
            ]

    _save_result_and_exports(sdir, result)
    if session_id in JOBS:
        JOBS[session_id].result = result
    return result


@app.get("/api/export/{session_id}/{fmt}")
def api_export(session_id: str, fmt: str):
    sdir = _session_dir(session_id)
    result = _load_result(sdir)
    exports_dir = sdir / "exports"
    exports_dir.mkdir(exist_ok=True)
    fmt_l = fmt.lower()

    if fmt_l == "alphatex":
        return PlainTextResponse(result.alphatex or to_alphatex(result))
    if fmt_l == "gp5":
        out = exports_dir / "score.gp5"
        if not out.exists():
            export_gp5(result, out)
        return FileResponse(out, media_type="application/octet-stream", filename=f"{session_id}.gp5")
    if fmt_l == "musicxml":
        out = exports_dir / "score.musicxml"
        export_musicxml(result, out)
        return FileResponse(out, media_type="application/xml", filename=f"{session_id}.musicxml")
    if fmt_l == "pdf":
        out = exports_dir / "score.pdf"
        export_pdf(result, out)
        return FileResponse(out, media_type="application/pdf", filename=f"{session_id}.pdf")
    if fmt_l == "mid":
        out = exports_dir / "score.mid"
        export_midi(result, out)
        return FileResponse(out, media_type="audio/midi", filename=f"{session_id}.mid")

    raise HTTPException(status_code=400, detail=f"Unsupported export format: {fmt}")


@app.get("/api/media/{session_id}/video")
def api_media_video(session_id: str) -> FileResponse:
    sdir = _session_dir(session_id)
    vid = sdir / "video.mp4"
    if not vid.exists():
        raise HTTPException(status_code=404, detail="Video missing")
    return FileResponse(vid, media_type="video/mp4")


@app.get("/api/media/{session_id}/preview")
def api_media_preview(session_id: str) -> FileResponse:
    sdir = _session_dir(session_id)
    img = sdir / "preview.jpg"
    if not img.exists():
        raise HTTPException(status_code=404, detail="Preview image missing")
    return FileResponse(img, media_type="image/jpeg")


if VENDOR_DIR.exists():
    app.mount("/vendor", StaticFiles(directory=str(VENDOR_DIR)), name="vendor")
if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
