"""Download and vendor MediaPipe HandLandmarker model and AlphaTab dist assets locally."""

from __future__ import annotations

import io
import json
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "backend" / "models"
ALPHATAB_DIR = ROOT_DIR / "frontend" / "vendor" / "alphatab"

HAND_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
POSE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)
CLIPSEG_ASSETS = [
    (
        "clipseg_rd64_quantized.onnx",
        "https://huggingface.co/Xenova/clipseg-rd64-refined/resolve/main/onnx/model_quantized.onnx",
        100_000_000,
    ),
    (
        "clipseg_vocab.json",
        "https://huggingface.co/Xenova/clipseg-rd64-refined/raw/main/vocab.json",
        500_000,
    ),
    (
        "clipseg_merges.txt",
        "https://huggingface.co/Xenova/clipseg-rd64-refined/raw/main/merges.txt",
        300_000,
    ),
]
# 실제 기타 이미지로 사전학습된 공개 MIT 라이선스 YOLO 가중치 목록
# 출처: https://github.com/MaksymMaryniuk/Guitar-Analyzer (MIT License)
# - Guitar-Detection.pt: 프레임 내 기타 전체 바운딩 박스(AABB) 검출기
# - Neck-Keypoints.pt: 지판(프렛보드) 4개 모서리를 예측하는 YOLO-Pose 모델
# - Neck-OBB.pt: 회전된 지판 영역(Oriented Bounding Box) 보조 검출기
YOLO_GUITAR_ASSETS = [
    (
        "Guitar-Detection.pt",
        "https://raw.githubusercontent.com/MaksymMaryniuk/Guitar-Analyzer/master/models/Guitar-Detection.pt",
        5_000_000,
    ),
    (
        "Neck-Keypoints.pt",
        "https://raw.githubusercontent.com/MaksymMaryniuk/Guitar-Analyzer/master/models/Neck-Keypoints.pt",
        5_500_000,
    ),
    (
        "Neck-OBB.pt",
        "https://raw.githubusercontent.com/MaksymMaryniuk/Guitar-Analyzer/master/models/Neck-OBB.pt",
        5_400_000,
    ),
]
ALPHATAB_REGISTRY_URL = "https://registry.npmjs.org/@coderline/alphatab/latest"


def _download_with_ua(url: str, target: Path, min_bytes: int, timeout: int = 120) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.stat().st_size >= min_bytes:
        print(f"Already present: {target} ({target.stat().st_size} bytes)")
        return
    print(f"Downloading {url} -> {target}")
    req = urllib.request.Request(url, headers={"User-Agent": "GuitarVisionTab/2.6"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read()
    target.write_bytes(data)
    print(f"Saved {target.name} ({len(data)} bytes)")


def download_hand_landmarker() -> None:
    _download_with_ua(HAND_LANDMARKER_URL, MODELS_DIR / "hand_landmarker.task", 5_000_000, timeout=60)


def download_pose_landmarker() -> None:
    _download_with_ua(POSE_LANDMARKER_URL, MODELS_DIR / "pose_landmarker_lite.task", 4_000_000, timeout=60)


def download_clipseg_assets() -> None:
    """CLIPSeg ONNX 제로샷 시맨틱 세그멘테이션 모델 및 토크나이저 파일 다운로드."""
    for fname, url, min_bytes in CLIPSEG_ASSETS:
        _download_with_ua(url, MODELS_DIR / fname, min_bytes, timeout=240)


def download_yolo_guitar_models() -> None:
    """실제 기타 이미지로 학습된 MIT 라이선스 YOLO 검출/4점 포즈 가중치 다운로드.

    각 파일은 git에 커밋하지 않고 backend/models/ 아래에 로컬 캐시한다(.gitignore 처리).
    """
    for fname, url, min_bytes in YOLO_GUITAR_ASSETS:
        _download_with_ua(url, MODELS_DIR / fname, min_bytes, timeout=180)


def download_alphatab() -> None:
    if (ALPHATAB_DIR / "alphaTab.min.js").exists() and (ALPHATAB_DIR / "font" / "Bravura.woff2").exists():
        print(f"AlphaTab vendor assets already present at {ALPHATAB_DIR}")
        return

    print(f"Fetching AlphaTab metadata from {ALPHATAB_REGISTRY_URL}")
    with urllib.request.urlopen(ALPHATAB_REGISTRY_URL, timeout=30) as resp:
        meta = json.loads(resp.read().decode("utf-8"))

    tarball_url = meta["dist"]["tarball"]
    version = meta.get("version", "unknown")
    print(f"Downloading @coderline/alphatab {version}: {tarball_url}")
    with urllib.request.urlopen(tarball_url, timeout=60) as resp:
        tgz_bytes = resp.read()

    if ALPHATAB_DIR.exists():
        shutil.rmtree(ALPHATAB_DIR)
    ALPHATAB_DIR.mkdir(parents=True, exist_ok=True)

    count = 0
    with tarfile.open(fileobj=io.BytesIO(tgz_bytes), mode="r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            prefix = "package/dist/"
            if not member.name.startswith(prefix):
                continue
            rel = member.name[len(prefix):]
            if not rel or rel.endswith(".map") or rel.endswith(".d.ts"):
                continue
            dest = ALPHATAB_DIR / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            src_f = tf.extractfile(member)
            if src_f is not None:
                dest.write_bytes(src_f.read())
                count += 1
    print(f"Extracted {count} AlphaTab dist files to {ALPHATAB_DIR}")


def ensure_fretboard_kp_model() -> None:
    kp_path = MODELS_DIR / "fretboard_kp4.pt"
    if kp_path.exists() and kp_path.stat().st_size > 200_000:
        print(f"Already present: {kp_path} ({kp_path.stat().st_size} bytes)")
        return
    trainer = ROOT_DIR / "scripts" / "train_fretboard_kp_model.py"
    if trainer.exists():
        print(f"Training dedicated 4-corner fretboard keypoint model via {trainer}")
        subprocess.run([sys.executable, str(trainer)], check=True)


def main() -> None:
    download_hand_landmarker()
    download_pose_landmarker()
    download_clipseg_assets()
    download_yolo_guitar_models()
    ensure_fretboard_kp_model()
    download_alphatab()


if __name__ == "__main__":
    main()
