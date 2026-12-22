"""Download and vendor MediaPipe HandLandmarker model and AlphaTab dist assets locally."""

from __future__ import annotations

import io
import json
import shutil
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
ALPHATAB_REGISTRY_URL = "https://registry.npmjs.org/@coderline/alphatab/latest"


def download_hand_landmarker() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    target = MODELS_DIR / "hand_landmarker.task"
    if target.exists() and target.stat().st_size > 5_000_000:
        print(f"Already present: {target} ({target.stat().st_size} bytes)")
        return
    print(f"Downloading {HAND_LANDMARKER_URL} -> {target}")
    req = urllib.request.Request(HAND_LANDMARKER_URL, headers={"User-Agent": "GuitarVisionTab/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read()
    target.write_bytes(data)
    print(f"Saved hand_landmarker.task ({len(data)} bytes)")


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


def main() -> None:
    download_hand_landmarker()
    download_alphatab()


if __name__ == "__main__":
    main()
