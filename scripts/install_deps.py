"""Hardware-aware dependency installer for GuitarVisionTab."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent


def run(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    print(">>>", " ".join(cmd), flush=True)
    return subprocess.run(cmd, check=check, text=True)


def has_nvidia_gpu() -> bool:
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return res.returncode == 0 and bool(res.stdout.strip())
    except Exception:
        return False


def test_cuda_ort(py: str) -> bool:
    code = (
        "import torch, onnxruntime as ort, numpy as np\n"
        "if hasattr(ort, 'preload_dlls'):\n"
        "    try: ort.preload_dlls(directory='')\n"
        "    except Exception: pass\n"
        "print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available())\n"
        "print('providers:', ort.get_available_providers())\n"
        "assert 'CUDAExecutionProvider' in ort.get_available_providers()\n"
        "import basic_pitch, pathlib\n"
        "onnx_p = pathlib.Path(basic_pitch.__file__).parent / 'saved_models/icassp_2022/nmp.onnx'\n"
        "sess = ort.InferenceSession(str(onnx_p), providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])\n"
        "assert sess.get_providers()[0] == 'CUDAExecutionProvider'\n"
        "x = np.zeros((1, 43844, 1), dtype=np.float32)\n"
        "sess.run(['StatefulPartitionedCall:1', 'StatefulPartitionedCall:2', 'StatefulPartitionedCall:0'], {'serving_default_input_2:0': x})\n"
        "print('CUDA ORT inference verified!')\n"
    )
    res = subprocess.run([py, "-c", code], capture_output=True, text=True)
    print(res.stdout)
    if res.returncode != 0:
        print("CUDA ORT probe failed:", res.stderr)
    return res.returncode == 0


def test_directml_ort(py: str) -> bool:
    code = (
        "import onnxruntime as ort, numpy as np\n"
        "print('providers:', ort.get_available_providers())\n"
        "assert 'DmlExecutionProvider' in ort.get_available_providers()\n"
        "import basic_pitch, pathlib\n"
        "onnx_p = pathlib.Path(basic_pitch.__file__).parent / 'saved_models/icassp_2022/nmp.onnx'\n"
        "sess = ort.InferenceSession(str(onnx_p), providers=['DmlExecutionProvider', 'CPUExecutionProvider'])\n"
        "assert sess.get_providers()[0] == 'DmlExecutionProvider'\n"
        "x = np.zeros((1, 43844, 1), dtype=np.float32)\n"
        "sess.run(['StatefulPartitionedCall:1', 'StatefulPartitionedCall:2', 'StatefulPartitionedCall:0'], {'serving_default_input_2:0': x})\n"
        "print('DirectML ORT inference verified!')\n"
    )
    res = subprocess.run([py, "-c", code], capture_output=True, text=True)
    print(res.stdout)
    if res.returncode != 0:
        print("DirectML ORT probe failed:", res.stderr)
    return res.returncode == 0


def main() -> None:
    py = sys.executable
    run([py, "-m", "pip", "install", "--upgrade", "pip"])
    run([py, "-m", "pip", "install", "-r", str(ROOT_DIR / "requirements.txt")])
    run([py, "-m", "pip", "install", "--no-deps", "basic-pitch==0.4.0"])

    if has_nvidia_gpu():
        # ultralytics YOLO-Pose가 RTX/GTX GPU에서 즉시 CUDA로 동작하도록 torch, torchvision, torchaudio를 동일 cu130 인덱스로 설치
        print("NVIDIA GPU detected. Installing PyTorch (cu130) + torchvision and testing ONNX Runtime GPU...", flush=True)
        run([
            py, "-m", "pip", "install", "--force-reinstall", "--no-deps", "torch", "torchvision", "torchaudio",
            "--index-url", "https://download.pytorch.org/whl/cu130",
        ])
        run([py, "-m", "pip", "install", "onnxruntime-gpu"])
        if not test_cuda_ort(py):
            print("CUDAExecutionProvider failed real inference; switching ONNX Runtime to DirectML...", flush=True)
            run([py, "-m", "pip", "uninstall", "-y", "onnxruntime-gpu", "onnxruntime"], check=False)
            run([py, "-m", "pip", "install", "onnxruntime-directml"])
            if not test_directml_ort(py):
                print("DirectML probe failed; falling back to CPU onnxruntime.", flush=True)
                run([py, "-m", "pip", "uninstall", "-y", "onnxruntime-directml"], check=False)
                run([py, "-m", "pip", "install", "onnxruntime"])
    elif sys.platform == "win32":
        # AMD/Intel GPU 또는 CPU Windows 환경에서도 YOLO-Pose 및 오디오 분석이 동작하도록 torchvision 함께 설치
        print("Windows non-NVIDIA GPU/CPU detected. Installing PyTorch + torchvision + onnxruntime-directml...", flush=True)
        run([py, "-m", "pip", "install", "torch", "torchvision", "torchaudio"])
        run([py, "-m", "pip", "install", "onnxruntime-directml"])
        if not test_directml_ort(py):
            run([py, "-m", "pip", "uninstall", "-y", "onnxruntime-directml"], check=False)
            run([py, "-m", "pip", "install", "onnxruntime"])
    else:
        run([py, "-m", "pip", "install", "torch", "torchvision", "torchaudio", "onnxruntime"])

    print("Dependency installation complete.", flush=True)


if __name__ == "__main__":
    main()
