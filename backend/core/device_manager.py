"""Hardware execution backend manager (CUDA -> DirectML -> CPU)."""

from __future__ import annotations

import logging
import pathlib
import subprocess
from functools import lru_cache
from typing import List, Optional

# Import torch before onnxruntime so PyTorch CUDA/cuDNN DLLs are visible on Windows PATH.
try:
    import torch  # type: ignore
    TORCH_AVAILABLE = True
except Exception:
    torch = None  # type: ignore
    TORCH_AVAILABLE = False

try:
    import onnxruntime as ort  # type: ignore
    if hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls(directory="")
        except Exception:
            pass
    ORT_AVAILABLE = True
except Exception:
    ort = None  # type: ignore
    ORT_AVAILABLE = False

from .models import DeviceStatus

logger = logging.getLogger(__name__)


def _find_basic_pitch_onnx() -> Optional[pathlib.Path]:
    try:
        import basic_pitch  # type: ignore
        p = pathlib.Path(basic_pitch.__file__).parent / "saved_models/icassp_2022/nmp.onnx"
        return p if p.exists() else None
    except Exception:
        return None


@lru_cache(maxsize=8)
def probe_ort_provider(provider_name: str) -> bool:
    """Check whether ONNX Runtime can genuinely initialize a session on provider_name."""
    if not ORT_AVAILABLE or ort is None:
        return False
    avail = ort.get_available_providers()
    if provider_name not in avail:
        return False
    if provider_name == "CPUExecutionProvider":
        return True

    onnx_path = _find_basic_pitch_onnx()
    if onnx_path is None:
        return provider_name in avail

    try:
        import numpy as np  # type: ignore
        sess_opts = ort.SessionOptions()
        sess_opts.log_severity_level = 3
        sess = ort.InferenceSession(
            str(onnx_path),
            sess_options=sess_opts,
            providers=[provider_name, "CPUExecutionProvider"],
        )
        active = sess.get_providers()
        if not (active and active[0] == provider_name):
            return False
        # Run a tiny dummy pass to ensure cuDNN/DirectML kernels execute without DLL errors
        dummy = np.zeros((1, 43844, 1), dtype=np.float32)
        sess.run(
            ["StatefulPartitionedCall:1", "StatefulPartitionedCall:2", "StatefulPartitionedCall:0"],
            {"serving_default_input_2:0": dummy},
        )
        return True
    except Exception as exc:
        logger.warning("ONNX Runtime probe failed for %s: %s", provider_name, exc)
        return False


def _detect_gpu_name() -> str:
    if TORCH_AVAILABLE and torch is not None and torch.cuda.is_available():
        try:
            return str(torch.cuda.get_device_name(0))
        except Exception:
            pass
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip().splitlines()[0]
    except Exception:
        pass
    try:
        res = subprocess.run(
            ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_VideoController).Name"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if res.returncode == 0 and res.stdout.strip():
            lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
            for ln in lines:
                if any(k in ln.upper() for k in ("NVIDIA", "RTX", "GTX", "AMD", "RADEON", "ARC")):
                    return ln
            if lines:
                return lines[0]
    except Exception:
        pass
    return "GPU"


@lru_cache(maxsize=4)
def resolve_device(requested_mode: str = "auto") -> DeviceStatus:
    """Resolve active execution device honoring auto / gpu / cpu selection."""
    mode = requested_mode if requested_mode in ("auto", "gpu", "cpu") else "auto"

    if mode == "cpu":
        return DeviceStatus(
            requested_mode="cpu",
            active_backend="cpu",
            device_name="CPU 전용 모드",
            ort_providers=["CPUExecutionProvider"],
            torch_device="cpu",
            gpu_available=_has_any_gpu_capability(),
            details="사용자 설정에 의해 CPU 전용 모드로 실행됩니다.",
        )

    torch_cuda = bool(TORCH_AVAILABLE and torch is not None and torch.cuda.is_available())
    ort_cuda = probe_ort_provider("CUDAExecutionProvider")
    ort_dml = probe_ort_provider("DmlExecutionProvider")

    ort_providers: List[str]
    if ort_cuda:
        ort_providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    elif ort_dml:
        ort_providers = ["DmlExecutionProvider", "CPUExecutionProvider"]
    else:
        ort_providers = ["CPUExecutionProvider"]

    torch_device = "cuda" if torch_cuda else "cpu"
    gpu_name = _detect_gpu_name() if (torch_cuda or ort_cuda or ort_dml) else "CPU"

    if ort_cuda and torch_cuda:
        active_backend = "cuda"
        details = f"PyTorch CUDA + ONNX CUDA 가속 활성화 ({gpu_name})"
    elif torch_cuda and ort_dml:
        active_backend = "cuda+directml"
        details = f"PyTorch CUDA + ONNX DirectML 가속 활성화 ({gpu_name})"
    elif torch_cuda:
        active_backend = "cuda"
        details = f"PyTorch CUDA 활성화, ONNX는 CPU 폴백 ({gpu_name})"
    elif ort_dml:
        active_backend = "directml"
        details = f"ONNX DirectML 외장/내장 GPU 가속 활성화 ({gpu_name})"
    elif ort_cuda:
        active_backend = "cuda"
        details = f"ONNX CUDA 가속 활성화 ({gpu_name})"
    else:
        active_backend = "cpu"
        details = "사용 가능한 GPU 가속기가 감지되지 않아 CPU 모드로 동작합니다."

    return DeviceStatus(
        requested_mode=mode,  # type: ignore[arg-type]
        active_backend=active_backend,
        device_name=gpu_name if active_backend != "cpu" else "CPU",
        ort_providers=ort_providers,
        torch_device=torch_device,
        gpu_available=(active_backend != "cpu"),
        details=details,
    )


def _has_any_gpu_capability() -> bool:
    if TORCH_AVAILABLE and torch is not None and torch.cuda.is_available():
        return True
    return probe_ort_provider("CUDAExecutionProvider") or probe_ort_provider("DmlExecutionProvider")
