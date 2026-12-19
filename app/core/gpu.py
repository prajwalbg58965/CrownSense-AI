"""GPU device resolution and runtime telemetry helpers (no web dependencies)."""
from __future__ import annotations

import logging

logger = logging.getLogger("crowd_sense.gpu")

_NVML_READY: bool | None = None


def resolve_device(preferred: str = "auto") -> str:
    """Resolve torch inference device string ('cuda:0', 'cuda:N', or 'cpu')."""
    pref = (preferred or "auto").strip().lower()
    if pref == "cpu":
        return "cpu"

    try:
        import torch
    except Exception:
        return "cpu"

    if not torch.cuda.is_available():
        if pref.startswith("cuda"):
            logger.warning("CUDA device %r requested but torch.cuda is unavailable; falling back to CPU.", preferred)
        return "cpu"

    if pref in ("auto", "cuda", "gpu"):
        return "cuda:0"
    if pref.startswith("cuda:"):
        try:
            idx = int(pref.split(":", 1)[1])
            if 0 <= idx < torch.cuda.device_count():
                return f"cuda:{idx}"
        except ValueError:
            pass
        logger.warning("Invalid CUDA device index %r; using cuda:0.", preferred)
        return "cuda:0"
    return "cpu"


def _cuda_index(device: str) -> int:
    if ":" in device:
        try:
            return max(0, int(device.split(":", 1)[1]))
        except ValueError:
            return 0
    return 0


def _ensure_nvml() -> bool:
    global _NVML_READY
    if _NVML_READY is not None:
        return _NVML_READY
    try:
        import pynvml

        pynvml.nvmlInit()
        _NVML_READY = True
    except Exception:
        _NVML_READY = False
    return _NVML_READY


def get_gpu_stats(device: str = "auto") -> dict:
    """Collect active compute device, CUDA status, GPU utilization %, and VRAM usage."""
    resolved = resolve_device(device) if device in ("auto", "cuda", "gpu", "") else device
    try:
        import torch
        cuda_avail = bool(torch.cuda.is_available())
    except Exception:
        torch = None
        cuda_avail = False

    using_gpu = cuda_avail and resolved.startswith("cuda")
    if not using_gpu:
        return {
            "device": "cpu",
            "device_name": "CPU",
            "cuda_available": cuda_avail,
            "using_gpu": False,
            "gpu_util_pct": None,
            "vram_used_mb": None,
            "vram_total_mb": None,
        }

    idx = _cuda_index(resolved)
    device_name = "CUDA GPU"
    gpu_util: float | None = None
    vram_used_mb: float | None = None
    vram_total_mb: float | None = None

    if torch is not None:
        try:
            device_name = str(torch.cuda.get_device_name(idx))
        except Exception:
            pass

    if _ensure_nvml():
        try:
            import pynvml

            handle = pynvml.nvmlDeviceGetHandleByIndex(idx)
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            gpu_util = float(util.gpu)
            vram_used_mb = round(mem.used / (1024.0 * 1024.0), 1)
            vram_total_mb = round(mem.total / (1024.0 * 1024.0), 1)
        except Exception:
            pass

    if (vram_used_mb is None or vram_total_mb is None) and torch is not None:
        try:
            free_b, total_b = torch.cuda.mem_get_info(idx)
            vram_total_mb = round(total_b / (1024.0 * 1024.0), 1)
            vram_used_mb = round((total_b - free_b) / (1024.0 * 1024.0), 1)
        except Exception:
            pass

    return {
        "device": resolved,
        "device_name": device_name,
        "cuda_available": cuda_avail,
        "using_gpu": True,
        "gpu_util_pct": gpu_util,
        "vram_used_mb": vram_used_mb,
        "vram_total_mb": vram_total_mb,
    }


def model_device_str(model) -> str:
    """Inspect a torch/Ultralytics model and return its actual parameter device string."""
    if model is None:
        return "cpu"
    inner = getattr(model, "model", model)
    params_fn = getattr(inner, "parameters", None)
    if callable(params_fn):
        try:
            p = next(params_fn())
            return str(p.device)
        except StopIteration:
            pass
        except Exception:
            pass
    predictor = getattr(model, "predictor", None)
    dev = getattr(predictor, "device", None)
    if dev is not None:
        return str(dev)
    return "unknown"
