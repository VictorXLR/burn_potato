"""Device selection: CUDA, Apple MPS, or CPU fallback so every experiment runs anywhere."""

import os

import torch


def pick_device(preferred=None):
    """Return the best available torch.device, honouring POTATO_DEVICE or an explicit choice."""
    choice = preferred or os.environ.get("POTATO_DEVICE", "auto")
    if choice != "auto":
        return torch.device(choice)
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def device_name(device):
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    if device.type == "mps":
        return "Apple Silicon (MPS)"
    return f"CPU ({torch.get_num_threads()} threads)"


def device_info(device):
    info = {"type": device.type, "name": device_name(device), "torch": torch.__version__}
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        info.update(
            total_memory_gb=round(props.total_memory / 1e9, 2),
            multiprocessors=props.multi_processor_count,
            capability=f"{props.major}.{props.minor}",
        )
    return info


def supported_dtypes(device):
    """Floating-point dtypes worth benchmarking on this device."""
    dtypes = {"fp32": torch.float32}
    if device.type == "cuda":
        dtypes["fp16"] = torch.float16
        if torch.cuda.is_bf16_supported():
            dtypes["bf16"] = torch.bfloat16
    elif device.type == "mps":
        dtypes["fp16"] = torch.float16
    else:
        dtypes["bf16"] = torch.bfloat16
    return dtypes
