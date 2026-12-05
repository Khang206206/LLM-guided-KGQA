"""GPU info for the T4 smoke test (works for both vLLM, which pre-allocates, and HF backends)."""
import subprocess


def gpu_info() -> dict:
    """Name, total and currently used memory (MiB) of each visible GPU, via nvidia-smi. Empty if unavailable."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True, timeout=10,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    gpus = [dict(zip(("name", "total_mib", "used_mib"), (p.strip() for p in line.split(",")))) for line in out.strip().splitlines()]
    return {"gpus": gpus, "used_mib_total": sum(int(g["used_mib"]) for g in gpus)}


def torch_peak_mib() -> float | None:
    """Peak memory allocated by PyTorch in this process (meaningful for the HF backend only)."""
    try:
        import torch

        return round(torch.cuda.max_memory_allocated() / 2**20, 1) if torch.cuda.is_available() else None
    except ImportError:
        return None
