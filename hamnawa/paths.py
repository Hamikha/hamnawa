from pathlib import Path
import os

DEFAULT_EARS = "Hami23/hamnawa-ears-urdu-v4"
DEFAULT_MOUTH = "mlwithabdullah/omnivoice-urdu-6000"
DEFAULT_BRAIN = "gemma4_26b_a4b"


def hamnawa_home() -> Path:
    return Path(os.environ.get("HAMNAWA_HOME") or Path.home() / ".hamnawa").expanduser().resolve()


def prepare_environment(home: Path) -> None:
    from hamnawa.runtime import configure_local_environment

    default_hf = Path(os.environ.get("HF_HOME") or Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "huggingface")
    os.environ.setdefault("HF_TOKEN_PATH", str(default_hf / "token"))
    configure_local_environment(home / "data", home / "cache", home / "outputs", project_root=home, quiet_hub=False)


def print_gpu(device) -> None:
    import torch

    if device.type != "cuda":
        print("[GPU] No CUDA device available. Ears and Mouth will run on CPU.")
        return
    free, total = (size / 1024**3 for size in torch.cuda.mem_get_info(device))
    print(f"[GPU] {torch.cuda.get_device_name(device)} | {free:.2f} GiB free / {total:.2f} GiB total")
    if total < 24:
        print("[GPU] Warning: less than 24 GiB of VRAM.")
