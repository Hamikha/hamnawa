from __future__ import annotations

from pathlib import Path
import os
import shutil
import sys
import tempfile


CACHE_DIR = Path("cache")

def get_project_root() -> Path:
    return Path.cwd()

def get_ffmpeg_executable(project_root: Path | None = None) -> str | None:
    root = project_root or get_project_root()
    local_ffmpeg = CACHE_DIR / "bin" / "ffmpeg.exe"
    if local_ffmpeg.is_file():
        return str(local_ffmpeg)

    try:
        import imageio_ffmpeg

        src_exe = Path(imageio_ffmpeg.get_ffmpeg_exe())
        if src_exe.is_file():
            local_ffmpeg.parent.mkdir(parents=True, exist_ok=True)
            if not local_ffmpeg.exists() or local_ffmpeg.stat().st_size != src_exe.stat().st_size:
                shutil.copy2(src_exe, local_ffmpeg)
            return str(local_ffmpeg)
    except Exception:
        pass

    return shutil.which("ffmpeg")

def configure_local_environment(data_dir: Path = Path('data'), cache_dir: Path = Path('cache'), out_dir: Path = Path('outputs'), *, project_root: Path | None = None, quiet_hub: bool = True) -> Path:
    global CACHE_DIR
    project_root = project_root or get_project_root()
    CACHE_DIR = Path(cache_dir).resolve()

    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass

    cache_root = CACHE_DIR
    subdirs = (
        cache_root / "huggingface" / "hub",
        cache_root / "huggingface" / "datasets",
        cache_root / "torch",
        cache_root / "torch" / "inductor",
        cache_root / "triton",
        cache_root / "cuda",
        cache_root / "pip",
        cache_root / "tmp",
        cache_root / "bin",
        Path(out_dir).resolve(),
        Path(data_dir).resolve(),
        project_root / "checkpoints",
    )
    for folder in subdirs:
        folder.mkdir(parents=True, exist_ok=True)

    env_overrides = {
        "HF_HOME": str(cache_root / "huggingface"),
        "HF_HUB_CACHE": str(cache_root / "huggingface" / "hub"),
        "HF_DATASETS_CACHE": str(cache_root / "huggingface" / "datasets"),
        "TORCH_HOME": str(cache_root / "torch"),
        "TORCHINDUCTOR_CACHE_DIR": str(cache_root / "torch" / "inductor"),
        "TRITON_CACHE_DIR": str(cache_root / "triton"),
        "CUDA_CACHE_PATH": str(cache_root / "cuda"),
        "PIP_CACHE_DIR": str(cache_root / "pip"),
        "XDG_CACHE_HOME": str(cache_root),
        "TMP": str(cache_root / "tmp"),
        "TEMP": str(cache_root / "tmp"),
        "TMPDIR": str(cache_root / "tmp"),
        "TOKENIZERS_PARALLELISM": "false",
        "PYTHONUTF8": "1",
        "PYTHONIOENCODING": "utf-8",
    }
    for key, value in env_overrides.items():
        os.environ[key] = value
    if quiet_hub:
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    tempfile.tempdir = str(cache_root / "tmp")

    env_file = project_root / ".env"
    if env_file.is_file():
        try:
            from dotenv import load_dotenv

            load_dotenv(dotenv_path=env_file, override=False)
        except ImportError:
            pass

    ffmpeg_exe = get_ffmpeg_executable(project_root)
    if ffmpeg_exe:
        bin_dir = str(Path(ffmpeg_exe).parent)
        current_path = os.environ.get("PATH", "")
        if bin_dir not in current_path.split(os.pathsep):
            os.environ["PATH"] = f"{bin_dir}{os.pathsep}{current_path}"

    return project_root

def check_gpu_headroom(min_free_gb: float = 20.0, force: bool = False) -> dict[str, object]:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU is not available in PyTorch. "
            "Run 01_setup_env.bat and 02_verify_gpu.bat first."
        )

    free_bytes, total_bytes = torch.cuda.mem_get_info(0)
    free_gb = free_bytes / (1024**3)
    total_gb = total_bytes / (1024**3)
    props = torch.cuda.get_device_properties(0)
    cc = torch.cuda.get_device_capability(0)

    print(
        f"[GPU] {props.name} | Compute Capability: {cc} | "
        f"Free VRAM: {free_gb:.2f} GB / {total_gb:.2f} GB"
    )

    if free_gb < min_free_gb and not force:
        print(
            f"[SAFE-STOP] Free VRAM ({free_gb:.2f} GB) is below {min_free_gb:.1f} GB needed "
            "for this Phase 0 run.\n"
            "Another process (such as your supervisor's job) may be using the GPU.\n"
            "Please wait until VRAM is free, or re-run with --force to override."
        )
        raise SystemExit(2)

    return {
        "name": props.name,
        "compute_capability": list(cc),
        "free_gb": round(free_gb, 2),
        "total_gb": round(total_gb, 2),
    }
