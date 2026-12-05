from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any
from hamnawa.ears.files import _fs_op_with_retry
from hamnawa.paths import DEFAULT_BRAIN, DEFAULT_EARS, DEFAULT_MOUTH


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    _fs_op_with_retry(os.replace, str(tmp), str(path), retries=8)


def _detect_host_cuda_major() -> int:
    try:
        res = subprocess.run(
            ["nvidia-smi"],
            capture_output=True,
            text=True,
            timeout=10,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0,
        )
        m = re.search(r"CUDA Version:\s*(\d+)\.", res.stdout)
        if m:
            return int(m.group(1))
    except Exception:
        pass
    return 12


def pick_llama_release_assets(
    assets: list[dict[str, Any]],
    prefer_cuda_major: int = 12,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    all_cuda_bins = [
        a for a in assets
        if re.search(r"llama-.*-bin-win-cuda-.*x64\.zip$", str(a.get("name", "")), re.IGNORECASE)
    ]
    if not all_cuda_bins:
        return None, None

    def _cuda_ver_key(asset: dict[str, Any]) -> tuple[int, int]:
        m = re.search(r"cuda-(\d+)(?:\.(\d+))?", str(asset.get("name", "")), re.IGNORECASE)
        if not m:
            return (0, 0)
        return (int(m.group(1)), int(m.group(2) or 0))


    compat = [a for a in all_cuda_bins if _cuda_ver_key(a)[0] <= prefer_cuda_major]
    pool = compat if compat else all_cuda_bins
    pool.sort(key=_cuda_ver_key, reverse=True)
    chosen_bin = pool[0]
    chosen_ver = _cuda_ver_key(chosen_bin)

    cudart_zips = [
        a for a in assets
        if re.search(r"cudart-llama-bin-win-cuda-.*x64\.zip$", str(a.get("name", "")), re.IGNORECASE)
    ]
    chosen_cudart = None
    for cz in cudart_zips:
        if _cuda_ver_key(cz) == chosen_ver:
            chosen_cudart = cz
            break
    if chosen_cudart is None and cudart_zips:
        compat_c = [c for c in cudart_zips if _cuda_ver_key(c)[0] <= chosen_ver[0]]
        cpool = compat_c if compat_c else cudart_zips
        cpool.sort(key=_cuda_ver_key, reverse=True)
        chosen_cudart = cpool[0]
    return chosen_bin, chosen_cudart


def _download_url_to(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "hamnawa-setup/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as fh:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        last_print = time.perf_counter()
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            fh.write(chunk)
            done += len(chunk)
            now = time.perf_counter()
            if now - last_print >= 2.0:
                if total > 0:
                    print(f"    {dst.name}: {done / (1024**2):.1f} / {total / (1024**2):.1f} MB ({100.0 * done / total:.0f}%)")
                else:
                    print(f"    {dst.name}: {done / (1024**2):.1f} MB")
                last_print = now
    if total and done != total:
        raise OSError(f"Incomplete download for {dst.name}: {done}/{total} bytes")
    _fs_op_with_retry(os.replace, str(tmp), str(dst), retries=8)


def _check_llama_version(exe: Path) -> str:
    res = subprocess.run(
        [str(exe), "--version"],
        capture_output=True,
        text=True,
        timeout=15,
        cwd=str(exe.parent),
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0,
    )
    out = (res.stdout + "\n" + res.stderr).strip()
    if res.returncode != 0:
        raise RuntimeError(
            f"llama-server.exe --version failed (rc={res.returncode:#x}; missing CUDA DLL?). Output: {out[:300]}"
        )
    first = next((ln.strip() for ln in out.splitlines() if ln.strip().lower().startswith("version:")), out)
    return first[:120]


GEMMA_PIN = ('google/gemma-4-26B-A4B-it-qat-q4_0-gguf', 'gemma-4-26B_q4_0-it.gguf')

LLAMA_TAG = "b12927"
LLAMA_COMMIT = "765002119"


def _llama_assets() -> list[dict[str, Any]]:
    if sys.platform not in ("win32", "linux"):
        raise RuntimeError("Pass --llama-server PATH for this platform.")
    if platform.machine().lower() not in ("amd64", "x86_64", "x64"):
        raise RuntimeError("Pass --llama-server PATH for this architecture.")
    url = f"https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/{LLAMA_TAG}"
    req = urllib.request.Request(url, headers={"User-Agent": "hamnawa-setup/1.0", "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(req, timeout=30) as response:
        release = json.load(response)
    assets = release["assets"]
    cuda_major = _detect_host_cuda_major()
    if sys.platform == "win32":
        binary, cudart = pick_llama_release_assets(assets, prefer_cuda_major=cuda_major)
    else:
        def cuda_version(asset):
            match = re.search(r"-cuda-(\d+)\.(\d+)-x64\.tar\.gz$", asset["name"])
            return tuple(map(int, match.groups())) if match else (0, 0)

        candidates = [a for a in assets if a["name"].startswith(f"llama-{LLAMA_TAG}-bin-ubuntu-cuda-")
                      and 0 < cuda_version(a)[0] <= cuda_major]
        binary = max(candidates, key=cuda_version, default=None)
        cudart = next((a for a in assets if binary and a["name"] == "cudart-" + binary["name"]), None)
    if not binary:
        raise RuntimeError(f"No compatible CUDA asset in {LLAMA_TAG}. Pass --llama-server PATH.")
    return [asset for asset in (cudart, binary) if asset]


def _install_llama(home: Path, assets: list[dict[str, Any]]) -> Path:
    directory = home / "cache" / "bin" / "llama-cpp"
    exe = directory / ("llama-server.exe" if sys.platform == "win32" else "llama-server")
    metadata = directory / "release_info.json"
    expected = [a["name"] for a in assets]
    if exe.is_file() and metadata.is_file():
        try:
            installed = json.loads(metadata.read_text(encoding="utf-8"))
            if installed.get("release_tag") == LLAMA_TAG and installed.get("assets") == expected:
                if LLAMA_COMMIT in _check_llama_version(exe):
                    return exe
        except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired):
            pass
    archives = []
    for asset in assets:
        path = directory / "_archives" / asset["name"]
        if not path.is_file() or path.stat().st_size != asset["size"]:
            _download_url_to(asset["browser_download_url"], path)
        if path.stat().st_size != asset["size"]:
            raise OSError(f"Unexpected archive size for {path.name}")
        archives.append(path)

    for path in archives:
        if path.suffix == ".zip":
            with zipfile.ZipFile(path) as archive:
                for member in archive.infolist():
                    target = directory / Path(member.filename).name
                    if not member.is_dir():
                        with archive.open(member) as source, target.open("wb") as output:
                            shutil.copyfileobj(source, output, 1024 * 1024)
        else:
            with tarfile.open(path, "r:gz") as archive:
                links = []
                for member in archive:
                    target = directory / Path(member.name).name
                    if member.issym() or member.islnk():
                        links.append((target, directory / Path(member.linkname).name))
                    elif member.isfile():
                        with archive.extractfile(member) as source, target.open("wb") as output:
                            shutil.copyfileobj(source, output, 1024 * 1024)
                        target.chmod(member.mode & 0o777)
                for target, source in links:
                    if source.is_file() and source != target and not target.exists():
                        target.symlink_to(source.name)
    version = _check_llama_version(exe)
    if LLAMA_COMMIT not in version:
        raise RuntimeError(f"Expected llama.cpp commit {LLAMA_COMMIT}, got {version}")
    _atomic_write_json(metadata, {"release_tag": LLAMA_TAG, "assets": expected, "version_output": version})
    return exe


def _hub_request(repo_id, action, /, *args, **kwargs):
    try:
        return action(*args, **kwargs)
    except Exception as exc:
        response = getattr(exc, "response", None)
        if getattr(response, "status_code", None) in (401, 403):
            raise RuntimeError(f"https://huggingface.co/{repo_id} — accept the licence, then run: hf auth login") from None
        raise


def _model_info(repo_id, api):
    info = _hub_request(repo_id, api.model_info, repo_id, files_metadata=True)
    return info.sha, {item.rfilename: item.size for item in info.siblings}


def setup(home: Path, *, dry_run: bool = False, llama_server: Path | None = None, gguf: Path | None = None) -> int:
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    for option, path in (("--llama-server", llama_server), ("--gguf", gguf)):
        if path is not None and not path.is_file():
            raise FileNotFoundError(f"{option}: {path}")
    assets = [] if llama_server else _llama_assets()
    if llama_server:
        print(f"llama.cpp: {llama_server} ({llama_server.stat().st_size} bytes, local override)")
    for asset in assets:
        print(f"ggml-org/llama.cpp {LLAMA_TAG}: {asset['name']} ({asset['size']} bytes)")
    api = HfApi()
    gemma_id, gemma_name, gemma_revision = None, None, None
    if gguf:
        print(f"Gemma GGUF: {gguf} ({gguf.stat().st_size} bytes, local override)")
    else:
        gemma_id, gemma_name = GEMMA_PIN
        gemma_revision, gemma_files = _model_info(gemma_id, api)
        if gemma_name not in gemma_files:
            raise FileNotFoundError(f"{gemma_id}: {gemma_name}")
        print(f"{gemma_id}: {gemma_name} ({gemma_files[gemma_name]} bytes)")
    prefetch_repos = (DEFAULT_EARS, DEFAULT_MOUTH, "eustlb/higgs-audio-v2-tokenizer")
    for repo_id in prefetch_repos:
        _, model_files = _model_info(repo_id, api)
        for name, size in sorted(model_files.items()):
            print(f"{repo_id}: {name} ({size} bytes)")
    if dry_run:
        return 0

    binary = llama_server or _install_llama(home, assets)
    brains = home / "checkpoints" / "gguf_brains"
    model_path = gguf or Path(_hub_request(gemma_id, hf_hub_download, repo_id=gemma_id, filename=gemma_name,
                                           revision=gemma_revision, local_dir=brains / DEFAULT_BRAIN))
    cache = home / "cache" / "huggingface" / "hub"
    for repo_id in prefetch_repos:
        _hub_request(repo_id, snapshot_download, repo_id=repo_id, revision="main", cache_dir=cache)
    manifest = brains / "manifest.json"
    contents = json.loads(manifest.read_text(encoding="utf-8")) if manifest.is_file() else {}
    contents.update(updated_at=datetime.now().isoformat(timespec="seconds"), server_exe=str(binary))
    contents.setdefault("models", {})[DEFAULT_BRAIN] = {
        "key": DEFAULT_BRAIN, "display_name": "Gemma 4 26B-A4B IT (MoE, 4-bit)",
        "repo_id": gemma_id, "filename": model_path.name, "local_path": str(model_path.resolve()),
        "size_gb": round(model_path.stat().st_size / 1024**3, 2),
        "downloaded_at": contents["updated_at"],
    }
    _atomic_write_json(manifest, contents)
    return 0
