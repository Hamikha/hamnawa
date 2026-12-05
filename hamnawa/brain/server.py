from __future__ import annotations

import http.client
import json
import re
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any
from hamnawa.paths import hamnawa_home


def find_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def default_llama_server_path(project_root: Path | None = None) -> Path:
    root = project_root or hamnawa_home()
    manifest = root / "checkpoints" / "gguf_brains" / "manifest.json"
    if manifest.is_file():
        override = json.loads(manifest.read_text(encoding="utf-8")).get("server_exe")
        if override:
            return Path(override)
    return root / "cache" / "bin" / "llama-cpp" / ("llama-server.exe" if sys.platform == "win32" else "llama-server")


def resolve_gguf_from_manifest(
    project_root: Path | None = None,
    brain_key: str = "gemma4_26b_a4b",
) -> Path:
    root = project_root or hamnawa_home()
    manifest_p = root / "checkpoints" / "gguf_brains" / "manifest.json"
    if not manifest_p.is_file():
        raise FileNotFoundError(
            f"GGUF manifest not found at {manifest_p}. Run 39b_setup_llama_brains.bat first."
        )
    data = json.loads(manifest_p.read_text(encoding="utf-8"))
    models = data.get("models") or {}
    entry = models.get(brain_key)
    if not isinstance(entry, dict) or not entry.get("local_path"):
        avail = sorted(k for k, v in models.items() if isinstance(v, dict) and v.get("local_path"))
        raise KeyError(
            f"Brain '{brain_key}' not found in {manifest_p} (available: {avail}). "
            f"Run: 39b_setup_llama_brains.bat --models {brain_key}"
        )
    gguf_p = Path(str(entry["local_path"]))
    if not gguf_p.is_file():

        fname = str(entry.get("filename") or gguf_p.name)
        rel_fallback = root / "checkpoints" / "gguf_brains" / brain_key / fname
        if rel_fallback.is_file():
            return rel_fallback.resolve()
        raise FileNotFoundError(
            f"GGUF file missing for '{brain_key}': {gguf_p} (also checked {rel_fallback}). "
            f"Run 39b_setup_llama_brains.bat --models {brain_key}"
        )
    return gguf_p.resolve()


def parse_gpu_offload_log(log_text: str) -> dict[str, Any]:
    offload_matches = re.findall(r"offloaded\s+(\d+)\s*/\s*(\d+)\s+layers\s+to\s+GPU", log_text, re.IGNORECASE)
    offloaded_layers = int(offload_matches[-1][0]) if offload_matches else 0
    total_layers = int(offload_matches[-1][1]) if offload_matches else 0
    full_gpu = bool(total_layers > 0 and offloaded_layers >= total_layers)
    has_cuda = bool(re.search(r"CUDA0|ggml_cuda_init", log_text, re.IGNORECASE))
    cpu_spill = bool(total_layers > 0 and offloaded_layers < total_layers)
    if full_gpu:
        offload_status = "FULL"
    elif cpu_spill:
        offload_status = "PARTIAL"
    else:
        offload_status = "UNKNOWN"

    kv_on_cuda = bool(
        re.search(r"CUDA0\s+(?:KV|recurrent|SWA)\s+buffer\s+size|kv_self.*CUDA0|CUDA0.*KV\s+buffer", log_text, re.IGNORECASE)
    )
    cpu_expert_override = bool(
        re.search(r"tensor\s+\S*(?:ffn_.*_exps|experts)\S*\s+.*buffer\s+type\s+CPU", log_text, re.IGNORECASE)
    )
    model_mib_m = re.findall(r"CUDA0\s+model\s+buffer\s+size\s*=\s*([0-9.]+)\s*MiB", log_text, re.IGNORECASE)
    cuda_model_mib = float(model_mib_m[-1]) if model_mib_m else 0.0
    return {
        "has_cuda_backend": has_cuda,
        "offloaded_layers": offloaded_layers,
        "total_layers": total_layers,
        "full_gpu_offload": full_gpu,
        "cpu_layer_spill": cpu_spill,
        "offload_status": offload_status,
        "kv_on_cuda": kv_on_cuda,
        "cpu_expert_override": cpu_expert_override,
        "cuda_model_mib": round(cuda_model_mib, 1),
    }


class LlamaServerProcess:

    def __init__(
        self,
        model_path: Path | str,
        server_exe: Path | str | None = None,
        host: str = "127.0.0.1",
        port: int | None = None,
        ctx_size: int = 4096,
        n_gpu_layers: int = 999,
        parallel_slots: int = 1,
        reasoning_budget: int = 0,
        log_verbosity: int = 4,
        log_path: Path | str | None = None,
        startup_timeout_sec: float = 120.0,
    ) -> None:
        self.model_path = Path(model_path).expanduser().resolve()
        self.server_exe = Path(server_exe).expanduser().resolve() if server_exe else default_llama_server_path()
        self.host = host
        self.port = int(port) if port is not None else find_free_port(host)
        self.ctx_size = int(ctx_size)
        self.n_gpu_layers = int(n_gpu_layers)
        self.parallel_slots = int(parallel_slots)
        self.reasoning_budget = int(reasoning_budget)
        self.log_verbosity = int(log_verbosity)
        self.log_path = Path(log_path).expanduser().resolve() if log_path else None
        self.startup_timeout_sec = float(startup_timeout_sec)
        self._proc: subprocess.Popen[Any] | None = None
        self._log_fh: Any = None
        self.offload_info: dict[str, Any] = {}

    def start(self) -> dict[str, Any]:
        if not self.server_exe.is_file():
            raise FileNotFoundError(
                f"llama-server.exe not found at {self.server_exe}. Run 39b_setup_llama_brains.bat first."
            )
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"GGUF model file not found at {self.model_path}. Run 39b_setup_llama_brains.bat first."
            )

        help_text = self._get_help_text()
        cmd = [
            str(self.server_exe),
            "-m", str(self.model_path),
            "--jinja",
            "-ngl", str(self.n_gpu_layers),
            "-c", str(self.ctx_size),
            "-np", str(self.parallel_slots),
            "--host", self.host,
            "--port", str(self.port),
            "--metrics",
        ]
        if self._has_cli_flag(help_text, "--reasoning-budget"):
            cmd.extend(["--reasoning-budget", str(self.reasoning_budget)])
        if self.log_verbosity >= 0:
            if self._has_cli_flag(help_text, "-lv"):
                cmd.extend(["-lv", str(self.log_verbosity)])
            elif self._has_cli_flag(help_text, "--log-verbosity"):
                cmd.extend(["--log-verbosity", str(self.log_verbosity)])

        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_fh = self.log_path.open("w", encoding="utf-8", errors="replace")
            stdout_dest = self._log_fh
            stderr_dest = subprocess.STDOUT
        else:
            stdout_dest = subprocess.DEVNULL
            stderr_dest = subprocess.DEVNULL

        self._proc = subprocess.Popen(
            cmd,
            stdout=stdout_dest,
            stderr=stderr_dest,
            cwd=str(self.server_exe.parent),
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0,
        )

        t_deadline = time.perf_counter() + self.startup_timeout_sec
        last_err = ""
        try:
            while time.perf_counter() < t_deadline:
                rc = self._proc.poll()
                if rc is not None:
                    self._flush_log()
                    tail = self._read_log_tail()
                    self.stop()
                    raise RuntimeError(
                        f"llama-server.exe exited early (code={rc}) for {self.model_path.name}.\nLog tail:\n{tail}"
                    )
                try:
                    conn = http.client.HTTPConnection(self.host, self.port, timeout=2.0)
                    try:
                        conn.request("GET", "/health")
                        resp = conn.getresponse()
                        body = resp.read().decode("utf-8", errors="replace")
                        if resp.status == 200 and '"ok"' in body.lower():
                            self._flush_log()
                            self.offload_info = parse_gpu_offload_log(self._read_log_full())
                            return self.offload_info
                    finally:
                        conn.close()
                except Exception as exc:
                    last_err = f"{type(exc).__name__}: {exc}"
                time.sleep(0.35)
        except BaseException:
            self.stop()
            raise

        self.stop()
        raise TimeoutError(
            f"llama-server.exe failed to pass /health within {self.startup_timeout_sec:.0f}s "
            f"(last error: {last_err})."
        )

    def _get_help_text(self) -> str:
        try:
            res = subprocess.run(
                [str(self.server_exe), "--help"],
                capture_output=True,
                text=True,
                timeout=10,
                cwd=str(self.server_exe.parent),
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0,
            )
            return (res.stdout or "") + "\n" + (res.stderr or "")
        except Exception:
            return ""

    @staticmethod
    def _has_cli_flag(help_text: str, flag: str) -> bool:
        return bool(re.search(r"(?:^|[\s,])" + re.escape(flag) + r"(?:[\s,=]|$)", help_text, re.MULTILINE))

    def _probe_flag(self, flag: str) -> bool:
        return self._has_cli_flag(self._get_help_text(), flag)

    def _flush_log(self) -> None:
        if self._log_fh is not None:
            try:
                self._log_fh.flush()
            except Exception:
                pass

    def _read_log_full(self) -> str:
        if self.log_path is not None and self.log_path.is_file():
            try:
                return self.log_path.read_text(encoding="utf-8", errors="replace")
            except Exception:
                return ""
        return ""

    def _read_log_tail(self, max_chars: int = 1200) -> str:
        txt = self._read_log_full()
        return txt[-max_chars:] if len(txt) > max_chars else txt

    def stop(self) -> None:
        try:
            if self._proc is not None:
                process = self._proc
                self._proc = None
                try:
                    process.terminate()
                    process.wait(timeout=8.0)
                except (Exception, KeyboardInterrupt):
                    try:
                        process.kill()
                        process.wait(timeout=3.0)
                    except (Exception, KeyboardInterrupt):
                        pass
        finally:
            if self._log_fh is not None:
                log_file = self._log_fh
                self._log_fh = None
                try:
                    log_file.close()
                except (Exception, KeyboardInterrupt):
                    pass

    def __enter__(self) -> LlamaServerProcess:
        self.start()
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.stop()
