"""Background memory sampler for GPU VRAM (nvidia-smi) and CPU RSS (/proc or ps)."""

import argparse
from dataclasses import dataclass
from pathlib import Path
import shutil
import subprocess
import threading
import time


@dataclass(frozen=True)
class MemorySnapshot:
    """Summary of memory samples collected during a benchmark run."""

    source: str
    peak_mb: float
    baseline_mb: float
    mean_mb: float
    sample_count: int


def has_nvidia_smi() -> bool:
    """Return True if nvidia-smi is installed and responds cleanly."""
    if shutil.which("nvidia-smi") is None:
        return False
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", "0"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        return result.returncode == 0 and bool(result.stdout.strip())
    except OSError:
        return False


def sample_gpu_memory_mb(gpu_index: int = 0) -> float:
    """Query total used GPU VRAM (MiB) via nvidia-smi for the specified GPU index."""
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=memory.used",
            "--format=csv,noheader,nounits",
            "-i",
            str(gpu_index),
        ],
        capture_output=True,
        text=True,
        timeout=5.0,
        check=True,
    )
    first_line = result.stdout.strip().splitlines()[0].strip()
    return float(first_line)


def sample_process_rss_mb(pid: int) -> float:
    """Read resident set size (MiB) for a target PID from /proc/<pid>/status or ps."""
    status_path = Path(f"/proc/{pid}/status")
    if status_path.exists():
        for line in status_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                parts = line.split()
                rss_kb = float(parts[1])
                return rss_kb / 1024.0

    result = subprocess.run(
        ["ps", "-o", "rss=", "-p", str(pid)],
        capture_output=True,
        text=True,
        timeout=5.0,
        check=True,
    )
    output = result.stdout.strip()
    if not output:
        raise ProcessLookupError(f"No running process found for PID {pid}")
    rss_kb = float(output.splitlines()[0].strip())
    return rss_kb / 1024.0


def resolve_mem_mode(mode: str) -> str:
    """Resolve 'auto' to 'gpu' if nvidia-smi works, else 'cpu'."""
    cleaned = mode.strip().lower()
    if cleaned not in {"auto", "gpu", "cpu"}:
        raise ValueError(f"Unsupported memory mode '{mode}'. Expected auto, gpu, or cpu.")
    if cleaned == "auto":
        return "gpu" if has_nvidia_smi() else "cpu"
    return cleaned


class MemorySampler:
    """Context manager that polls GPU VRAM or server-process RSS in a background thread."""

    def __init__(
        self,
        mode: str = "auto",
        gpu_index: int = 0,
        pid: int | None = None,
        interval_s: float = 0.2,
    ) -> None:
        self.mode = resolve_mem_mode(mode)
        self.gpu_index = gpu_index
        self.pid = pid
        self.interval_s = interval_s

        if self.mode == "cpu" and self.pid is None:
            raise ValueError(
                "pid is required when sampling CPU RSS so we measure the serving process, "
                "not the benchmark client."
            )

        self.source = "nvidia-smi" if self.mode == "gpu" else f"rss(pid={self.pid})"
        self._samples: list[float] = []
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def _take_sample(self) -> float:
        if self.mode == "gpu":
            return sample_gpu_memory_mb(self.gpu_index)
        assert self.pid is not None
        return sample_process_rss_mb(self.pid)

    def _poll_loop(self) -> None:
        while not self._stop_event.wait(self.interval_s):
            try:
                value = self._take_sample()
            except Exception:  # noqa: BLE001
                continue
            with self._lock:
                self._samples.append(value)

    def __enter__(self) -> "MemorySampler":
        initial = self._take_sample()
        with self._lock:
            self._samples = [initial]
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        try:
            final = self._take_sample()
            with self._lock:
                self._samples.append(final)
        except Exception:  # noqa: BLE001
            pass

    @property
    def samples_mb(self) -> list[float]:
        """Return a copy of all recorded memory samples in MiB."""
        with self._lock:
            return list(self._samples)

    def snapshot(self) -> MemorySnapshot:
        """Compute peak, baseline, and mean memory (MiB) from recorded samples."""
        samples = self.samples_mb
        if not samples:
            raise RuntimeError("No memory samples recorded.")
        return MemorySnapshot(
            source=self.source,
            peak_mb=round(max(samples), 2),
            baseline_mb=round(samples[0], 2),
            mean_mb=round(sum(samples) / len(samples), 2),
            sample_count=len(samples),
        )


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for standalone memory sampling checks."""
    parser = argparse.ArgumentParser(description="Sample GPU VRAM or process CPU RSS.")
    parser.add_argument("--mode", default="auto", choices=["auto", "gpu", "cpu"])
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--pid", type=int, default=None, help="Target server PID (required for cpu).")
    parser.add_argument("--interval", type=float, default=0.2, help="Polling interval in seconds.")
    parser.add_argument("--duration", type=float, default=3.0, help="Seconds to sample.")
    return parser.parse_args()


def main() -> None:
    """Standalone CLI check for MemorySampler."""
    args = parse_args()
    with MemorySampler(
        mode=args.mode,
        gpu_index=args.gpu_index,
        pid=args.pid,
        interval_s=args.interval,
    ) as sampler:
        time.sleep(args.duration)
    snap = sampler.snapshot()
    print(
        f"source={snap.source} samples={snap.sample_count} "
        f"baseline_mb={snap.baseline_mb} mean_mb={snap.mean_mb} peak_mb={snap.peak_mb}"
    )


if __name__ == "__main__":
    main()
