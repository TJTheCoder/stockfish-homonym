"""Cooperative GPU job admission and utilization sharing for Stockfish RL runs.

The scheduler starts at most one managed job per GPU. A managed job is paused
when utilization on that GPU rises above the configured ceiling (80% by
default) and resumes after utilization falls to the lower hysteresis threshold
(50%).
It is stopped cleanly if another workload leaves too little free VRAM.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import shlex
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class GPU:
    index: str
    uuid: str
    memory_total_mib: int
    memory_used_mib: int
    utilization_pct: int

    @property
    def memory_free_mib(self) -> int:
        return max(0, self.memory_total_mib - self.memory_used_mib)


@dataclass
class RunningJob:
    job_id: str
    process: subprocess.Popen
    gpu_index: str
    log_path: Path
    log_handle: Any
    max_gpu_utilization_pct: int
    min_free_memory_mib: int
    paused: bool = False
    stop_deadline: float | None = None
    stop_requested: bool = False
    telemetry_failure_deadline: float | None = None
    high_utilization_since: float | None = None
    gpu_lock_handle: Any = None


def query_gpus() -> list[GPU]:
    """Read GPU status from nvidia-smi; raise when the driver is unavailable."""
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.total,memory.used,utilization.gpu",
         "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True, timeout=5,
    )
    rows = []
    for line in result.stdout.splitlines():
        fields = [part.strip() for part in line.split(",")]
        if len(fields) != 5 or any(value in {"N/A", "[Not Supported]"} for value in fields):
            continue
        rows.append(GPU(fields[0], fields[1], int(fields[2]), int(fields[3]), int(fields[4])))
    if not rows:
        raise RuntimeError("nvidia-smi returned no usable GPUs")
    return rows


def query_compute_pids(gpu_uuid: str) -> set[int]:
    """Return PIDs with a CUDA context on a physical GPU."""
    result = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True, timeout=5,
    )
    pids: set[int] = set()
    for line in result.stdout.splitlines():
        fields = [part.strip() for part in line.split(",")]
        if len(fields) == 2 and fields[0] == gpu_uuid and fields[1].isdigit():
            pids.add(int(fields[1]))
    return pids


def _load_jobs(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text())
    jobs = payload.get("jobs") if isinstance(payload, dict) else payload
    if not isinstance(jobs, list):
        raise ValueError("Job file must be a JSON list or an object with a 'jobs' list")
    clean, seen = [], set()
    for i, raw in enumerate(jobs):
        if not isinstance(raw, dict):
            raise ValueError(f"Job {i} must be an object")
        job_id = str(raw.get("id", f"job-{i + 1}"))
        command = raw.get("command")
        if isinstance(command, str):
            command = shlex.split(command)
        if not isinstance(command, list) or not command or not all(isinstance(x, str) for x in command):
            raise ValueError(f"Job {job_id!r} needs a non-empty command array")
        if job_id in seen:
            raise ValueError(f"Duplicate job id: {job_id}")
        seen.add(job_id)
        item = dict(raw, id=job_id, command=command)
        item["min_free_memory_gib"] = float(item.get("min_free_memory_gib", 6.0))
        item["max_gpu_utilization_pct"] = int(item.get("max_gpu_utilization_pct", 80))
        clean.append(item)
    return clean


def _acquire_gpu_reservation(gpu_index: str, lock_dir: Path | None = None):
    """Reserve one physical GPU across queue processes owned by this user.

    The child inherits the lock descriptor, so a scheduler crash cannot make
    the GPU appear free while its managed training process is still running.
    """
    if lock_dir is None:
        user_id = os.getuid() if hasattr(os, "getuid") else os.environ.get("USERNAME", "unknown")
        lock_dir = Path(tempfile.gettempdir()) / f"stockfish-gpu-queue-{user_id}"
    lock_dir = Path(lock_dir)
    lock_dir.mkdir(parents=True, exist_ok=True)
    handle = (lock_dir / f"gpu-{gpu_index}.lock").open("a+")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    return handle


def _start_job(job: dict[str, Any], gpu: GPU, log_dir: Path, memory_fraction: float,
               gpu_lock_handle: Any = None) -> RunningJob:
    job_id = job["id"]
    log_path = log_dir / f"{job_id}.log"
    log_handle = log_path.open("ab", buffering=0)
    env = os.environ.copy()
    env.update({str(k): str(v) for k, v in job.get("env", {}).items()})
    env["CUDA_VISIBLE_DEVICES"] = gpu.index
    env["STOCKFISH_GPU_MEMORY_FRACTION"] = str(memory_fraction)
    env["STOCKFISH_SCHEDULER_JOB_ID"] = job_id
    cwd = Path(job.get("cwd", ".")).expanduser().resolve()
    command = job["command"]
    try:
        process = subprocess.Popen(
            command, cwd=cwd, env=env, stdout=log_handle, stderr=subprocess.STDOUT,
            start_new_session=True,
            pass_fds=(() if gpu_lock_handle is None else (gpu_lock_handle.fileno(),)),
        )
    except BaseException:
        log_handle.close()
        raise
    print(f"START {job_id} gpu={gpu.index} pid={process.pid} log={log_path}", flush=True)
    return RunningJob(
        job_id, process, gpu.index, log_path, log_handle,
        int(job["max_gpu_utilization_pct"]), int(job["min_free_memory_gib"] * 1024),
        gpu_lock_handle=gpu_lock_handle,
    )


def _release_gpu_reservation(entry: RunningJob) -> None:
    if entry.gpu_lock_handle is not None:
        entry.gpu_lock_handle.close()
        entry.gpu_lock_handle = None


def _stop_managed(running: dict[str, RunningJob], grace_seconds: float = 30.0) -> None:
    for entry in running.values():
        if entry.process.poll() is None:
            try:
                os.killpg(entry.process.pid, signal.SIGCONT)
                os.killpg(entry.process.pid, signal.SIGINT)
            except ProcessLookupError:
                pass
    deadline = time.monotonic() + grace_seconds
    for entry in running.values():
        remaining = max(0.0, deadline - time.monotonic())
        try:
            entry.process.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(entry.process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    for entry in running.values():
        entry.log_handle.close()
        _release_gpu_reservation(entry)


def _handle_missing_telemetry(
    entry: RunningJob,
    *,
    now: float,
    failure_grace_seconds: float,
    stop_grace_seconds: float,
) -> None:
    """Pause an unmonitored job and stop it if GPU status stays unavailable.

    SIGSTOP yields compute but does not release allocated VRAM. The grace
    period therefore ends with a clean interrupt so an unmanaged workload can
    reclaim the device even when ``nvidia-smi`` cannot report its memory.
    """
    if entry.stop_requested:
        return
    if not entry.paused:
        try:
            os.killpg(entry.process.pid, signal.SIGSTOP)
        except ProcessLookupError:
            return
        entry.paused = True
        print(f"PAUSE {entry.job_id} gpu={entry.gpu_index} reason=GPU telemetry unavailable",
              flush=True)
    if entry.telemetry_failure_deadline is None:
        entry.telemetry_failure_deadline = now + failure_grace_seconds
        return
    if now < entry.telemetry_failure_deadline:
        return
    try:
        os.killpg(entry.process.pid, signal.SIGCONT)
        os.killpg(entry.process.pid, signal.SIGINT)
    except ProcessLookupError:
        pass
    entry.paused = False
    entry.stop_requested = True
    entry.stop_deadline = now + stop_grace_seconds
    entry.telemetry_failure_deadline = None
    print(
        f"STOP {entry.job_id} gpu={entry.gpu_index} reason=GPU telemetry unavailable "
        f"for {failure_grace_seconds:g}s",
        flush=True,
    )


def _utilization_over_limit_long_enough(
    entry: RunningJob,
    *,
    utilization_pct: int,
    limit_pct: int,
    now: float,
    grace_seconds: float,
) -> bool:
    """Filter brief total-utilization spikes before pausing a managed job."""
    if utilization_pct <= limit_pct:
        entry.high_utilization_since = None
        return False
    if entry.high_utilization_since is None:
        entry.high_utilization_since = now
    return now - entry.high_utilization_since >= grace_seconds


def run_queue(args: argparse.Namespace) -> int:
    jobs = _load_jobs(Path(args.jobs))
    if not jobs:
        print("No jobs in queue.")
        return 0
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    queued = list(jobs)
    running: dict[str, RunningJob] = {}
    failures = 0
    try:
        while queued or running:
            for job_id, entry in list(running.items()):
                code = entry.process.poll()
                if code is not None:
                    entry.log_handle.close()
                    _release_gpu_reservation(entry)
                    del running[job_id]
                    print(f"DONE {job_id} exit={code}", flush=True)
                    failures += int(code != 0)
                    continue
                if entry.stop_requested and entry.stop_deadline is not None \
                        and time.monotonic() >= entry.stop_deadline:
                    try:
                        os.killpg(entry.process.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    entry.stop_deadline = None

            try:
                gpus = query_gpus()
                gpu_error = None
            except (OSError, subprocess.SubprocessError, RuntimeError) as exc:
                gpus, gpu_error = [], str(exc)

            occupied_by_scheduler = {entry.gpu_index for entry in running.values()}
            if gpu_error:
                print(f"WAIT no GPU telemetry: {gpu_error}", flush=True)
                now = time.monotonic()
                for entry in running.values():
                    _handle_missing_telemetry(
                        entry, now=now,
                        failure_grace_seconds=args.telemetry_failure_grace_seconds,
                        stop_grace_seconds=args.memory_stop_grace_seconds,
                    )
            else:
                by_index = {gpu.index: gpu for gpu in gpus}
                for entry in running.values():
                    if entry.stop_requested:
                        continue
                    gpu = by_index.get(entry.gpu_index)
                    if gpu is None:
                        _handle_missing_telemetry(
                            entry, now=time.monotonic(),
                            failure_grace_seconds=args.telemetry_failure_grace_seconds,
                            stop_grace_seconds=args.memory_stop_grace_seconds,
                        )
                        continue
                    entry.telemetry_failure_deadline = None
                    utilization_limit = min(args.max_gpu_utilization_pct,
                                            entry.max_gpu_utilization_pct)
                    if gpu.memory_free_mib < entry.min_free_memory_mib:
                        # A paused process still owns VRAM. Stop it cleanly
                        # when another workload leaves too little headroom.
                        try:
                            os.killpg(entry.process.pid, signal.SIGCONT)
                            os.killpg(entry.process.pid, signal.SIGINT)
                        except ProcessLookupError:
                            pass
                        entry.paused = False
                        entry.stop_requested = True
                        entry.stop_deadline = time.monotonic() + args.memory_stop_grace_seconds
                        print(
                            f"STOP {entry.job_id} gpu={gpu.index} reason=free_memory_"
                            f"{gpu.memory_free_mib}MiB_below_{entry.min_free_memory_mib}MiB",
                            flush=True,
                        )
                        continue
                    if not entry.paused and _utilization_over_limit_long_enough(
                        entry, utilization_pct=gpu.utilization_pct,
                        limit_pct=utilization_limit, now=time.monotonic(),
                        grace_seconds=args.utilization_stop_grace_seconds,
                    ):
                        os.killpg(entry.process.pid, signal.SIGSTOP)
                        entry.paused = True
                        entry.high_utilization_since = None
                        print(
                            f"PAUSE {entry.job_id} gpu={gpu.index} utilization={gpu.utilization_pct}% "
                            f"limit={utilization_limit}% "
                            f"sustained_for={args.utilization_stop_grace_seconds:g}s",
                            flush=True,
                        )
                    elif entry.paused and gpu.utilization_pct <= args.resume_gpu_utilization_pct:
                        os.killpg(entry.process.pid, signal.SIGCONT)
                        entry.paused = False
                        entry.high_utilization_since = None
                        print(
                            f"RESUME {entry.job_id} gpu={gpu.index} utilization={gpu.utilization_pct}%",
                            flush=True,
                        )

                for job in list(queued):
                    if len(running) >= args.max_managed_jobs:
                        break
                    requested = str(job.get("gpu", "any"))
                    candidates = [g for g in gpus if requested in ("any", str(g.index))]
                    candidates = [
                        g for g in candidates
                        if g.index not in occupied_by_scheduler
                        and g.utilization_pct <= min(args.max_gpu_utilization_pct,
                                                     job["max_gpu_utilization_pct"])
                        and g.memory_free_mib >= job["min_free_memory_gib"] * 1024
                    ]
                    if not candidates:
                        continue
                    candidates.sort(key=lambda item: item.memory_free_mib, reverse=True)
                    for gpu in candidates:
                        lock_handle = _acquire_gpu_reservation(
                            gpu.index, getattr(args, "gpu_lock_dir", None),
                        )
                        if lock_handle is None:
                            continue
                        try:
                            entry = _start_job(
                                job, gpu, log_dir, args.memory_fraction,
                                gpu_lock_handle=lock_handle,
                            )
                        except Exception:
                            lock_handle.close()
                            raise
                        running[job["id"]] = entry
                        occupied_by_scheduler.add(gpu.index)
                        queued.remove(job)
                        break

            if queued or running:
                time.sleep(args.poll_seconds)
    except KeyboardInterrupt:
        print("Stopping managed jobs after interrupt.", flush=True)
        _stop_managed(running, grace_seconds=args.shutdown_grace_seconds)
        return 130
    return 1 if failures else 0


def configure_torch_gpu_budget() -> None:
    """Apply the queue's per-process PyTorch memory cap in a training process."""
    value = os.environ.get("STOCKFISH_GPU_MEMORY_FRACTION")
    if value is None:
        return
    fraction = float(value)
    if not 0.05 <= fraction <= 1.0:
        raise ValueError("STOCKFISH_GPU_MEMORY_FRACTION must be between 0.05 and 1.0")
    import torch

    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(fraction, device=0)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jobs", help="JSON queue: [{id, command, cwd?, env?, gpu?, min_free_memory_gib?}]")
    parser.add_argument("--log-dir", default="results/gpu_job_logs")
    parser.add_argument("--poll-seconds", type=float, default=1.0)
    parser.add_argument("--max-gpu-utilization-pct", type=int, default=80)
    parser.add_argument("--resume-gpu-utilization-pct", type=int, default=50)
    parser.add_argument("--utilization-stop-grace-seconds", type=float, default=2.0,
                        help="Require utilization to stay above the cap this long before pausing a running job")
    parser.add_argument("--max-managed-jobs", type=int, default=2,
                        help="Maximum number of this queue's jobs to run at once")
    parser.add_argument("--gpu-lock-dir", type=Path, default=None,
                        help="Shared filesystem directory for same-user reservations across queue invocations")
    parser.add_argument("--memory-fraction", type=float, default=0.25,
                        help="PyTorch per-process VRAM fraction passed to managed jobs")
    parser.add_argument("--memory-stop-grace-seconds", type=float, default=10.0,
                        help="Grace period before terminating a job after VRAM headroom gets too low")
    parser.add_argument("--telemetry-failure-grace-seconds", type=float, default=30.0,
                        help="Pause jobs and stop them if GPU telemetry stays unavailable")
    parser.add_argument("--shutdown-grace-seconds", type=float, default=30.0)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.poll_seconds <= 0:
        parser.error("--poll-seconds must be positive")
    if not 0.05 <= args.memory_fraction <= 1.0:
        parser.error("--memory-fraction must be between 0.05 and 1.0")
    if not 0 <= args.resume_gpu_utilization_pct < args.max_gpu_utilization_pct <= 100:
        parser.error("utilization thresholds must satisfy 0 <= resume < max <= 100")
    if args.utilization_stop_grace_seconds < 0:
        parser.error("--utilization-stop-grace-seconds must be non-negative")
    if args.max_managed_jobs < 1:
        parser.error("--max-managed-jobs must be at least 1")
    if args.memory_stop_grace_seconds < 0:
        parser.error("--memory-stop-grace-seconds must be non-negative")
    if args.telemetry_failure_grace_seconds < 0:
        parser.error("--telemetry-failure-grace-seconds must be non-negative")
    sys.exit(run_queue(args))


if __name__ == "__main__":
    main()
