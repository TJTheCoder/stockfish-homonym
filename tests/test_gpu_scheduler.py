import json
import sys
from types import SimpleNamespace

from stockfish_homonym.train import gpu_scheduler
from stockfish_homonym.train.gpu_scheduler import (
    RunningJob, _load_jobs, _utilization_over_limit_long_enough, build_parser,
    configure_torch_gpu_budget,
)


def test_gpu_scheduler_defaults_allow_two_jobs_with_eighty_percent_cap():
    args = build_parser().parse_args(["jobs.json"])
    assert args.max_gpu_utilization_pct == 80
    assert args.resume_gpu_utilization_pct == 50
    assert args.max_managed_jobs == 2
    assert args.telemetry_failure_grace_seconds == 30
    assert args.utilization_stop_grace_seconds == 2.0


def test_jobs_inherit_eighty_percent_cap_unless_overridden(tmp_path):
    path = tmp_path / "jobs.json"
    path.write_text(json.dumps([
        {"id": "default", "command": ["python", "train.py"]},
        {"id": "lower", "command": ["python", "train.py"],
         "max_gpu_utilization_pct": 65},
    ]))
    jobs = _load_jobs(path)
    assert [job["max_gpu_utilization_pct"] for job in jobs] == [80, 65]


def test_missing_telemetry_pauses_then_interrupts_job_to_release_vram(monkeypatch, tmp_path):
    signals = []
    monkeypatch.setattr(gpu_scheduler.os, "killpg", lambda pid, sig: signals.append((pid, sig)))
    entry = RunningJob(
        "training", SimpleNamespace(pid=4321), "0", tmp_path / "training.log", None,
        80, 6 * 1024,
    )

    gpu_scheduler._handle_missing_telemetry(
        entry, now=10.0, failure_grace_seconds=5.0, stop_grace_seconds=2.0,
    )
    assert entry.paused
    assert entry.telemetry_failure_deadline == 15.0
    assert signals == [(4321, gpu_scheduler.signal.SIGSTOP)]

    gpu_scheduler._handle_missing_telemetry(
        entry, now=14.9, failure_grace_seconds=5.0, stop_grace_seconds=2.0,
    )
    assert not entry.stop_requested

    gpu_scheduler._handle_missing_telemetry(
        entry, now=15.0, failure_grace_seconds=5.0, stop_grace_seconds=2.0,
    )
    assert not entry.paused
    assert entry.stop_requested
    assert entry.stop_deadline == 17.0
    assert signals == [
        (4321, gpu_scheduler.signal.SIGSTOP),
        (4321, gpu_scheduler.signal.SIGCONT),
        (4321, gpu_scheduler.signal.SIGINT),
    ]


def test_torch_gpu_budget_helper_applies_fraction_to_cuda_device(monkeypatch):
    applied = []
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            set_per_process_memory_fraction=lambda fraction, device: applied.append(
                (fraction, device)
            ),
        )
    )
    monkeypatch.setenv("STOCKFISH_GPU_MEMORY_FRACTION", "0.25")
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    configure_torch_gpu_budget()

    assert applied == [(0.25, 0)]


def test_utilization_pauses_only_after_sustained_pressure_and_resets_after_a_spike(tmp_path):
    entry = RunningJob(
        "training", SimpleNamespace(pid=4321), "0", tmp_path / "training.log", None,
        80, 6 * 1024,
    )

    assert not _utilization_over_limit_long_enough(
        entry, utilization_pct=90, limit_pct=80, now=10.0, grace_seconds=2.0,
    )
    assert entry.high_utilization_since == 10.0
    assert not _utilization_over_limit_long_enough(
        entry, utilization_pct=79, limit_pct=80, now=10.5, grace_seconds=2.0,
    )
    assert entry.high_utilization_since is None
    assert not _utilization_over_limit_long_enough(
        entry, utilization_pct=90, limit_pct=80, now=11.0, grace_seconds=2.0,
    )
    assert not _utilization_over_limit_long_enough(
        entry, utilization_pct=90, limit_pct=80, now=12.9, grace_seconds=2.0,
    )
    assert _utilization_over_limit_long_enough(
        entry, utilization_pct=90, limit_pct=80, now=13.0, grace_seconds=2.0,
    )
