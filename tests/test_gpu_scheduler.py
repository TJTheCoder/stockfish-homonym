import json

from stockfish_homonym.train.gpu_scheduler import _load_jobs, build_parser


def test_gpu_scheduler_defaults_allow_two_jobs_with_eighty_percent_cap():
    args = build_parser().parse_args(["jobs.json"])
    assert args.max_gpu_utilization_pct == 80
    assert args.resume_gpu_utilization_pct == 50
    assert args.max_managed_jobs == 2


def test_jobs_inherit_eighty_percent_cap_unless_overridden(tmp_path):
    path = tmp_path / "jobs.json"
    path.write_text(json.dumps([
        {"id": "default", "command": ["python", "train.py"]},
        {"id": "lower", "command": ["python", "train.py"],
         "max_gpu_utilization_pct": 65},
    ]))
    jobs = _load_jobs(path)
    assert [job["max_gpu_utilization_pct"] for job in jobs] == [80, 65]
