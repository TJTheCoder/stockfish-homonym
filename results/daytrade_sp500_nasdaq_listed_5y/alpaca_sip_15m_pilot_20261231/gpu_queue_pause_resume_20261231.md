# GPU queue pause/resume observation

On 2026-12-31, the pilot RL runs used the queue with an 80% utilization cap,
50% resume threshold, two-second stop grace, and a 40% per-process PyTorch
memory budget. Two independent queues shared GPUs 6 and 7; the queue limit was
two jobs per queue.

GPU 6 briefly reported sustained 82% utilization. Both queues paused their
GPU-6 process groups after the two-second grace and resumed them when telemetry
fell to 0%. The GPU-7 job continued. The training processes stayed alive across
the pause; they were not restarted and retained their checkpoints and replay
state. Later samples showed GPU 6 below the 80% cap.

This records the scheduler behavior during training. It does not identify which
workload caused the utilization spike; the queue responds to total device
utilization and free VRAM.
