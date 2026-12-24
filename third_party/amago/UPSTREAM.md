# Vendored AMAGO

This is the AMAGO 3.4.0 Python package from UT Austin RPL upstream commit
`54c25ab6da9371614c47352f569a56c0fe938d3b` (upstream `main`, verified
2026-12-24). Source files are kept local so this project installs and runs
without cloning the AMAGO repository. The upstream MIT license is in `LICENSE`.

Only the AMAGO package needed by Stockfish Homonym is vendored. Optional
benchmark environments and FlashAttention/Mamba extras are not needed by this
project. AMAGO's base dependencies are listed in the root `pyproject.toml`.
