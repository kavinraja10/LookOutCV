## TODO

- [x] Real tests for drift, rollup, retention, loggers
- [ ] CI on Linux (GitHub Actions)
- [ ] Repo cleanup
- [x] Timestamp column in all logs
- [ ] Frozen reference baseline (fit/save/load)
- [x] Append-only segment writer (crash-safe)
- [x] pyproject.toml; declare a Python version floor
- [ ] Detection-specific signals (box count, box size, per-class confidence)
- [ ] CLI: inspect, drift
- [ ] report.plot() (distribution + drift timeline)
- [ ] Local drift hook (callback / flag file), no network
- [ ] Real-dataset demo with injected weather/lighting shift
- [ ] On-device benchmark (Jetson/RPi) in README
- [ ] Embedding-based drift (optional extra, torch-free ONNX path)
- [ ] Segmentation support
