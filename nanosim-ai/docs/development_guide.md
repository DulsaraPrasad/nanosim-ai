# Development guide
- Cycle: inspect → plan → implement → execute → test → verify → document → commit.
- `pytest -q` runs everything (~2 s). Slow tests are marked `slow` (`pytest -m "not slow"` skips them).
- Never commit `storage/` outputs. Copy small reference artifacts into `examples/` when they document a result.
- Scientific tolerances must cite their basis (reference precision, physical estimate or a documented project criterion).
- Pinned versions: `requirements.lock.txt`.
