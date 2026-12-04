# maxcine/perception/cuts

Parent: [perception AGENTS.md](../AGENTS.md). Plan: [docs/project-plan.md](../../../docs/project-plan.md).

## Owns

- Shot-cut detection on the `small` frame (144x256x3 uint8 sRGB, `perf_counter_ns` timestamps): `is_cut`, `shot_id`, `shot_start_ns`.
- `CutDetector`, a streaming detector with no look-ahead, for Live mode. `on_cut` callbacks publish each cut; the bus is MC-3.2.

## Must not

- Classify shot scale (MC-3.6).
- Look ahead in `CutDetector`. Only `TransNetV2Detector` (Prepared mode) may.
- Import another `maxcine` module's internals, or `CaptureFrame` (take a plain ndarray).
- Add a dependency whose licence is AGPL, plain GPL or non-commercial (see `LICENSES-POLICY.md`).

## Status

MC-2.4 built: `CutDetector` (numpy only). `TransNetV2Detector` is a stub that raises: it needs torch or onnxruntime plus weights, deferred.
Validated only on the synthetic clip `tools/synth_cuts.py`. Real-clip validation happens at the Rung 2 demo.
Delay: a hard cut flags on its first frame. Two cases flag later: a cut with a brightness jump of 30 levels or more is held one frame to rule out a flash, and a gradual blend flags once it has progressed (about 0.2 to 0.4 s in).
Limit: below luma std 8 a frame counts as black; a very dark real scene would be scored as a fade.
Synthetic 10-minute results (`uv run python tools/synth_cuts.py --seed 1 7 11`; seed 1 was used for tuning): F1 0.878 / 0.875 / 0.908 with the matching rule in the tool's docstring. Under a strict rule (gradual only inside its span) F1 is 0.73 to 0.75. Weak spots: fast pan with a moving bright object (gradual false positives) and cross-fades, which can flag late.
