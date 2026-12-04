# maxcine/audio

Parent: [root AGENTS.md](../../AGENTS.md). Plan: [docs/project-plan.md](../../docs/project-plan.md).

## Owns

- Audio analysis on the CPU: beat, loudness, audio event classes.
- Audio signals as plain data for `render`.

## Must not

- Drive a strobe or any flash from the beat. No beat-synced strobes.
- Touch the video pipeline directly.
- Import another `maxcine` module's internals. Use that module's public names from its `__init__.py`.
- Add a dependency or model whose licence is AGPL, plain GPL or non-commercial (see `LICENSES-POLICY.md`).

## Status

Built (MC-2.2):

- `capture.py`: system loopback of the default render device (PyAudioWPatch). Captures only, never plays.
- `analyzer.py`: `AudioAnalyzer` makes `AudioFeatures` at 100 Hz and calls `on_update` callbacks. `audio_delay_ms` reads `audio.delay_ms` (default 0; TV lag is measured in MC-1.3).
- `delay.py`: ring-buffer `DelayLine`. `beat.py`: numpy spectral-flux tempo and phase tracker (no madmom, so no BeatNet). `loudness.py`: streaming momentary and short-term LUFS (pyloudnorm filters).
- `features.py`: `AudioFeatures`, `Tag`, `Tagger` protocol, `NullTagger`.
- Probe: `tools/audio_probe.py`. Tests: `tests/test_audio.py`.

Follow-ups, not built:

- Per-process loopback (`AUDIOCLIENT_PROCESS_LOOPBACK`, Windows 10 build 20348+): PyAudioWPatch does not expose it; needs a COM binding. App id comes from `maxcine.context.now_playing`.
- EfficientAT tags (1 Hz): needs PyTorch; arrives with the GPU runtime (MC-3.2). Plug in through `AudioAnalyzer(tagger=...)`.
- Publishing on the bus: arrives with MC-3.2. Until then use `on_update`.
- Beat accuracy is measured on click tracks only; real music is not yet scored.
