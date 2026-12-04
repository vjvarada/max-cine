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

- `capture.py`: multichannel WASAPI loopback (PyAudioWPatch) of a chosen endpoint. `endpoint_match` is a name substring (config `audio.output.endpoint_name_contains`), falling back to the default render device; `list_loopback_devices()` lists them. Reopens and rebuilds the analyzer when the endpoint's format or the followed default changes. Captures only: never plays, never changes the Windows default device. Atmos via Windows Spatial Sound arrives as the endpoint's mixed channels.
- `layout.py`: 1, 2, 6 (5.1: FL FR FC LFE BL BR) and 8 (7.1: ... SL SR) channels, from the device channel mask when known, else guessed from the count (logged). Other counts raise `ValueError`.
- `analyzer.py`: `AudioAnalyzer` makes `AudioFeatures` at 100 Hz and calls `on_update` callbacks. `audio_delay_ms` reads `audio.delay_ms` (default 0; TV lag is measured in MC-1.3). `set_format` (or a channel-count change in `feed`) rebuilds the state. Sample rates must be a multiple of 100 Hz; 22.05 kHz raises a clear `ValueError`. Onset downmix: front channels 1.0, surrounds 0.7, LFE left out; `bass_onset` is the LFE channel's onset.
- `delay.py`: ring-buffer `DelayLine`. `beat.py`: numpy spectral-flux tempo tracker with a circular-mean phase estimate and a PLL-style anchor (no madmom, so no BeatNet). `loudness.py`: streaming momentary and short-term LUFS, BS.1770-4 K-weighting in numpy (FFT overlap-save FIR of the two biquads, no scipy or pyloudnorm); weights L R C 1.0, surrounds 1.41, LFE excluded. No integrated (gated) loudness yet.
- `features.py`: `AudioFeatures`, `Tag`, `Tagger` protocol, `NullTagger`.
- Probe: `tools/audio_probe.py` (`--list`, `--endpoint`, `--cpu`). Tests: `tests/test_audio.py`.

Follow-ups, not built:

- Per-process loopback (`AUDIOCLIENT_PROCESS_LOOPBACK`, Windows 10 build 20348+): PyAudioWPatch does not expose it; needs a COM binding. App id comes from `maxcine.context.now_playing`.
- EfficientAT tags (1 Hz): needs PyTorch; arrives with the GPU runtime (MC-3.2). Plug in through `AudioAnalyzer(tagger=...)`.
- Publishing on the bus: arrives with MC-3.2. Until then use `on_update`.
- Beat accuracy is measured on click tracks only; real music is not yet scored.
