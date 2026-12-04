# maxcine/render/layers/light_events

Parent: [maxcine/render/layers/AGENTS.md](../AGENTS.md). Slice MC-2.6.

## Owns

- `LightEventsLayer`: explosion, lightning and fire flicker (events.py), each a smooth swell, drawn by one shader; `render_cpu` is the NumPy twin.
- `TvFlashAnalyser` (flash.py): WCAG 2.3.1 style flash count on `CaptureFrame.small` (whole frame and four quadrants, 10% linear luminance swing, more than 3 flashes per second). Output `damping` 0..1. `wall_damping(damping, dim=0.3)` gives the wall gain; use it to feed MC-1.4 or the renderer intensity later.
- `CutCrossfade` (crossfade.py): weight from the old look to the new over 0.3-0.6 s, keyed on `shot_id` change.
- `clips.py`: synthetic clips for tests and `tools/light_events_preview.py`.

## Inputs

Beyond `tv_quad_wall` and `render_size`: `capture_frame`, `audio_features` (new: latest `AudioFeatures`) and `cut_state` (new: latest `CutState`). All may be absent.

## Rules

- Output is display-encoded, alpha 0 (added light: never darkens the glow).
- No beat-synced pulses: `bpm` and `beat_phase` are never read. A regular kick inhibits explosions.
- Every event attacks over >= 100 ms (10-90%) and decays over >= 330 ms. One start per type per 1.5 s. No starts while damping > 0.5.
- No intensity policy (MC-2.7), no moving high-contrast stripes.

## Integration point for the cross-fade

Other layers: `w = xf.update(inputs.get("cut_state"), dt)`, then `look = xf.mix(new_look)`. Not wired into the glow layers here.

## Status

Built (MC-2.6). `light_events_layer(config)` builds the layer from the full config. GL parity with the CPU twin and 1080p GPU cost (RTX 4000 Ada: p95 0.04 ms, 300 frames) measured. Not registered in `layers/__init__.py` or `wall_light_layers()`: deferred to the owner of those files. Schema block `layers.light_events` (enabled, intensity 0.3) added.
