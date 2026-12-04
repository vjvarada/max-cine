# Max Cine: project plan

Date: 2026-12-04. Research: [docs/research/2026-12-prior-art.md](research/2026-12-prior-art.md).

> **Superseded by the Metorite board (2026-12-04).** The approved plan lives on the board: [MC-PLAN](https://app.metorite.com/projects?task=f7e1bc25-a1d9-42aa-80a0-94f97c840449), with epics MC-E1 to MC-E6 and slices MC-1.x to MC-3.x.
>
> At approval the ladder was reshaped:
> - Rung 0 was folded into Rung 1.
> - Calibration moved to Rung 4.
> - Captions moved to Rung 5.
> - Only rungs 1–3 were cut into slices.
>
> This file is the original draft, kept for its briefs and reasoning.
Metorite: Hathi Labs, project "Max Cine Projector" (`aaad65cf-46a0-4613-a86e-ecac80ea35d3`).

## The goal

A laptop drives a TV and a projector. The TV plays the film. The projector paints the wall around the TV, and never the TV itself, with light, motion and environments that respond to what is playing and stay in sync with it. At its best this is a home version of Cosm's Shared Reality *Harry Potter*: the film stays the hero, and the world around it extends past the frame at the right moments.

## Architecture in one page

**Two modes**

| | Live mode | Prepared mode |
|---|---|---|
| Source | Anything on the TV output (YouTube, browser, apps), captured by screen capture | A local film file, played by our own player |
| Sync | The projector is delayed to match the TV's lag | One clock drives both outputs, frame-locked |
| Extension | Light, motion, procedural environments, a generated backdrop per shot (live, low resolution) | All of those, plus the film's own pixels stitched across pans, and generated canvases made ahead of time |
| Limits | DRM services capture black; fidelity is lower | Needs the file; processing takes hours |

**Layers on the wall**, from cheapest:
1. Light: glow, colour, light events.
2. Edge and motion: the frame's edge extended outward and moved with the film's motion.
3. The film's own pixels, from neighbouring frames of the same shot (Prepared mode only).
4. A generated extension: low resolution, upscaled and blurred, warped with the camera's motion.
5. A procedural environment: rain, embers, fog, stars and so on.

**Render pipeline**, on the NVIDIA GPU in one Python process:
1. Layers are composited.
2. The intensity policy is applied.
3. The TV mask and feathering are applied.
4. The geometry warp from the room profile is applied.
5. The **flash-safety limiter** runs last.
6. The frame goes to the projector.

**Design rules from the research**
- **The film is the hero.** Extend fully on wide shots, pans and action. Fall back to light only on close-ups and dialogue. Intensity is a user setting.
- **Motion matters more than detail.** A low-resolution periphery is enough. Generate at 512–768 px and upscale with blur. Resolution falls off with distance from the TV.
- **Calibrate once per setup.** One camera at the seat, Gray codes, and TV corner markers produce a saved room profile. Re-run it only when the projector or TV moves.
- **Sort effects by sync class.** Colour washes can be smoothed over 100–150 ms. Anything crossing the bezel, or tied to cuts, must be frame-accurate.
- **Licences.** Use no AGPL or non-commercial dependency unless it is on a reviewed exceptions list.

## Hardware constraint that shapes Rung 1

**The laptop has one HDMI port.** Dell lists it as 2.0a on integrated-only configurations and 2.1 on configurations with a discrete GPU, where the NVIDIA GPU drives it ([Dell](https://www.dell.com/en-nz/shop/laptop-notebook-computers/precision-7680-workstation/spd/precision-16-7680-laptop)). That NVIDIA wiring is unverified on this unit. The other video outputs are USB-C: two Thunderbolt 4 ports and one USB-C 3.2 Gen 2 port with DisplayPort.

In the current hybrid mode, the BenQ on USB-C is driven by **Intel** (`dxdiag`, 2026-12-04). So in hybrid mode only one external display can be on the NVIDIA GPU. Putting the TV and the projector both on the NVIDIA GPU therefore needs the **BIOS Discrete graphics mode**. The fallback is cross-GPU capture with Windows.Graphics.Capture, which adds a copy and some latency. R1.1 confirms this with the real TV and projector.

## Decisions taken in this plan (correct them if wrong)

| Decision | Adopted | Why |
|---|---|---|
| JEV (a "System 1" model for quick decisions) | Dropped for now | SigLIP 2 zero-shot labels plus the R4.5 policy rules make the quick decisions: which environment, how strong, extend or not. If the rules fail R4.5's 80% check, try an option-scoring model there. The same trick works on Apache-licensed Qwen3.5; the small Jev model is reported to have a research-only licence. V-JEPA is not used either. |
| Personal project or product | Product-safe licences | Keeps the option to ship open. |
| GPU wiring | BIOS Discrete mode, with the TV and projector both on the NVIDIA GPU | One HDMI port; the USB-C outputs are on Intel in hybrid mode. |
| Rendering | Custom Python (moderngl); TouchDesigner only for prototypes | One process, no copies, the safety limiter in our own code, no 1280 px cap. |
| YouTube in Prepared mode | Not by default; local files only | YouTube's terms forbid downloading. |
| Generation resolution | 512–768 px, upscaled and blurred | Peripheral vision is low-resolution, and it is faster. |

## Open questions for the member

1. TV model, and projector model: lumens, throw ratio, resolution, game-mode lag, HDCP version.
2. Camera for calibration: a webcam, or a phone through DroidCam or Camo?
3. Is switching the BIOS to Discrete graphics mode acceptable? It costs battery life, and it is effectively required to put both displays on the NVIDIA GPU.
4. Is this a personal build or a future product? That sets the licence policy.

## The ladder

Rung 0 is safety work. It has no demo task, and it goes first. Each later rung ends with a demo task that a person watches. "Later" work has no rung tag. Estimates are rough. Every brief states what it builds, what it does not build, its checks and its risk. Risk is described in words; no risk level is set here.

---

### Rung 0: Safety guards (epic `R0`)

**Outcome.** Every frame the projector shows passes a photosensitivity limiter, and no AGPL or non-commercial dependency enters the build without review.

**Acceptance**
1. The limiter is the last render stage, and no layer can bypass it.
2. A test clip with 10 Hz full-field flashes comes out with no more than 3 flashes in any 1 s window, by our own analyser and by EA IRIS.
3. Saturated-red transitions are blocked in the test suite.
4. CI fails when a dependency or model licence is AGPL or non-commercial and not on the exceptions list.

**Out of scope:** formal certification (Harding FPA) and legal review.

#### R0.1 · Flash-safety limiter
- **Blocked by:** none. **Est.:** 240 min.
- **Builds:**
  - A GLSL limiter stage and a NumPy reference model, in `maxcine/safety/`.
  - It works per grid cell, about 16×9 cells, tracking relative luminance and red saturation.
  - It refuses an opposing transition within 334 ms of the last one, limits how fast brightness can change, and blocks transitions to or from saturated red.
  - An input lets it damp the output when the TV content flashes.
- **Does not build:** wiring into the renderer (R1.3), or the analyser that reads the TV content (R3.5).
- **Checks:**
  - Unit tests on synthetic sequences: 10 Hz flash, red flash, slow fade (must pass through unchanged).
  - The GLSL output matches the NumPy reference within 1/255.
  - The output of a 10 Hz test clip, run through EA IRIS, shows no failures.
- **Risk:** over-damping makes legitimate effects feel sluggish. Grid-cell flashes may slip past a whole-frame metric.

#### R0.2 · Licence guard
- **Blocked by:** none. **Est.:** 120 min.
- **Builds:**
  - `LICENSES-POLICY.md`: allowed licences, banned licences, and the exceptions process.
  - `models.yaml`: a registry of model weights with their licences.
  - A CI script that runs pip-licenses together with the registry and fails on AGPL or non-commercial entries outside the exceptions list.
- **Does not build:** a legal opinion, or an audit of system libraries.
- **Checks:**
  - CI fails on a test branch that adds an AGPL package.
  - CI fails on a model entry marked CC BY-NC.
  - CI passes on the clean tree.
- **Risk:** model licences live on model cards, not in package metadata, so the registry must be kept by hand.

---

### Rung 1: Live glow MVP (epic `R1`)

**Outcome.** With any video full-screen on the TV, the projector shows a dim, blurred, synced extension of the picture on the wall, and no projected light falls on the TV.

**Acceptance**
1. The port-to-GPU map for the TV and the projector is recorded in hybrid and in Discrete mode, and the final wiring is chosen.
2. The lag of the TV (per picture mode) and of the projector (game mode on and off) is measured and written down.
3. The capture matrix (YouTube, local file, Netflix or Prime, hardware acceleration on and off, HDR) is recorded.
4. The glow renders at 60 fps or more, and the measured capture-to-light delay is compensated by the delay buffer.
5. The manual 4-corner mask keeps visible light off the TV in a dark room.

**Out of scope:** camera calibration (Rung 2) and scene understanding.

#### R1.0 · Repo skeleton and architecture record
- **Blocked by:** none. **Est.:** 120 min.
- **Builds:**
  - A Python 3.12 package `maxcine` with modules `capture`, `render`, `calib`, `perception`, `gen`, `player` and `safety`.
  - pyproject/uv, ruff, pytest and a CI workflow.
  - The config schema and the room-profile schema, as versioned JSON.
  - `docs/adr/001-architecture.md`: two modes, one process, one GPU, limiter last.
  - It adopts the R0.1 and R0.2 code when present.
- **Does not build:** any feature.
- **Checks:**
  - `uv run pytest` passes, and `ruff check` is clean.
  - CI runs green on the branch.
  - The schemas validate an example file.
- **Risk:** low. Schemas may churn as Rung 2 lands, so version them.

#### R1.1 · Hardware topology audit (needs a person)
- **Blocked by:** R1.0. **Est.:** 120 min.
- **Builds:**
  - `tools/display_audit.py`: lists each output's EDID name, connector type and adapter through the Windows display-configuration API, and matches them to DXGI adapters, ignoring the Parsec virtual adapter.
  - The member connects the TV to HDMI and the projector to USB-C, and the audit runs in hybrid mode.
  - The member switches the BIOS to Discrete mode, and the audit runs again.
  - Record the refresh rates.
  - `docs/hardware.md`: TV and projector models, the port map in both modes, and the chosen wiring.
- **Does not build:** any change to drivers or system settings beyond what the member chooses to do.
- **Checks:**
  - The audit output names the TV and the projector with their GPUs in both modes.
  - In the chosen mode, both are on the NVIDIA GPU, or the fallback is recorded with the reason.
- **Risk:** if Discrete mode is refused or misbehaves, the TV and projector end up on different GPUs. Capture then falls back to Windows.Graphics.Capture, with an extra copy and some latency.

#### R1.2 · Latency measurement kit
- **Blocked by:** R1.1. **Est.:** 180 min.
- **Builds:**
  - `tools/latency_probe.py`: shows a large frame counter and a white flash box on both outputs at the same instant.
  - A written procedure for filming both displays with a phone at 240 fps and reading the frame offset.
  - Measurements: TV lag per picture mode (game, standard, cinema), and projector lag with game mode on and off.
  - The results go into `docs/hardware.md`.
- **Does not build:** a photodiode rig.
- **Checks:**
  - Three repeated runs per mode agree within 1 frame.
  - The table in `docs/hardware.md` is complete.
- **Risk:** the phone's slow-motion timing may be unreliable. Cross-check one mode with a second phone or a known-lag display.

#### R1.3 · Projector renderer core
- **Blocked by:** R1.0, R1.1, R0.1. **Est.:** 240 min.
- **Builds:**
  - A moderngl full-screen window on the projector output chosen by R1.1, with vsync.
  - The pipeline: layer stack, intensity, mask, warp, then the R0.1 limiter last, then present.
  - A frame-time overlay.
  - An optional Spout sender of the final frame, for debugging.
- **Does not build:** any content layer (R1.7), or calibration (R1.6).
- **Checks:**
  - A test pattern renders at the projector's refresh rate with 0 dropped frames over 10 minutes.
  - A test confirms the limiter is the last stage.
  - Frame time p99 is under 8 ms with an empty layer stack.
- **Risk:** in hybrid mode, the window lands on the wrong GPU. Fullscreen and vsync behaviour differs between GPUs.

#### R1.4 · TV capture module
- **Blocked by:** R1.1. **Est.:** 240 min.
- **Builds:**
  - DXGI Desktop Duplication on a D3D11 device created on the TV's adapter.
  - A GPU-side downscale to an analysis texture of about 256×144, shared with the renderer.
  - A timestamp on each frame, and handling of HDR frames (16-bit float), with an 8-bit fallback.
  - Windows.Graphics.Capture as the fallback, with cursor and border off.
- **Does not build:** audio capture, or any analysis of frame content.
- **Checks:**
  - Captures the TV at its refresh rate for 10 minutes without a leak (stable VRAM and RAM).
  - Each capture delay from present to available is logged; report p50 and p99.
  - The fallback path works when forced.
- **Risk:** Desktop Duplication fails across GPUs, and DRM content returns black frames.

#### R1.5 · Capture and DRM test matrix
- **Blocked by:** R1.4. **Est.:** 120 min.
- **Builds:**
  - A recorded matrix: YouTube (browser, full-screen), a local file in mpv, Netflix and Prime (browser hardware acceleration on and off), an HDR source, and a full-screen exclusive game.
  - For each: picture captured or black, frame rate, and any HDCP effect on the TV caused by the projector.
  - The results go into `docs/capture-matrix.md`.
- **Does not build:** any DRM workaround. HDCP strippers are excluded.
- **Checks:** every cell of the matrix is filled with evidence (a screenshot or log).
- **Risk:** the services' terms; this slice only records behaviour and adds no workaround.

#### R1.6 · Manual calibration v0
- **Blocked by:** R1.3. **Est.:** 180 min.
- **Builds:**
  - An on-projector editor: drag the 4 TV corners and the 4 corners of the usable wall area.
  - A corner-pin warp, saved to the room profile.
  - A TV mask with a small dilation and a feather, and a dimming ramp near the TV edge to hide the projector's leaked black level.
- **Does not build:** camera-based calibration (Rung 2).
- **Checks:**
  - In a dark room, with a white field projected, no visible light falls on the TV screen.
  - The profile saves and reloads identically.
- **Risk:** the projector's black level glows over the TV even when masked. Measure it, and note whether a higher-contrast projector is needed.

#### R1.7 · Glow and edge-extension layers
- **Blocked by:** R1.3, R1.4. **Est.:** 240 min.
- **Builds:**
  - A glow layer from sampled edge colours.
  - An edge-extension layer: a mirrored border strip, blurred, extended outward.
  - Smoothing over time, configurable from 0 to 150 ms, and a global intensity.
- **Does not build:** motion-driven effects (R3.5).
- **Checks:**
  - At 60 fps or more on the projector with capture running.
  - A cut test clip shows no hard flash on the wall (it passes R0.1).
  - Intensity 0 gives black.
- **Risk:** the border-mirroring trick looks wrong on letterboxed content. Detect black bars and sample inside them.

#### R1.8 · Sync delay buffer
- **Blocked by:** R1.2, R1.7. **Est.:** 120 min.
- **Builds:**
  - A ring buffer that delays projector frames by N frames.
  - Presets per TV picture mode, taken from R1.2.
  - Hotkeys to adjust it live, saved to the config.
- **Does not build:** automatic lag detection.
- **Checks:** with the R1.2 probe, the TV and wall flashes line up within 1 frame in the chosen TV mode.
- **Risk:** if the TV's lag is smaller than capture plus render plus projector lag, sync is impossible in that mode. Document which TV modes work.

#### R1.D · Demo, Rung 1
- **Blocked by:** R1.5, R1.6, R1.8. **Est.:** 60 min.
- **Builds:** a recorded demo of a YouTube video on the TV with the glow on the wall, plus the latency figures and the capture matrix.
- **Does not build:** new features.
- **Checks:** the member watches the demo and accepts it.
- **Risk:** none beyond the slices it depends on.

---

### Rung 2: One-camera room calibration (epic `R2`)

**Outcome.** One camera at the seat calibrates the projector, the TV mask and the room model in under 2 minutes, and saves a room profile that loads at start.

**Acceptance**
1. The Gray-code scan decodes at least 95% of the projector pixels that land on the wall.
2. The TV mask from the corner markers matches the TV edge within 2 projector pixels.
3. The room profile holds the projector-camera map, the TV quad, the wall plane, the depth map, the surface segments and the gain map.
4. Check mode shows a grid and the TV outline, and a corner nudge fixes small drift without a rescan.
5. Calibration runs end to end in under 2 minutes.

**Out of scope:** live recalibration during playback, and viewer head tracking.

#### R2.1 · Gray-code scan
- **Blocked by:** R1.3, R1.6. **Est.:** 240 min.
- **Builds:**
  - Projection and capture of the OpenCV `structured_light` GrayCodePattern, with the camera's exposure and white balance locked.
  - Decoding to a dense projector-to-camera map, stored in the room profile.
  - Works with a webcam or a phone (DroidCam or Camo).
- **Does not build:** projector intrinsic calibration or 3D triangulation (optional, in R2.3).
- **Checks:**
  - At least 95% of the wall pixels decode in a dark room.
  - A projected checkerboard reprojects into the camera within 1 px.
- **Risk:** auto-exposure on phones. Ambient light lowers decode rates, so the scan needs a dark room.

#### R2.2 · TV localisation with markers
- **Blocked by:** R2.1. **Est.:** 180 min.
- **Builds:**
  - ArUco markers shown in the TV's four corners on the TV output.
  - Detection in the camera, mapped through R2.1 into projector space.
  - A TV mask with dilation and feather that replaces the manual mask; the manual mask stays as a fallback.
- **Does not build:** support for curved TVs.
- **Checks:**
  - Mask edge within 2 projector pixels of the TV edge, checked with photos.
  - Repeated runs agree within 1 px.
- **Risk:** reflections on a glossy TV can confuse marker detection. Turn the projector off while the markers show.

#### R2.3 · Room geometry
- **Blocked by:** R2.1. **Est.:** 240 min.
- **Builds:**
  - A RANSAC fit of the wall plane.
  - Depth Anything V2-Small relative depth on the camera image.
  - Surface segmentation into wall, furniture and floor.
  - Optionally, triangulation for true 3D using procam-calibration.
  - All of it stored in the room profile.
- **Does not build:** any effect that uses the geometry (R4.4).
- **Checks:**
  - The wall-plane residual is under 1 cm on a flat wall (measured against a tape measure).
  - The segmentation labels a test shelf as furniture.
- **Risk:** relative depth is wrong in scale, and edges blur. Never use it for the TV border.

#### R2.4 · Wall colour and black-level compensation
- **Blocked by:** R2.1. **Est.:** 180 min.
- **Builds:**
  - A per-pixel gain map from projected white and grey captures, with clamping.
  - An estimate of the projector's leaked black level near the TV, fed into the dimming ramp from R1.6.
- **Does not build:** learned compensation (CompenNet++ is non-commercial).
- **Checks:**
  - A projected uniform grey reads within ±10% across the wall in the camera after compensation, where the projector's range allows.
- **Risk:** projector brightness limits how much compensation is possible on dark or coloured walls.

#### R2.5 · Check mode and drift nudge
- **Blocked by:** R2.2. **Est.:** 120 min.
- **Builds:**
  - A 5-second overlay of a grid and the TV outline.
  - A 4-corner nudge that adjusts the warp without a rescan, saved to the profile.
- **Does not build:** automatic drift detection.
- **Checks:** after a deliberate 1 cm bump of the projector, a nudge restores the mask within 2 px.
- **Risk:** low.

#### R2.D · Demo, Rung 2
- **Blocked by:** R2.2, R2.3, R2.4, R2.5. **Est.:** 60 min.
- **Builds:** a cold-start calibration timed under 2 minutes, then the Rung 1 glow running on the new profile, with photos of the mask edge.
- **Does not build:** new features.
- **Checks:** the member watches the demo and accepts it.
- **Risk:** none beyond the slices it depends on.

---

### Rung 3: Content-aware motion and light (epic `R3`)

**Outcome.** The wall reacts to the film's motion, cuts and sound, within the sync class each effect needs, and the control panel shows what is playing.

**Acceptance**
1. The peripheral motion layer pans with the camera in at least 9 of 10 test pan clips.
2. Shot cuts trigger transitions within 1 frame after delay compensation.
3. Audio features are delayed to match the TV and drive light without strobes, and pass R0.1.
4. The now-playing title and app are shown from the Windows media session API (SMTC).
5. The intensity slider scales every layer, from 0 to 100%.

**Out of scope:** object-level understanding (Rung 4).

#### R3.1 · Now-playing context
- **Blocked by:** R1.0. **Est.:** 180 min.
- **Builds:**
  - An SMTC reader for the app, title and position, extrapolating the position between updates.
  - An optional browser extension that reports the YouTube video ID.
  - Metadata from yt-dlp's JSON output or the YouTube Data API.
  - All of it published on the scene-state bus.
- **Does not build:** downloading any video.
- **Checks:**
  - The title appears within 1 s of starting YouTube playback.
  - The extrapolated position stays within 0.5 s of the true position over 5 minutes.
- **Risk:** SMTC gives no URL. Browser updates may break the extension.

#### R3.2 · Audio analysis
- **Blocked by:** R1.0, R1.2. **Est.:** 240 min.
- **Builds:**
  - Per-process WASAPI loopback of the playing app (PyAudioWPatch), delayed by the TV's lag.
  - Beat, onset and loudness: BeatNet, librosa, pyloudnorm.
  - EfficientAT audio tags at 1 Hz.
- **Does not build:** the effects that use these features (R3.5).
- **Checks:**
  - The beat phase on a 120 BPM click track is within 20 ms.
  - Loudness matches a reference meter within 1 LU.
  - The CPU cost is under 1 core.
- **Risk:** protected content may block loopback. Audio leads the TV picture, so the delay must be right.

#### R3.3 · Motion analysis
- **Blocked by:** R1.4. **Est.:** 240 min.
- **Builds:**
  - Optical flow on the analysis frames: the NVIDIA Optical Flow SDK, with NeuFlow v2 as the fallback.
  - A robust global camera-motion fit (pan, tilt, zoom, roll), with confidence.
  - A coarse peripheral flow field.
- **Does not build:** object tracking (R4.2).
- **Checks:**
  - The pan direction is correct on at least 9 of 10 labelled pan clips.
  - It runs at 30 Hz or more within 3 ms of GPU time per frame.
- **Risk:** the NVIDIA SDK's licence terms. Large moving objects get mistaken for camera motion.

#### R3.4 · Shot cuts
- **Blocked by:** R1.4. **Est.:** 120 min.
- **Builds:**
  - Cut detection with TransNetV2, or PySceneDetect as the fallback.
  - A cut flag and a shot id on the scene-state bus.
- **Does not build:** shot-scale classification (R4.5).
- **Checks:**
  - F1 of at least 0.85 on a labelled 10-minute clip.
  - The flag arrives within 1 frame of the cut, measured after delay compensation.
- **Risk:** TransNetV2 normally looks ahead several frames. In live mode that look-ahead must fit inside the TV-lag budget.

#### R3.5 · Motion-graphics library v1
- **Blocked by:** R3.2, R3.3, R3.4, R1.7. **Est.:** 480 min.
- **Builds:**
  - An IllumiRoom-style coherent motion grid.
  - Particles carried by the camera motion.
  - Light events (lightning, fire flicker, explosion) from audio and brightness.
  - Cross-fades on cuts.
  - The TV-content flash analyser that feeds R0.1.
- **Does not build:** setting-specific environments (R4.4).
- **Checks:**
  - Every effect passes R0.1 on the test clips.
  - Each effect stays within 2 ms of GPU time per frame.
  - A tester confirms on 3 clips that the grid moves with the camera.
- **Risk:** effects distract from the film. Keep defaults dim (IllumiRoom findings).

#### R3.6 · Intensity policy v1
- **Blocked by:** R3.5. **Est.:** 180 min.
- **Builds:**
  - Rules from motion, cuts and loudness to layer intensities ("film is the hero").
  - A user intensity slider from 0 to 100% that scales every layer.
- **Does not build:** setting or shot-scale rules (R4.5).
- **Checks:**
  - Intensity 0 gives black.
  - Each policy rule has a unit test.
  - The dialogue clip stays dim, and the action clip rises.
- **Risk:** the rules feel arbitrary. Tune them with the member.

#### R3.D · Demo, Rung 3
- **Blocked by:** R3.1, R3.6. **Est.:** 60 min.
- **Builds:** a demo on three clips (pan-heavy action, dialogue, music), with the now-playing panel shown.
- **Does not build:** new features.
- **Checks:** the member watches the demo and accepts it.
- **Risk:** none beyond the slices it depends on.

---

### Rung 4: Scene understanding and procedural environments (epic `R4`)

**Outcome.** Live mode recognises the setting and mood of each shot, and wraps the TV in a matching procedural environment cross-faded at cuts. Perception uses no more than 7 GB of VRAM.

**Acceptance**
1. Benchmarks for every candidate model are recorded on this laptop: fps, VRAM, and mains versus battery power.
2. The perception service publishes the scene state at its stated rates with total VRAM at or under 7 GB.
3. The setting classifier picks the right environment class on at least 80% of a labelled 50-shot test set.
4. Environments change only at cuts or after a hold time, with no flicker inside a shot.
5. Close-ups fall back to light only.

**Out of scope:** generated imagery (Rung 5), V-JEPA, and JEV-style decision models.

#### R4.1 · Model benchmark on this laptop
- **Blocked by:** R1.0. **Est.:** 300 min.
- **Builds:**
  - Fps, latency and VRAM for each candidate:
    - RF-DETR-S
    - Depth Anything V2-S
    - SigLIP 2 B/16 and PE-Core
    - TransNetV2
    - Qwen3.5-0.8B/2B or SmolVLM2
    - StreamDiffusion sd-turbo at 512²
    - FLUX.2 klein 4B and SDXL-Lightning with ControlNet-Union at 512 and 768 px
  - TensorRT compared with ONNX Runtime, and mains compared with battery power.
  - The results go into `docs/benchmarks.md`, with a recommended set.
- **Does not build:** the services themselves.
- **Checks:**
  - Every row has fps, p99 latency, peak VRAM and GPU power.
  - Every model's licence is entered in `models.yaml`.
- **Risk:** thermal throttling under sustained load changes the numbers. Run 10-minute soaks.

#### R4.2 · Perception service
- **Blocked by:** R4.1, R1.4, R3.4. **Est.:** 480 min.
- **Builds:**
  - One process with CUDA stream priorities.
  - Detection plus ByteTrack at 30 Hz, depth at 10–15 Hz, SigLIP setting and mood at 2 Hz and on each cut.
  - A scene-state bus that the renderer reads.
- **Does not build:** captions (R4.3).
- **Checks:**
  - Each rate holds for 30 minutes.
  - Peak VRAM is 7 GB or less, measured.
  - The renderer keeps 60 fps while the service runs.
- **Risk:** VRAM fragmentation and contention between streams.

#### R4.3 · Captions
- **Blocked by:** R4.2. **Est.:** 180 min.
- **Builds:**
  - A small vision-language model at 0.2–0.5 Hz and on each cut, at low priority.
  - Turns the caption into setting and mood tags.
- **Does not build:** prompt building (R5.2).
- **Checks:**
  - A caption arrives within 3 s of a cut.
  - No renderer frame drops while it runs.
  - The tags agree with SigLIP on at least 70% of test shots.
- **Risk:** captions slow down under load, and the model can invent things that are not in the shot.

#### R4.4 · Procedural environment library
- **Blocked by:** R1.3, R3.5. **Est.:** 480 min.
- **Builds:**
  - GPU shaders for rain, snow, embers, fog, stars, underwater caustics, leaves, sparks and dust.
  - Shared parameters: density, wind (from camera motion) and colour (from the palette).
  - Snow and similar effects land on surfaces when a room profile is present.
- **Does not build:** choosing which environment to show (R4.5).
- **Checks:**
  - Each environment stays within 2 ms of GPU time per frame.
  - Each passes R0.1.
  - A gallery video of all environments.
- **Risk:** environments look generic. Keep them dim and soft.

#### R4.5 · Scene policy engine
- **Blocked by:** R4.2, R4.4, R3.6. **Est.:** 300 min.
- **Builds:**
  - A mapping from the scene state to an environment and an intensity.
  - Shot scale from person-box size, with close-ups dropping to light only.
  - Hold times and changes only at cuts.
  - Optionally, a tracked "hero object" that escapes the bezel.
- **Does not build:** generated backdrops (Rung 5), or an option-scoring decision model (JEV-style). Add one only if the rules fail the 80% check.
- **Checks:**
  - At least 80% correct environment class on a labelled 50-shot set.
  - No change inside a shot on the test clips.
- **Risk:** misclassification shows the wrong world. The fallback is the neutral glow.

#### R4.D · Demo, Rung 4
- **Blocked by:** R4.3, R4.5. **Est.:** 60 min.
- **Builds:** a 5-scene montage (forest, city at night, ocean, space, interior with fire) with matching environments on the wall.
- **Does not build:** new features.
- **Checks:** the member watches the demo and accepts it.
- **Risk:** none beyond the slices it depends on.

---

### Rung 5: Generated backdrops per shot, live (epic `R5`)

**Outcome.** At each new shot, a low-resolution generated backdrop that matches the scene fades in around the TV within seconds and moves with the camera.

**Acceptance**
1. Generation runs at 768 px or less and is upscaled and blurred on the GPU. Resolution falls off with distance from the TV.
2. The median time from a cut to the backdrop showing is 5 s or less (target 2 s) with perception running.
3. Total VRAM for perception, generation and the renderer is 11 GB or less, with no out-of-memory error in a 2-hour soak.
4. The backdrop moves with the estimated camera motion, cross-fades at cuts, and holds the previous backdrop until the new one is ready.
5. The prompt is built from the caption, the setting and a style preset, and the user can lock a style.

**Out of scope:** real-time video generation, which does not fit in 12 GB.

#### R5.1 · Generation service
- **Blocked by:** R4.1, R4.2. **Est.:** 480 min.
- **Builds:**
  - One keyframe outpaint per shot at 512–768 px, using the model R4.1 picked (FLUX.2 klein 4B, or SDXL-Lightning with ControlNet-Union).
  - The init image is a mirror-padded frame.
  - Queue the job and cancel it on a new cut.
  - VRAM shared with perception: the service yields to the 30 Hz work.
- **Does not build:** prompt building (R5.2) or compositing (R5.3).
- **Checks:**
  - Median generation time under 2 s at the chosen size, with perception running.
  - No out-of-memory error in a 2-hour soak.
  - Cancellation works within 100 ms.
- **Risk:** VRAM contention, and an outpainted seam visible near the TV.

#### R5.2 · Prompt builder and style presets
- **Blocked by:** R4.3. **Est.:** 180 min.
- **Builds:**
  - Caption, setting and mood become a prompt.
  - Presets such as painterly, photographic and abstract, with a style lock.
  - A negative prompt and safety filtering (no text, no faces at the edge of the frame).
- **Does not build:** model changes.
- **Checks:**
  - Prompts are deterministic for the same scene state.
  - A rated set of 20 shots, where the member scores how well the backdrop fits.
- **Risk:** the style varies too much between shots. Use a fixed seed and style anchors.

#### R5.3 · Backdrop compositor
- **Blocked by:** R5.1, R3.3. **Est.:** 300 min.
- **Builds:**
  - Upscale and blur, with resolution falling off with distance from the TV.
  - A blend into the live edge extension near the bezel.
  - A warp driven by the camera motion, plus depth parallax.
  - A cross-fade, and a hold of the previous backdrop until the new one is ready.
- **Does not build:** Prepared-mode canvases (R6.5).
- **Checks:**
  - No visible seam at the bezel on 10 test shots (member review).
  - The backdrop pans with the camera on the pan clips.
  - It costs 3 ms of GPU time per frame or less.
- **Risk:** parallax errors when depth is wrong.

#### R5.4 · Live texture experiment
- **Blocked by:** R4.1. **Est.:** 240 min.
- **Builds:**
  - A StreamDiffusion img2img painterly layer (sd-turbo at 512²).
  - Fps measured alongside perception, and a keep-or-drop recommendation.
- **Does not build:** production integration if it is dropped.
- **Checks:**
  - Fps and VRAM recorded with perception running.
  - The licence of sd-turbo is recorded in `models.yaml`.
- **Risk:** the sd-turbo licence (Stability), and flicker between frames.

#### R5.D · Demo, Rung 5
- **Blocked by:** R5.2, R5.3. **Est.:** 60 min.
- **Builds:** the Rung 4 montage with generated backdrops, with the time from cut to backdrop and the VRAM reported.
- **Does not build:** new features.
- **Checks:** the member watches the demo and accepts it.
- **Risk:** none beyond the slices it depends on.

---

### Rung 6: Prepared mode, the home Shared Reality (epic `R6`)

**Outcome.** A local film is analysed and its environment extensions are generated ahead of time. It then plays through our own player with the wall frame-locked to the TV.

**Acceptance**
1. The player renders the TV and the projector from one decode, with a measured TV-to-wall offset of 1 frame or less.
2. A 10-minute clip is fully processed in 8 hours or less on this laptop.
3. During pans, the wall shows the film's own pixels from earlier and later frames beyond the edge.
4. The extension track is tied to timecode and replays without reprocessing. Seeking works.
5. Overrides per shot (on or off, intensity, environment) can be edited, and playback respects them.

**Out of scope:** DRM services, and downloading from YouTube.

#### R6.1 · Player mode
- **Blocked by:** R1.1, R1.2, R1.3. **Est.:** 480 min.
- **Builds:**
  - The libmpv render API (LGPL build) draws the TV output in our process.
  - A frame-accurate clock drives the projector render, with lag compensation for each display.
  - Plays local files.
- **Does not build:** browser or streaming playback.
- **Checks:**
  - With the R1.2 probe, the TV-to-wall offset is 1 frame or less.
  - A 2-hour file plays without drift.
  - Seeking stays in sync.
- **Risk:** frame pacing on two outputs. The two outputs need the same refresh rate.

#### R6.2 · Offline analysis pipeline
- **Blocked by:** R3.3, R3.4, R4.2, R4.3. **Est.:** 300 min.
- **Builds:**
  - A batch job that produces the shots, the camera transform for each frame, the scene state of each shot, and captions.
  - The results are cached in a sidecar file.
- **Does not build:** generation (R6.4).
- **Checks:**
  - A 10-minute clip is analysed in 30 minutes or less.
  - The sidecar loads and validates against its schema.
- **Risk:** errors in the live models compound offline. Use the look-ahead (non-causal) variants where they exist.

#### R6.3 · Shot panoramas
- **Blocked by:** R6.2. **Est.:** 480 min.
- **Builds:**
  - Each shot's earlier and later frames, stitched into one wide canvas using the R6.2 transforms (temporal mosaicking).
  - Rejection of moving objects, and a coverage mask.
- **Does not build:** generative fill (R6.4).
- **Checks:** on 10 pan shots, the canvas extends past the frame, with no visible ghosting (member review).
- **Risk:** parallax in the scene breaks a simple homography model.

#### R6.4 · Generative completion
- **Blocked by:** R6.3, R5.1, R5.2. **Est.:** 300 min.
- **Builds:**
  - Outpainting of the regions of each canvas that R6.3 did not cover, at higher quality offline (more steps, up to 1024 px).
  - Depth computed for parallax.
- **Does not build:** video outpainting models.
- **Checks:**
  - A 10-minute clip completes overnight, together with R6.2 and R6.3, within 8 hours.
  - No visible seam between the stitched and the generated regions (member review).
- **Risk:** consistency between shots, so the same location looks different in different shots. Reuse canvases for shots of the same location.

#### R6.5 · Extension track and playback compositor
- **Blocked by:** R6.1, R6.4, R5.3. **Est.:** 300 min.
- **Builds:**
  - A timecoded track format: for each shot, the canvas, the transform for each frame and the environment tags.
  - A compositor that plays it with the player clock, with seeking.
- **Does not build:** editing (R6.6).
- **Checks:**
  - Replays without reprocessing.
  - After a seek, the wall matches the frame within 1 frame.
- **Risk:** the track's file size. Compress the canvases.

#### R6.6 · Authoring overrides
- **Blocked by:** R6.5. **Est.:** 240 min.
- **Builds:** a simple editor for each shot (on or off, intensity, environment), saved in the track.
- **Does not build:** a full editing timeline.
- **Checks:** an override changes playback at the right shot, and survives a reload.
- **Risk:** low.

#### R6.D · Demo, Rung 6
- **Blocked by:** R6.6. **Est.:** 60 min.
- **Builds:** a 10-minute film clip in Prepared mode, filmed from the seat.
- **Does not build:** new features.
- **Checks:** the member watches the demo and accepts it.
- **Risk:** none beyond the slices it depends on.

---

### Later: control app and polish (epic `L`, no rung tag)

**Outcome.** A non-technical person can start the system, calibrate, pick a mode and set the intensity without a terminal.

**Acceptance**
1. A tray app or a local web panel controls the mode, intensity, style and calibration.
2. Presets and room profiles can be saved and switched.
3. The system starts automatically when the TV and projector are connected, and recovers from a crash.

#### L.1 · Control panel
- **Blocked by:** R1.D. **Est.:** 300 min.
- **Builds:** a tray icon and a local web panel for mode, intensity, style and calibration.
- **Does not build:** remote access.
- **Checks:** every control changes the running system within 200 ms.
- **Risk:** low.

#### L.2 · Presets and profiles
- **Blocked by:** L.1. **Est.:** 180 min.
- **Builds:** named presets and room profiles that can be saved and switched.
- **Does not build:** cloud sync.
- **Checks:** a switch applies without a restart.
- **Risk:** low.

#### L.3 · Packaging and auto-start
- **Blocked by:** L.1. **Est.:** 240 min.
- **Builds:** an installer, auto-start when the displays are connected, and crash recovery.
- **Does not build:** auto-update.
- **Checks:** on a clean user account, plugging in both displays starts the system.
- **Risk:** the model files are large to install.

#### L.4 · Performance overlay and logs
- **Blocked by:** R1.3. **Est.:** 120 min.
- **Builds:** an on-wall overlay of GPU time, VRAM, temperature and dropped frames, plus rotating logs.
- **Does not build:** remote telemetry.
- **Checks:** the overlay toggles with a hotkey, and logs rotate at 50 MB.
- **Risk:** low.

---

## Critical path (est.)

The critical path runs through scene understanding, because Prepared mode waits on it. R1.1 is the first gate, and it needs a person. R0.1, R0.2, R1.0, R3.1 and R4.1 can start in parallel.

1. R1.0
2. R1.1
3. R1.4
4. R3.4
5. R4.2
6. R4.3
7. R6.2
8. R6.3
9. R6.4
10. R6.5
11. R6.6
12. R6.D

This is about 2,940 minutes (about 49 hours) of estimated work in sequence.

## Posting to Metorite (for the posting session)

1. **Start of session**, on **metorite-hathi** only:
   - Call `my_work`.
   - Call `whoami`: expect org `02cf1f16-10fe-4b99-8a22-7dfa7c2e5978`.
   - Call `read_playbook` with no topic, and compare its `kit_version` with 2.
   - Call `get_project` on `aaad65cf-46a0-4613-a86e-ecac80ea35d3`.
   - Call `list_tasks` on that project, to avoid duplicates.
2. **Learn the conventions before writing anything.** Read the `plan_slices` prompt and the playbook topics on planning and the ladder, to answer:
   - how a rung's demo task is marked (the `Demo` tag here is a guess);
   - whether the eight epics should sit under one goal, so `get_plan` sees blockers that cross epics.
   - Follow the live answer where it differs from this file.
3. **Put the plan itself on Metorite, not only the tasks.**
   - Post the overview as a project update: goal, architecture, decisions and the ladder summary.
   - Create a "Research: prior art and technical research (2026-12)" task whose description holds `docs/research/2026-12-prior-art.md`.
   - Until `docs/` is committed and pushed, set each epic's `spec_link` to that task, not to a local path.
4. **Create one epic for each rung:** `R0`–`R6` and `L`.
   - Title: "R1 · Live glow MVP", and so on.
   - Description: the outcome and the out-of-scope line.
   - `epic_contract`: the acceptance list, the outcome, the out-of-scope line and `spec_link`. **Do not set `risk_tier`.**
5. **Create each slice as a subtask of its epic.**
   - Title: "R1.4 · TV capture module", and so on.
   - Description: the full brief from this file.
   - Tags: `Rung N`, plus the demo marker from step 2.
   - `estimate_mins` from the brief.
   - `idempotency_key`: `maxcine-plan-v1-<id>`.
6. **Add the blocker links:** one `blocks` link for each "Blocked by" entry.
7. **Ask the member** the four open questions with `ask_on_task` on the R1 epic, naming the member. Each question states the choice and the advice.
8. **Check the plan:** call `get_plan` on each epic (or on the goal) and report any loop or gap. Do not repair the plan alone.
