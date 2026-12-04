# Max Cine: prior art and technical research

Date: 2026-12-04. Status: research for planning. Nothing here has been built or benchmarked yet.

**Bottom line.** Microsoft Research's IllumiRoom (CHI 2013) is the blueprint for the room setup and the calibration. Cosm's "Shared Reality" films and Sphere's *Wizard of Oz* are the bar for the experience. Both are made offline and played back in sync with timecode; they are not generated live. On this laptop we can run every scene-understanding signal live, and generate images live at low resolution. Real-time video generation does not fit in 12 GB. So the plan has two modes:

- **Live mode.** Any content is captured from the TV output. Light, motion, procedural environments and per-shot generated backdrops run live, at lower fidelity.
- **Prepared mode.** A local film is analysed and its extensions generated ahead of time, then played through our own player, frame-locked to the TV.

Tags: "est." marks an estimate. "unverified" marks a claim with no primary source. Each software or model line gives its licence and the date of its last activity, where known.

## 1. This laptop (measured 2026-12-04)

| Part | Value |
|---|---|
| Machine | Dell Precision 7680 |
| CPU | Intel i7-13850HX, 20 cores / 28 threads |
| RAM | 64 GB |
| dGPU | NVIDIA RTX 4000 Ada Generation Laptop GPU: 12 GB, compute capability 8.9, driver 596.71, AD104 with 7,424 CUDA cores (same chip class as the RTX 4080 Laptop) |
| iGPU | Intel UHD Graphics |
| Graphics mode | Hybrid (Optimus) |
| Outputs now | The internal panel and a BenQ G2420HD on USB-C DisplayPort are both driven by **Intel**. The NVIDIA GPU drives no display (dxdiag). |
| Other | A Parsec virtual display adapter is installed and shows up in adapter lists. |

Dell lists **one** HDMI port: 2.0a on integrated-only configurations, and 2.1 on configurations with a discrete GPU, where the NVIDIA GPU drives it ([Dell](https://www.dell.com/en-nz/shop/laptop-notebook-computers/precision-7680-workstation/spd/precision-16-7680-laptop)). The other video outputs are two Thunderbolt 4 ports and one USB-C 3.2 Gen 2 port with DisplayPort. In hybrid mode the USB-C outputs are on Intel, as observed for the BenQ. So only one external display can be on the NVIDIA GPU in hybrid mode. That the HDMI port is on the NVIDIA GPU is unverified on this unit. A BIOS switch to "Discrete" puts every output on the NVIDIA GPU ([Dell KB](https://www.dell.com/support/kbdoc/en-in/000181388/4k-graphics-issues-seen-with-precision-xeon-mobile-workstations-connected-through-the-wd19tb-dock)).

**This matters.** Desktop Duplication capture and Spout texture sharing both need the output and the work on the same GPU. The TV and the projector should both be on the NVIDIA GPU, and that effectively needs the BIOS Discrete mode. The TV and projector were not attached for this check, so that wiring is the first task in the plan.

## 2. Closest prior art, ranked

| # | System | What it is | Source |
|---|---|---|---|
| 1 | **IllumiRoom** (Microsoft Research, CHI 2013) | A projector and a Kinect light the wall around a 40" TV, with 11 effects. Effects that need no game access (motion grid, starfield, recolouring) work from a capture card plus optical flow. A true wider view needed the game's own render pass. | [Paper](https://www.microsoft.com/en-us/research/wp-content/uploads/2013/04/illumiroom-illumiroom_chi2013_bjones.pdf), [DOI](https://doi.org/10.1145/2470654.2466112) |
| 2 | **ExtVision** (CHI 2018) | A GAN generates the periphery of ordinary video and a projector shows it around the TV, at about 30 fps (secondary source, via Ying & Bovik). | [Project](https://lab.rekimoto.org/projects/extvision/), [DOI](https://doi.org/10.1145/3173574.3174001) |
| 3 | Shirazi et al. (2019, 2021) | A context-encoder network extends TV video onto the surrounding wall. | [DOI](https://doi.org/10.3390/app11114726) |
| 4 | Philips AmbiLux (2015, product) | Nine pico projectors behind the TV, deliberately out of focus. | [Review](https://www.expertreviews.co.uk/tvs-entertainment/tvs/1403872/philips-ambilux-65pus8901-tv-review-hands-on) |
| 5 | MIT Infinity-by-Nine (2011–14) | Optical flow and colour extend the TV image onto three side screens. | [MIT](https://www.media.mit.edu/projects/infinity-by-nine/overview/) |
| 6 | consti/projector (2026 hobby project, macOS) | YouTube plays on both the TV and the projector, with corner warp, polygon masks and colour easing on cuts. No licence: use it as a reference only. | [GitHub](https://github.com/consti/projector) |
| 7 | RoomAlive (2014) | Six projector-and-Kinect units turn a whole room into a display. | [DOI](https://doi.org/10.1145/2642918.2647383), [toolkit](https://github.com/microsoft/RoomAliveToolkit) (MIT, needs Kinect v2) |

No public code was found for IllumiRoom, ExtVision or Infinity-by-Nine. We rebuild from the papers.

### The experience bar: Cosm and Sphere

- **Cosm, *Harry Potter and the Sorcerer's Stone* in Shared Reality** (2026; 87 ft, 12K+ LED dome; with Warner Bros., Little Cinema and MakeMake).
  - The film stays centred in 16:9, and hand-made "screen extensions" wrap the world around it.
  - The team chose when to switch extensions on from **camera movement and setting**: "the film is the hero".
  - Venue lighting ran on the film's timecode.
  - Their earlier *Matrix* version mostly stretched the frame's outer edge with radial blur. This is a secondhand reading of a messy interview transcript; unverified.
  - Sources: [Cosm help](https://help.cosm.com/en/articles/13919474-what-is-the-harry-potter-and-the-sorcerer-s-stone-shared-reality-experience-at-cosm), [Dallas Observer](https://www.dallasobserver.com/arts-culture/cosms-immersive-screening-of-sorcerers-stone-is-a-must-for-harry-potter-fans-40674330/), [Voices of VR #1679](https://voicesofvr.com/?p=15764).
- **Sphere, *The Wizard of Oz*** (2025).
  - Google DeepMind and Google Cloud used tuned Veo, Imagen and Gemini models for outpainting, super-resolution and "performance generation".
  - Google says AI "touched over 90%" of the film.
  - This was a large offline effort.
  - Sources: [Google blog](https://blog.google/products/google-cloud/sphere-wizard-of-oz/), [Google Cloud](https://cloud.google.com/transform/gen-ai-film-production-storytelling-possibilities-efficiencies-wizard-of-oz-sphere).

## 3. What works in the periphery (design lessons)

- **Dim, blurred and low-detail beats full detail.**
  - IllumiRoom's full extension was "too much happening at once" in fast content.
  - Its most immersive effect let only key elements "escape" the TV.
  - High-contrast edges-only scored lowest.
  - A coherent motion grid gave more sense of motion than a random starfield.
  - Recolouring the room was liked, "not all the time" ([IllumiRoom](https://www.microsoft.com/en-us/research/wp-content/uploads/2013/04/illumiroom-illumiroom_chi2013_bjones.pdf)).
- **Films are harder than games.** AmbiLux reviewers said it may "annoy rather than immerse" in films ([Gizmodo](https://gizmodo.com/my-eyes-cant-handle-the-insanity-of-the-philips-ambilux-1728806651)). CinemaWorld experts advised effects only at key moments, at lower brightness ([arXiv](https://arxiv.org/abs/2603.08060)).
- **Low resolution is enough.**
  - Acuity halves about 2.5° from the centre of gaze.
  - In a rating test, a plain resized extension scored close to the GAN extension: 60.3 vs 58.9 ([Ying & Bovik](https://arxiv.org/abs/2001.04568)).
  - The periphery is sensitive to motion and light, not to detail. Extra detail pulls the eye off the TV ([Technicolor patent](https://patents.google.com/patent/US10297009B2/en)).
- **Motion must match.** The periphery is very sensitive to flicker; ExtVision averaged neighbouring frames to counter it. A sharp backdrop that stays still during a camera pan breaks the illusion.
- **Keep the TV border tight.** A 2 cm bezel gave more sense of presence than a 10 cm one ([study](https://doi.org/10.1155/2020/9349560)).

## 4. Calibration and masking (one camera, no Kinect)

- **IllumiRoom's method.**
  - Gray-code stripes are read by the Kinect's colour camera to get a dense projector-to-camera map.
  - The glossy TV gives no depth, so the TV is found by showing **markers in its four corners**; a homography gives the mask.
  - The back wall is found by a RANSAC plane fit.
  - It is a one-time calibration.
- **With one camera.**
  - Use OpenCV's structured-light module ([opencv_contrib](https://github.com/opencv/opencv_contrib), Apache-2.0) and [procam-calibration](https://github.com/kamino410/procam-calibration) (MIT).
  - A camera placed at the viewer's seat stands in for the viewer's view.
  - Depth Anything V2-Small (Apache-2.0) gives **relative** depth. It is good for telling wall from furniture, not for pixel-exact edges. The TV border alignment must come from the Gray-code map.
- **Wall colour.**
  - A practical gain map comes from projected white and grey captures.
  - CompenNet++ and DeProCams have non-commercial licences.
  - Projector "black" still leaks light, so dim the projection near the TV ([TI](https://www.ti.com/document-viewer/lit/html/DLPA116/GUID-563C23A5-137E-4EFD-880B-9CA88E316F1D)).

## 5. Capture, protected content and sync (Windows 11)

- **Capture.**
  - Use DXGI Desktop Duplication on a device created on the TV's GPU. It keeps frames on the GPU, with 16-bit float frames for HDR ([docs](https://learn.microsoft.com/en-us/windows/win32/api/dxgi1_2/nf-dxgi1_2-idxgioutput1-duplicateoutput)).
  - Windows.Graphics.Capture is the cross-GPU fallback.
  - Libraries:
    - [DXcam](https://github.com/ra1nty/DXcam): MIT, 239 fps on a 240 Hz test, copies to the CPU.
    - [windows-capture](https://github.com/NiiightmareXD/windows-capture): MIT, Rust and Python.
    - ffmpeg `ddagrab`: keeps frames on the GPU as D3D11.
  - No published end-to-end latency exists for any of them, so we measure it.
- **Protected content goes black.**
  - DRM video uses display-only swap chains, which Desktop Duplication cannot read ([docs](https://learn.microsoft.com/en-us/windows/win32/api/dxgi/ne-dxgi-dxgi_swap_chain_flag), [Mozilla bug](https://bugzilla.mozilla.org/show_bug.cgi?id=1866638)).
  - Expect Netflix, Prime and Disney+ to be black. Ordinary YouTube probably captures cleanly; that is inferred from Philips Hue Sync supporting YouTube, unverified, and tested in MC-1.7.
  - PlayReady hardware DRM enforces HDCP on every display, so the projector's HDCP support can limit playback on the TV ([Microsoft](https://learn.microsoft.com/en-us/windows/uwp/audio-video-camera/hardware-drm)).
  - Turning off browser hardware acceleration is reported to help (forum claim), but the services' terms may forbid capture. We do not use HDCP strippers.
- **Sync.**
  - Capture can only delay the projector, never the TV. So the TV's lag must be at least capture plus render plus projector lag.
  - Run the projector in game mode and the TV in a processed picture mode, then add a calibrated delay buffer. This is Hyperion's "output delay" approach ([schema](https://github.com/hyperion-project/hyperion.ng/blob/master/libsrc/hyperion/schema/schema-smoothing.json)).
  - TV lag ranges from about 10 ms in game mode to about 77–108 ms outside it. These are single examples from RTINGS search summaries and user comments, not a survey ([RTINGS](https://www.rtings.com/tv/tests/inputs/input-lag)). We measure our own in MC-1.3.
  - No published threshold exists for how much TV-to-wall lag viewers notice.
  - Our split: colour washes tolerate 100–150 ms of smoothing (est.). Anything continuous across the bezel, or tied to cuts, must be frame-accurate.
- **Player mode** gives exact sync and look-ahead.
  - libmpv renders the TV output in our own process ([render API](https://github.com/mpv-player/mpv/blob/master/include/mpv/render.h)). It is LGPL when built with `-Dgpl=false`.
  - It cannot play DRM services.
  - Downloading from YouTube conflicts with YouTube's terms, so Prepared mode targets local files.
- **What is playing.**
  - The Windows media session API (SMTC) gives the app, title and position, but no URL ([docs](https://learn.microsoft.com/en-us/uwp/api/windows.media.control.globalsystemmediatransportcontrolssession)).
  - A YouTube video ID needs a browser extension.
  - Per-process WASAPI loopback captures the browser's audio ([docs](https://learn.microsoft.com/en-us/windows/win32/api/audioclientactivationparams/ns-audioclientactivationparams-audioclient_process_loopback_params)). Delay that audio to match the TV.

## 6. Scene understanding (candidates to benchmark)

Most published fps figures are from other GPUs. The closest figure is Depth Anything V2-Small at 13.3 ms on an "RTX 4080 12GB". That this is the laptop part, which shares this GPU's AD104 chip, is an inference from the paired i9-12900HX; unverified.

| Signal | Candidate | Licence | Notes |
|---|---|---|---|
| Detection | [RF-DETR-S](https://github.com/roboflow/rf-detr) + [ByteTrack](https://github.com/roboflow/trackers) | Apache-2.0 | 3.5 ms on a T4. Ultralytics YOLO is **AGPL**; avoid it. |
| Depth | [Depth Anything V2-Small](https://github.com/fabio-sim/Depth-Anything-ONNX) | Apache-2.0 | The Base and Large models are CC BY-NC. |
| Motion | NVIDIA Optical Flow SDK (hardware engine) | NVIDIA SDK | About 536 fps at 1080p on Ada (vendor figure). Fallback: [NeuFlow v2](https://github.com/neufieldrobotics/NeuFlow_v2) (Apache-2.0). |
| Shot cuts | [TransNetV2](https://github.com/soCzech/TransNetV2) / [PySceneDetect](https://github.com/Breakthrough/PySceneDetect) | MIT / BSD-3 | |
| Setting and mood | [SigLIP 2 B/16](https://huggingface.co/google/siglip2-base-patch16-224) or [PE-Core](https://huggingface.co/facebook/PE-Core-B16-224) | Apache-2.0 | Zero-shot against cached text prompts. |
| Captions | [Qwen3.5-0.8B/2B](https://huggingface.co/Qwen/Qwen3.5-2B), [SmolVLM2-500M](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct) | Apache-2.0 | 0.2–0.5 Hz, plus once on each cut. |
| Audio | [BeatNet](https://github.com/mjhydri/BeatNet), librosa, pyloudnorm, [EfficientAT](https://github.com/fschmid56/EfficientAT) | CC-BY-4.0 / ISC / MIT / MIT | Runs on the CPU. |

- **Estimated budget:** about 6–7 GB of VRAM for perception, which leaves about 5 GB for rendering and generation.
- **Runtime:** one process with one CUDA context. TensorRT or ONNX Runtime with TensorRT for the vision models; llama.cpp or Transformers for the vision-language model.
- **JEV.** The member describes it as a "System 1" model for quick decisions. It is **dropped for now**: SigLIP zero-shot labels plus policy rules cover the quick decisions. Meta's **V-JEPA 2 / 2.1** was also considered ([repo](https://github.com/facebookresearch/vjepa2), MIT).
  - It runs on this GPU and is strong on motion and actions.
  - It has no zero-shot setting or mood labels, so it is deferred.
  - The 2026 "Jev" family scores options you give it rather than writing free text (e.g. `IntelligenceLab/Jev-Vision-0.8B`, reportedly research-only licence; unverified). If a decision model is ever needed, the same option-scoring trick works on Apache-licensed Qwen3.5.

## 7. Generation (12 GB)

- **Real-time video generation does not fit.**
  - Every published real-time video model runs on an RTX 5090, H100 or larger. Examples: Self-Forcing, StreamDiffusionV2, LongLive, Streaming VACE (13–15 GB peak).
  - Video outpainting takes seconds to minutes per short clip (e.g. [Seen-to-Scene](https://arxiv.org/abs/2604.14648), 12 s).
- **Still images fit.**
  - **Live texture:** [StreamDiffusion](https://github.com/cumulo-autumn/StreamDiffusion) (Apache-2.0; maintained fork [dotsimulate](https://github.com/dotsimulate/StreamDiffusion)). sd-turbo at 512² runs at about 24 fps on an RTX 4070 Laptop and 47 fps on an RTX 4080, so est. 25–35 fps here. The sd-turbo weights are under the Stability licence.
  - **One extension per shot:** [FLUX.2 [klein] 4B](https://bfl.ai/models/flux-2-klein) (Apache-2.0; the 9B model is non-commercial). Alternatively SDXL-Lightning with [ControlNet-Union ProMax](https://huggingface.co/xinsir/controlnet-union-sdxl-1.0) outpainting. Est. 1–5 s per canvas; faster at 512–768 px.
- **Low resolution is right for ambient use** (section 3). Generate at 512–768 px, then upscale and blur on the GPU, with resolution falling off with distance from the TV.

## 8. Rendering route

- **Custom Python renderer: [moderngl](https://github.com/moderngl/moderngl) (MIT), with [SpoutGL](https://github.com/jlai/Python-SpoutGL) (BSD-3) for debugging and interop.**
  - The pipeline is already Python, so perception, generation and rendering share one process with no copies.
  - Mask, mesh warp, feathering and the flash limiter are a few shaders.
- **TouchDesigner for prototyping only.**
  - The free tier is capped at 1280×1280, narrower than a 1080p projector.
  - Commercial costs $600. It brings Stoner (warp), Kantan Mapper (masks) and StreamDiffusionTD.
- **Resolume Arena** (€799) and **MadMapper** (from €399) are mapping-capable alternatives with Spout input.

## 9. Flash safety (hard requirement)

- **The standards.**
  - W3C WCAG 2.3.1: no more than 3 general or red flashes in any 1 s ([W3C](https://www.w3.org/WAI/WCAG22/Understanding/three-flashes-or-below-threshold.html)).
  - ITU-R BT.1702-3: flashes whose leading edges are at least 334 ms apart are acceptable. Transitions to or from saturated red count as flashes. Regular moving stripes are harmful ([ITU](https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.1702-3-202311-I!!PDF-E.pdf)).
- **How the generator enforces it.**
  - The limiter is the **last render stage**.
  - It does not rely on the small-area exemption, because the wall fills peripheral vision.
  - No beat-synced strobes.
  - When the TV itself flashes, it damps the projection rather than amplifying it.
  - Recordings are tested with [EA IRIS](https://github.com/electronicarts/IRIS) (BSD-3).

## 10. Licence watchlist (avoid if this becomes a product)

- **AGPL:** Ultralytics YOLO, yolo-touchdesigner, Essentia.
- **Non-commercial:** Daydream Scope (CC BY-NC-SA), the LongLive weights, the FLUX.2 9B model, Depth Anything V2 Base and Large, CompenNet++ and DeProCams, ProPainter.
- **Custom licences:** SANA-Sprint (NVIDIA), the sd-turbo weights (Stability).
- **GPL:** mpv in its default build. Use the LGPL build.
