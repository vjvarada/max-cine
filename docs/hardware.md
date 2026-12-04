# Hardware

Status: stand-in setup working (MC-1.2). Real TV and projector hookup is MC-1.2b, a person step.

## Stand-in setup (now)

| Role | Output | Notes |
|---|---|---|
| TV | Laptop panel, `\.\DISPLAY1` (SDC4164) | 3840x2400 at 60 Hz, 250% DPI scale, Intel UHD, connector: internal |
| Projector | BenQ G2420HD, `\.\DISPLAY2` | USB-C DisplayPort, 1080x1920 (portrait) at 60 Hz, Intel UHD |

Both outputs are driven by the Intel GPU (hybrid mode). The NVIDIA RTX 4000 Ada drives no display.
The Parsec virtual adapter is installed; `maxcine/displays.py` ignores it.
`config/standin.json` selects these two outputs. Check them any time with:

    uv run python tools/display_audit.py

The audit prints physical bounds (per-monitor DPI aware) and scaled bounds. Use physical pixels for rendering.

## Laptop port facts

- One HDMI port. The NVIDIA GPU drives it on dGPU configurations.
- Two Thunderbolt 4 ports and one USB-C 3.2 port with DisplayPort. The Intel GPU drives them in hybrid mode.
- BIOS Discrete mode puts every output on the NVIDIA GPU.

## Real targets

- TV: 4K, runs at 30-60 fps.
- Projector: 720p (1280x720).

## MC-1.2b: real hookup (person step)

1. Connect the TV and the projector. Note which port each uses and which GPU drives it (the audit shows this).
2. Run `uv run python tools/display_audit.py` and confirm both outputs are listed with the expected resolution
   (TV 3840x2160, projector 1280x720) and the GPU you want.
3. Copy the suggested `display_roles` snippet into the real config. Prefer `edid_name`; fall back to `connector`
   or `device_name` when the EDID name is empty. A `device_name` can change when cables move.
4. Check the config: `load_config` validates it against `schemas/config.schema.json`.
5. Record the port, GPU and resolution here. If the projector must be on the NVIDIA GPU, the HDMI port does that
   in hybrid mode; changing BIOS mode is a person action.
