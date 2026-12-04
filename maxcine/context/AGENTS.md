# maxcine/context

Parent: [root AGENTS.md](../../AGENTS.md). Plan: [docs/project-plan.md](../../docs/project-plan.md).

## Owns

- Knowing what is playing: app, title, position and playback rate (`now_playing/`).
- The YouTube id and title metadata that go with it.
- Publishing a typed `NowPlaying` to whatever `Publisher` it is given.

## Must not

- Build the scene-state bus (MC-3.2). It only offers a small `Publisher` protocol the bus can adapt.
- Download any video or audio. Metadata calls use `--dump-json --skip-download` only.
- Keep an API key in the repo. `YOUTUBE_API_KEY` is read from the environment.
- Render, calibrate or decide anything.
- Import another `maxcine` module's internals. Use that module's public names from its `__init__.py`.
- Add a dependency whose licence is AGPL, plain GPL or non-commercial (see `LICENSES-POLICY.md`).

## Status

MC-2.1 built: `now_playing/` (SMTC reader, extrapolation, YouTube id and metadata, publisher).
Done-when checks 1 and 2 need a live YouTube session: run `uv run python tools/now_playing_probe.py`.
The metadata helper calls the `yt-dlp` binary (Unlicense) on PATH; it is not a declared dependency.
