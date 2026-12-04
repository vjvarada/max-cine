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

Skeleton only: `__init__.py` and this file. No feature code yet.
