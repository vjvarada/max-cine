# maxcine/player

Parent: [root AGENTS.md](../../AGENTS.md). Plan: [docs/project-plan.md](../../docs/project-plan.md).

## Owns

- Prepared mode: local file playback, shot analysis ahead of time, the sync of the prepared layers with the film.
- The LGPL build of mpv, or an equivalent, for playback.

## Must not

- Fetch or download YouTube media. Local files only.
- Use a GPL build of mpv.
- Import another `maxcine` module's internals. Use that module's public names from its `__init__.py`.
- Add a dependency or model whose licence is AGPL, plain GPL or non-commercial (see `LICENSES-POLICY.md`).

## Status

Skeleton only: `__init__.py` and this file. No feature code yet.
