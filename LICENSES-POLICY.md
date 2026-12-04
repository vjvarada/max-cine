# Licence policy

Max Cine may become a product, so every dependency and every model weight must be safe to ship commercially. `tools/check_licenses.py` enforces this in CI.

## Allowed

- Permissive: MIT, BSD (2 and 3 clause), ISC, Apache-2.0, Python Software Foundation, Unlicense, CC0, zlib, HPND.
- Attribution: CC-BY-4.0 (for data and model weights; keep the attribution).
- Weak copyleft: **LGPL** and MPL-2.0, used as a library and not modified.

## Denied

- **AGPL**, in any version. Examples: Ultralytics YOLO, Essentia.
- **Plain GPL**, in any version. Example: mpv in its default build (use the LGPL build).
- **Non-commercial**: CC BY-NC, CC BY-NC-SA and similar. Examples: Depth Anything V2 Base and Large, the FLUX.2 9B model, the LongLive weights, ProPainter.
- **Research only** licences.
- **Unknown or missing** licences. A package with no licence in its metadata fails until someone reads its repository and records the answer.

## Custom licences

A custom licence (for example the Stability licence on the sd-turbo weights, or the NVIDIA SDK terms) is not an automatic pass or fail. Mark the registry entry `needs_review: true`. The check allows it while the entry has `status: candidate`. It fails once the status moves past `candidate` until the licence is reviewed and an exception is recorded.

## Where things live

| File | Role |
|---|---|
| `models.yaml` | Registry of model weights, each with its licence and a `status`. Kept by hand: licences live on model cards, not in package metadata. |
| `licenses-exceptions.yaml` | The only way to allow a denied or unknown licence. Each entry needs a `reason`. |
| `tools/check_licenses.py` | Reads `pip-licenses --format=json` (or a fixture file), `models.yaml` and the exceptions. Exits non-zero on a violation. |

Run it with `uv run python tools/check_licenses.py`. CI runs it on every pull request.

## Adding something

1. Find the licence on the model card or in the repository, not from memory.
2. Add the model to `models.yaml` with `status: candidate`.
3. If the check fails, do not add it. Pick another model, or ask the owner for an exception.
