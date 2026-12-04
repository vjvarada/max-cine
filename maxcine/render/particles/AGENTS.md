# maxcine/render/particles

Parent: [maxcine/render/AGENTS.md](../AGENTS.md). Root: [AGENTS.md](../../../AGENTS.md).

The shared particle engine for wall layers. MC-2.5 built it for camera-carried dust; MC-3.4 and MC-3.5 build
their environments on it (rain, snow, embers and so on).

## Owns

- `CameraFlow`: the film's camera motion (`MotionState`, MC-2.3) as a flow field on the wall, gated by
  confidence and eased. The motion-grid layer uses it too.
- `TvFrame`: the TV quad in render-target space, with its centre, width, axes and distance from its edge.
- The particle simulation (NumPy), its GPU drawing (moderngl, instanced quads) and its CPU rasteriser.

## Must not

- Import `maxcine.perception` at run time. `CameraFlow` reads a `MotionState` by duck typing.
- Create a GL context. The caller passes `ctx`; nothing here touches GL until `draw()` is called.
- Clear or composite the caller's target. `draw()` blends "over" into whatever target it is given.

## Conventions

- **Space.** Render-target pixels, origin top-left, y down. Velocities are px/s, accelerations px/s^2.
- **Texture layout.** A render-target pixel (x, y) lands on texel (x, H-1-y), the normal GL layout. A
  texture drawn with a standard full-screen quad shows the top at the top. CPU paths return (H, W, 4)
  arrays with row 0 at the top. Flip one to compare it with the other.
- **Colour.** Premultiplied RGBA out. `draw()` blends with (ONE, ONE_MINUS_SRC_ALPHA).
- **GL state.** `draw()` switches off depth test and face culling, because the y flip reverses the quad
  winding. It leaves blending disabled and the target bound, and restores nothing else. The layers do the
  same: they leave their own framebuffer bound, and the caller binds its target afterwards.
- **Fades.** `TvFrame.edge_fade` is 0 inside the TV and rises outside its edge. `border_fade` falls to 0
  at the render-target border. Things that cross either one fade instead of popping.
- **Camera motion on the wall** (`CameraFlow`). The wall moves the way the content moves, which is opposite the
  camera:

  | Camera (`MotionState`) | The wall |
  |---|---|
  | pan right (`pan_w_s` > 0) | slides left |
  | tilt up (`tilt_w_s` > 0) | slides down |
  | zoom in (`zoom_rate` > 0) | expands from the TV centre |
  | roll clockwise (`roll_rad_s` > 0) | turns counter-clockwise |

  Pan and tilt are both in TV frame **widths** per second, so both scale by the TV width in px. Directions
  follow the TV quad's own axes. Below `min_confidence` (default 0.3, with a 0.1 ramp) the motion eases to
  zero over `response_s`. A missing, malformed or non-finite `MotionState` counts as no motion.

## API

```python
from maxcine.render.particles import (
    ParticleSystem,
    BoxEmitter,
    PointEmitter,
    LineEmitter,
    Gravity,
    Drag,
    Wind,
    Turbulence,
    CameraWind,
    Curve,
    Palette,
    CameraFlow,
    TvFrame,
)

flow = CameraFlow(response_s=0.12, min_confidence=0.3)
rain = ParticleSystem(
    capacity=20_000,
    emitters=[
        LineEmitter(
            p0=(0, -10),
            p1=(w, -10),
            rate=4000,
            lifetime=(1.5, 2.5),
            size=(0.8, 1.6),
            velocity=((-20, 20), (600, 900)),
            depth=(0, 1),
            size_follows_depth=True,
        )
    ],
    forces=[Gravity((0, 900)), CameraWind(flow, parallax=(0.4, 1.4), coupling=6.0)],
    size_over_life=Curve.constant(1.0),
    alpha_over_life=Curve.fade(0.05, 0.1),
    palette=Palette([(0.8, 0.85, 0.95)]),
    bounds=(0, 0, w, h),
    boundary="kill",
    margin=4,
    softness=0.7,
    seed=1,
)

# per frame
flow.update(inputs.get("motion"), dt, TvFrame.from_inputs(inputs, (w, h)))
rain.update(dt, forces=[Wind((gust, 0), coupling=0.5)])  # standing forces, then these
fbo.clear(0, 0, 0, 0)
rain.draw(ctx, fbo, alpha=intensity, weights=None)  # GPU, premultiplied over
img = rain.rasterize((w, h), alpha=intensity)  # CPU twin, for tests and headless tools
```

- **`ParticleSystem(capacity, emitters, forces, *, size_over_life, alpha_over_life, palette, bounds,
  boundary, margin, softness, min_radius, seed)`.**
  - `update(dt, forces=())` ages the particles, kills the expired ones, and applies the standing forces, then
    `forces`. It integrates `pos += vel * dt`, applies the bounds (`"kill"`, `"wrap"` or `"none"`, with
    `margin` px of slack), then emits.
  - `draw(ctx, target, alpha=1.0, weights=None)` draws on the GPU.
  - `rasterize(size, alpha, weights)` is the CPU reference.
  - `render_data(alpha, weights)` returns the (n, 7) instance rows `x, y, radius, r, g, b, a`.
  - `prewarm(seconds)` starts the system in its steady state.
  - `release()` frees the GL objects.
  - `weights` is an optional per-particle alpha multiplier, such as a mask a layer computes.
  - A radius below `min_radius` (1 px) is drawn at `min_radius`, with its alpha cut by the area ratio. Tiny
    particles keep their energy and do not twinkle.
- **`Particles`.** Structure-of-arrays storage, with the fields `pos, vel, age, life, size, depth, color,
  seed`. Each property is a live view of the first `n` rows. Forces edit them in place.
  - `depth` runs from 0 (far) to 1 (near). `CameraWind` uses it for parallax, and layers may map it to
    brightness.
  - `seed` is a uniform random number for each particle. Use it as a stable id or a phase.
- **Emitters** (`Emitter` base; `BoxEmitter(rect)`, `PointEmitter(centre, radius)`, `LineEmitter(p0, p1)`).
  - They spawn from `rate` (per second, with the fraction carried over), `keep_alive` (top the whole system up
    to N live particles) and `burst(n)`.
  - The attributes are uniform ranges: `lifetime`, `size` (radius px), `velocity` ((vx range), (vy range)) and
    `depth`.
  - With `size_follows_depth`, near particles are bigger.
  - `palette` overrides the system palette.
  - Subclass `positions(rng, n)` for a new shape.
- **Forces.** Any object with `apply(p: Particles, dt, t)`. Built in:
  - `Gravity(accel)` changes the velocity.
  - `Drag(coeff)` changes the velocity.
  - `Wind(velocity, coupling)` relaxes the velocity toward the air's.
  - `Turbulence(strength, scale, speed, seed)` adds a divergence-free curl-noise drift, carried on the position.
  - `CameraWind(flow, parallax=(far, near), coupling=None)` carries particles with the camera flow, times
    lerp(parallax, depth). With `coupling` set, the velocity relaxes toward the flow, so heavy particles lag.
- **`Curve(points)`.** A piecewise-linear curve over the life fraction. `Curve.constant(v)`; `Curve.fade(in,
  out, peak)` starts and ends at 0, so births and deaths never pop.
- **`Palette(colors, weights)`.** Each particle takes one colour at birth.

## Performance and limits

- The simulation runs in NumPy on the CPU. Only drawing is on the GPU (instanced quads; per frame, one buffer
  upload of 28 bytes per particle). The GPU time is the draw.
- The CPU cost grows with the count. Measured with `uv run python -m tools.motion_layers_bench` at 1920x1080,
  with gravity, turbulence and camera wind (2026-12-04, Intel RaptorLake-S iGPU, laptop CPU, medians):

  | Particles | CPU update | CPU draw and upload | GPU draw |
  |---|---|---|---|
  | 1k | 0.26 ms | 0.08 ms | 0.04 ms |
  | 10k | 1.6 ms | 0.37 ms | 0.18 ms |
  | 50k | 10.3 ms | 2.8 ms | 0.80 ms |

  - About 10k particles costs about 2 ms of CPU a frame.
  - Well above that, move the update to the GPU (transform feedback) behind the same `update`/`draw` API.
- `rasterize()` loops over the particles in Python. Use it for tests and previews (hundreds of particles), not
  in a frame loop.

## Status

- Built (MC-2.5):
  - `CameraFlow`, `TvFrame`, the emitters, the forces, the curves, the palette and `ParticleSystem`;
  - GPU drawing and the CPU rasteriser;
  - the users `maxcine/render/layers/motion_grid/` (`MotionGridLayer`) and `maxcine/render/layers/particles/`
    (`ParticlesLayer`).
- Tests:
  - `tests/test_particles_engine.py` and `tests/test_motion_layers.py` run on the CPU.
  - `tests/test_motion_layers_gl.py` checks GL against NumPy parity and skips without a GL 3.3 context.
- Tools:
  - `tools/motion_layers_preview.py` renders the evidence clips;
  - `tools/motion_layers_bench.py` measures GPU and CPU time.
- Not built:
  - a GPU (transform feedback) update;
  - collisions;
  - colour over life;
  - textured sprites.
- Pending:
  - wiring into the renderer's layer stack (MC-1.5);
  - the flash limiter (`safety`, deprioritized).
