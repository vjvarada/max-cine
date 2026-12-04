"""Non-finite EnvParams (NaN or inf wind, palette, levels) must never stick an environment at NaN or blank."""

import numpy as np
import pytest

from maxcine.render.environments import EnvParams
from maxcine.render.environments.b import ENVIRONMENTS

SIZE = (320, 180)
DT = 1 / 60


@pytest.mark.parametrize("env_id", sorted(ENVIRONMENTS))
def test_non_finite_params_fall_back_and_render_finite(env_id):
    nan, inf = float("nan"), float("inf")
    layer = ENVIRONMENTS[env_id]()
    layer.setup(None, SIZE)
    layer.set_params(EnvParams(density=1.0, intensity=1.0))
    for i in range(10):
        layer.render_cpu({}, i * DT, DT)
    layer.set_params(EnvParams(density=nan, intensity=inf, palette=((nan, 0.5, inf),), wind=(nan, inf)))
    out = None
    for i in range(10, 70):
        out = layer.render_cpu({}, i * DT, DT)
    assert np.isfinite(np.asarray(out, dtype=np.float64)).all()
    layer.release()
