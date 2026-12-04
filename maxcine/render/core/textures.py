"""Upload numpy frames to reusable GL textures.

Orientation: every texture in the pipeline is stored GL-native, with the TOP row of the image at
v = 1 and the bottom row at v = 0. `upload_rgb` flips the array to match, so a layer samples an
uploaded frame exactly as it samples any rendered texture: the y-down pixel (x, y) of a W x H image
is at uv = (x / W, 1 - y / H).
"""

from __future__ import annotations

import moderngl
import numpy as np


def upload_rgb(
    ctx: moderngl.Context, array: np.ndarray, texture: moderngl.Texture | None = None
) -> moderngl.Texture:
    """Write an H x W x 3 uint8 image to a texture and return it.

    The given texture is reused when its size and format match; otherwise a new one is created
    (the old one is not released, the caller owns it). Row 0 of the array is the top of the image.
    """
    if array.dtype != np.uint8 or array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"upload_rgb needs an H x W x 3 uint8 array, got {array.shape} {array.dtype}")
    height, width = array.shape[:2]
    data = np.ascontiguousarray(array[::-1])
    if texture is None or texture.size != (width, height) or texture.components != 3 or texture.dtype != "f1":
        texture = ctx.texture((width, height), 3, dtype="f1", alignment=1)
        texture.filter = (moderngl.LINEAR, moderngl.LINEAR)
        texture.repeat_x = texture.repeat_y = False
    texture.write(data, alignment=1)
    return texture
