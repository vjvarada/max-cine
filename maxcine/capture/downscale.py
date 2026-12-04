"""The GPU downscale: its HLSL compute shader, a NumPy reference that defines what it must produce,
and the packing of a mapped (row-pitched) readback into a (height, width, 3) array.

The filter is an exact area average in linear light:

1. Decode each source pixel to linear light. An 8-bit desktop is sRGB-encoded; an HDR desktop is
   scRGB (linear, 1.0 = 80 nits), which is clamped at 0 and scaled by 80 / SDR-white-nits so that
   SDR white lands on 1.0.
2. Source -> medium (640x360): each output pixel is the area-weighted mean of the source pixels its
   footprint covers, partial pixels weighted by the covered fraction. The filter is separable, so
   the GPU does it in two passes: along x into a (640 x source-height) float16 image, then along y
   into a float32 640x360 image. (One 2-D pass took 6.3 ms on the Intel UHD at 3840x2400; the two
   passes take about half that.)
3. Medium (linear) -> small (256x144): the same area average, in one 2-D pass.
4. Clamp to [0, 1], encode to sRGB, quantise to uint8.

A 16:10 source is stretched into the 16:9 outputs (every source pixel counts; nothing is cropped).
Only the two small images are read back to the CPU; the full-size frame never leaves the GPU.
"""

from __future__ import annotations

import numpy as np

from .frame import MEDIUM_SIZE, SMALL_SIZE

# Source encodings understood by the shader (`mode` in the constant buffer).
MODE_SRGB = 0  # 8-bit UNORM view of sRGB-encoded values: decode in the shader
MODE_SCRGB = 1  # 16-bit float scRGB: clamp at 0, multiply by hdr_scale
MODE_LINEAR = 2  # already linear (our own intermediate, or an *_SRGB view): use as is

HLSL = r"""
// Three passes share one constant buffer layout.
//   horiz: Src (sw x sh, any encoding)   -> OutLinear (dw x sh, linear)       area average along x
//   vert:  Src (dw x sh, linear)          -> OutLinear + OutSrgb (dw x dh)    area average along y
//   area:  Src (sw x sh, any encoding)   -> OutLinear + OutSrgb (dw x dh)    2-D area average
Texture2D<float4> Src : register(t0);
RWTexture2D<float4> OutLinear : register(u0);
RWTexture2D<unorm float4> OutSrgb : register(u1);

cbuffer Params : register(b0)
{
    uint2 src_size;
    uint2 dst_size;
    uint mode;
    float hdr_scale;
    uint2 pad;
};

float3 srgb_to_linear(float3 c)
{
    float3 lo = c / 12.92;
    float3 hi = pow(abs((c + 0.055) / 1.055), 2.4);
    return (c <= 0.04045) ? lo : hi;
}

float3 linear_to_srgb(float3 c)
{
    c = saturate(c);
    float3 lo = c * 12.92;
    float3 hi = 1.055 * pow(abs(c), 1.0 / 2.4) - 0.055;
    return (c <= 0.0031308) ? lo : hi;
}

float3 decode(float3 c)
{
    if (mode == 0) return srgb_to_linear(saturate(c));
    if (mode == 1) return max(c, 0.0) * hdr_scale;
    return c;
}

[numthreads(64, 1, 1)]
void horiz(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= dst_size.x || id.y >= src_size.y) return;
    float scale = float(src_size.x) / float(dst_size.x);
    float x0 = id.x * scale;
    float x1 = x0 + scale;
    int a = (int)floor(x0);
    int b = min((int)ceil(x1), (int)src_size.x);
    float3 acc = 0.0;
    float wsum = 0.0;
    [loop] for (int x = a; x < b; x++)
    {
        float wx = min(x + 1.0, x1) - max((float)x, x0);
        if (wx <= 0.0) continue;
        acc += decode(Src.Load(int3(x, id.y, 0)).rgb) * wx;
        wsum += wx;
    }
    OutLinear[id.xy] = float4(acc / max(wsum, 1e-12), 1.0);
}

[numthreads(8, 8, 1)]
void vert(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= dst_size.x || id.y >= dst_size.y) return;
    float scale = float(src_size.y) / float(dst_size.y);
    float y0 = id.y * scale;
    float y1 = y0 + scale;
    int a = (int)floor(y0);
    int b = min((int)ceil(y1), (int)src_size.y);
    float3 acc = 0.0;
    float wsum = 0.0;
    [loop] for (int y = a; y < b; y++)
    {
        float wy = min(y + 1.0, y1) - max((float)y, y0);
        if (wy <= 0.0) continue;
        acc += Src.Load(int3(id.x, y, 0)).rgb * wy;
        wsum += wy;
    }
    float3 lin = acc / max(wsum, 1e-12);
    OutLinear[id.xy] = float4(lin, 1.0);
    OutSrgb[id.xy] = float4(linear_to_srgb(lin), 1.0);
}

[numthreads(8, 8, 1)]
void area(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= dst_size.x || id.y >= dst_size.y) return;
    float2 scale = float2(src_size) / float2(dst_size);
    float x0 = id.x * scale.x;
    float x1 = x0 + scale.x;
    float y0 = id.y * scale.y;
    float y1 = y0 + scale.y;
    int ix0 = (int)floor(x0);
    int ix1 = min((int)ceil(x1), (int)src_size.x);
    int iy0 = (int)floor(y0);
    int iy1 = min((int)ceil(y1), (int)src_size.y);
    float3 acc = 0.0;
    float wsum = 0.0;
    [loop] for (int y = iy0; y < iy1; y++)
    {
        float wy = min(y + 1.0, y1) - max((float)y, y0);
        if (wy <= 0.0) continue;
        [loop] for (int x = ix0; x < ix1; x++)
        {
            float wx = min(x + 1.0, x1) - max((float)x, x0);
            if (wx <= 0.0) continue;
            float w = wx * wy;
            acc += decode(Src.Load(int3(x, y, 0)).rgb) * w;
            wsum += w;
        }
    }
    float3 lin = acc / max(wsum, 1e-12);
    OutLinear[id.xy] = float4(lin, 1.0);
    OutSrgb[id.xy] = float4(linear_to_srgb(lin), 1.0);
}
"""


# ---- NumPy reference -------------------------------------------------------------------------------


def area_weights(n_src: int, n_dst: int) -> np.ndarray:
    """(n_dst, n_src) matrix of area-average weights; each row sums to 1."""
    scale = n_src / n_dst
    w = np.zeros((n_dst, n_src), dtype=np.float64)
    for i in range(n_dst):
        a, b = i * scale, (i + 1) * scale
        for s in range(int(np.floor(a)), min(int(np.ceil(b)), n_src)):
            cover = min(s + 1.0, b) - max(float(s), a)
            if cover > 0:
                w[i, s] = cover
        w[i] /= w[i].sum()
    return w


def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(c, dtype=np.float64), 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(c, dtype=np.float64), 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1.0 / 2.4) - 0.055)


def to_u8(c01: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(np.asarray(c01) * 255.0), 0, 255).astype(np.uint8)


def area_downscale_linear(lin: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Area-average a (h, w, 3) linear image to `size` = (width, height)."""
    w_out, h_out = size
    wy = area_weights(lin.shape[0], h_out)
    wx = area_weights(lin.shape[1], w_out)
    return np.einsum("ys,sxc,wx->ywc", wy, lin, wx, optimize=True)


def decode_source(src: np.ndarray, *, hdr: bool, hdr_scale: float = 1.0) -> np.ndarray:
    """Source pixels (h, w, >=3; RGB order) to linear light, as the shader does."""
    rgb = np.asarray(src)[..., :3]
    if hdr:
        return np.maximum(rgb.astype(np.float64), 0.0) * hdr_scale
    if rgb.dtype == np.uint8:
        rgb = rgb / 255.0
    return srgb_to_linear(rgb)


def reference_downscale(
    src: np.ndarray, *, hdr: bool = False, hdr_scale: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """What the GPU must produce for `src`: (medium, small) uint8 sRGB, (h, w, 3) each.

    `src` is (h, w, 3 or 4) in RGB(A) order: uint8 sRGB-encoded, or float scRGB when `hdr`.
    """
    lin = decode_source(src, hdr=hdr, hdr_scale=hdr_scale)
    w_out, h_out = MEDIUM_SIZE
    # Pass 1 (along x) is stored as float16 on the GPU, pass 2 (along y) as float32.
    rows = np.einsum("sxc,wx->swc", lin, area_weights(lin.shape[1], w_out), optimize=True).astype(np.float16)
    medium_lin = np.einsum("ys,swc->ywc", area_weights(lin.shape[0], h_out), rows.astype(np.float64),
                           optimize=True).astype(np.float32)
    small_lin = area_downscale_linear(medium_lin.astype(np.float64), SMALL_SIZE)
    return to_u8(linear_to_srgb(medium_lin)), to_u8(linear_to_srgb(small_lin))


# ---- Readback packing --------------------------------------------------------------------------


def pack_rgba_rows(buf, width: int, height: int, row_pitch: int) -> np.ndarray:
    """Turn a mapped RGBA8 texture (rows `row_pitch` bytes apart) into a contiguous (h, w, 3) RGB array.

    The driver may pad each row past width*4 bytes; the padding and the alpha byte are dropped.
    The result is a copy, so the mapping can be released straight after.
    """
    if row_pitch < width * 4:
        raise ValueError(f"row pitch {row_pitch} is smaller than width*4 = {width * 4}")
    # One plain memcpy out of the mapping first: strided reads straight from mapped GPU memory are slow.
    flat = np.frombuffer(buf, dtype=np.uint8, count=row_pitch * (height - 1) + width * 4).copy()
    rows = np.lib.stride_tricks.as_strided(flat, shape=(height, width, 4), strides=(row_pitch, 4, 1))
    out = np.empty((height, width, 3), dtype=np.uint8)
    for c in range(3):  # per channel: about 5x faster than one strided 3-of-4 byte copy
        out[..., c] = rows[..., c]
    return out
