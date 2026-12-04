"""GPU downscale on a D3D11 device: full desktop texture in, two small uint8 sRGB arrays out.

Three compute passes (see `downscale.py` for the filter), then a copy of the two small results into
staging textures and a `Map`. Only ~0.75 MB per frame crosses to the CPU.
"""

from __future__ import annotations

import ctypes
import struct

import numpy as np

from . import _win as w
from .downscale import HLSL, MODE_LINEAR, MODE_SCRGB, MODE_SRGB, pack_rgba_rows
from .frame import MEDIUM_SIZE, SMALL_SIZE

c_void_p = ctypes.c_void_p
UINT = w.UINT

# Desktop formats we accept, and how the shader must decode them.
_FORMAT_MODE = {
    w.DXGI_FORMAT_B8G8R8A8_UNORM: MODE_SRGB,
    w.DXGI_FORMAT_R8G8B8A8_UNORM: MODE_SRGB,
    w.DXGI_FORMAT_R10G10B10A2_UNORM: MODE_SRGB,
    w.DXGI_FORMAT_B8G8R8A8_UNORM_SRGB: MODE_LINEAR,
    w.DXGI_FORMAT_R8G8B8A8_UNORM_SRGB: MODE_LINEAR,
    w.DXGI_FORMAT_R16G16B16A16_FLOAT: MODE_SCRGB,
}

_d3dcompiler = ctypes.WinDLL("d3dcompiler_47")
_D3DCompile = _d3dcompiler.D3DCompile
_D3DCompile.restype = w.HRESULT
_D3DCompile.argtypes = [
    c_void_p, ctypes.c_size_t, ctypes.c_char_p, c_void_p, c_void_p, ctypes.c_char_p, ctypes.c_char_p,
    UINT, UINT, c_void_p, c_void_p,
]
_D3DCOMPILE_OPTIMIZATION_LEVEL3 = 1 << 15


def compile_compute_shader(source: str, entry: str = "main", target: str = "cs_5_0") -> bytes:
    src = source.encode("utf-8")
    code, errors = c_void_p(), c_void_p()
    hr = _D3DCompile(src, len(src), b"maxcine_downscale", None, None, entry.encode(), target.encode(),
                     _D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, ctypes.byref(code), ctypes.byref(errors))
    if errors.value:
        err = w.Com(errors.value)
        msg = _blob_bytes(err).decode("utf-8", "replace")
        err.release()
    else:
        msg = ""
    if hr < 0:
        raise w.ComError(hr, f"D3DCompile: {msg.strip()}")
    blob = w.Com(code.value)
    try:
        return _blob_bytes(blob)
    finally:
        blob.release()


def _blob_bytes(blob: w.Com) -> bytes:
    ptr = blob._fn(w.BLOB_GetBufferPointer, c_void_p, ())(blob.ptr)
    size = blob._fn(w.BLOB_GetBufferSize, ctypes.c_size_t, ())(blob.ptr)
    return ctypes.string_at(ptr, size)


def texture_desc(tex: w.Com) -> w.D3D11_TEXTURE2D_DESC:
    d = w.D3D11_TEXTURE2D_DESC()
    tex.void(w.TEX_GetDesc, (c_void_p,), ctypes.byref(d))
    return d


def _groups8(size: tuple[int, int]) -> tuple[int, int]:
    return (size[0] + 7) // 8, (size[1] + 7) // 8


class GpuDownscaler:
    """Owns the shader, the intermediate textures and the staging textures for one device.

    Not thread-safe: call it from the thread that owns the device's immediate context.
    """

    def __init__(self, device: w.Com, context: w.Com):
        self.device = device
        self.context = context
        self._objs: list[w.Com] = []
        self._copy_tex: w.Com | None = None  # used only if a source texture cannot be bound as an SRV
        self._copy_key: tuple[int, int, int] | None = None
        self._params_h: tuple | None = None
        self._params_v: tuple | None = None
        self._rows: w.Com | None = None  # (640 x source height) float16, made per source height
        self._rows_uav: w.Com | None = None
        self._rows_srv: w.Com | None = None
        self._rows_height = 0
        try:
            self.cs_horiz, self.cs_vert, self.cs_area = (self._shader(e) for e in ("horiz", "vert", "area"))
            mw, mh = MEDIUM_SIZE
            sw, sh = SMALL_SIZE
            self.med_lin = self._texture(mw, mh, w.DXGI_FORMAT_R32G32B32A32_FLOAT,
                                         w.D3D11_BIND_UNORDERED_ACCESS | w.D3D11_BIND_SHADER_RESOURCE)
            self.med_srgb = self._texture(mw, mh, w.DXGI_FORMAT_R8G8B8A8_UNORM, w.D3D11_BIND_UNORDERED_ACCESS)
            uav = w.D3D11_BIND_UNORDERED_ACCESS
            self.small_lin = self._texture(sw, sh, w.DXGI_FORMAT_R32G32B32A32_FLOAT, uav)
            self.small_srgb = self._texture(sw, sh, w.DXGI_FORMAT_R8G8B8A8_UNORM, uav)
            self.med_stage = self._texture(mw, mh, w.DXGI_FORMAT_R8G8B8A8_UNORM, 0, staging=True)
            self.small_stage = self._texture(sw, sh, w.DXGI_FORMAT_R8G8B8A8_UNORM, 0, staging=True)
            self.uav_med = (self._uav(self.med_lin), self._uav(self.med_srgb))
            self.uav_small = (self._uav(self.small_lin), self._uav(self.small_srgb))
            self.srv_med_lin = self._srv(self.med_lin)
            self.cb_h = self._cbuffer()
            self.cb_v = self._cbuffer()
            self.cb_small = self._cbuffer()
            self._update_cb(self.cb_small, (mw, mh), (sw, sh), MODE_LINEAR, 1.0)
        except Exception:
            self.close()
            raise

    # ---- resource helpers ---------------------------------------------------------------------------
    def _shader(self, entry: str) -> w.Com:
        code = compile_compute_shader(HLSL, entry)
        return self._keep(self.device.out(w.DEV_CreateComputeShader, "CreateComputeShader",
                                          (c_void_p, ctypes.c_size_t, c_void_p), code, len(code), None))

    def _ensure_rows(self, height: int) -> None:
        if self._rows_height == height:
            return
        w.release_all(self._rows_srv, self._rows_uav, self._rows)
        self._rows = self._rows_uav = self._rows_srv = None
        self._rows_height = 0
        self._rows = self._texture(MEDIUM_SIZE[0], height, w.DXGI_FORMAT_R16G16B16A16_FLOAT,
                                   w.D3D11_BIND_UNORDERED_ACCESS | w.D3D11_BIND_SHADER_RESOURCE, keep=False)
        self._rows_uav = self.device.out(w.DEV_CreateUnorderedAccessView, "CreateUnorderedAccessView",
                                         (c_void_p, c_void_p), self._rows.ptr, None)
        self._rows_srv = self._srv(self._rows, keep=False)
        self._rows_height = height
        self._params_v = None

    def _keep(self, obj: w.Com) -> w.Com:
        self._objs.append(obj)
        return obj

    def _texture(self, width: int, height: int, fmt: int, bind: int, *, staging: bool = False,
                 init: tuple[np.ndarray, int] | None = None, keep: bool = True) -> w.Com:
        d = w.D3D11_TEXTURE2D_DESC()
        d.Width, d.Height, d.MipLevels, d.ArraySize, d.Format = width, height, 1, 1, fmt
        d.SampleDesc.Count, d.SampleDesc.Quality = 1, 0
        d.Usage = w.D3D11_USAGE_STAGING if staging else w.D3D11_USAGE_DEFAULT
        d.BindFlags = bind
        d.CPUAccessFlags = w.D3D11_CPU_ACCESS_READ if staging else 0
        d.MiscFlags = 0
        data = None
        if init is not None:
            arr, pitch = init
            data = w.D3D11_SUBRESOURCE_DATA(arr.ctypes.data, pitch, 0)
        tex = self.device.out(w.DEV_CreateTexture2D, "CreateTexture2D", (c_void_p, c_void_p),
                              ctypes.byref(d), ctypes.byref(data) if data is not None else None)
        return self._keep(tex) if keep else tex

    def _uav(self, tex: w.Com) -> w.Com:
        return self._keep(self.device.out(w.DEV_CreateUnorderedAccessView, "CreateUnorderedAccessView",
                                          (c_void_p, c_void_p), tex.ptr, None))

    def _srv(self, tex: w.Com, keep: bool = True) -> w.Com:
        srv = self.device.out(w.DEV_CreateShaderResourceView, "CreateShaderResourceView",
                              (c_void_p, c_void_p), tex.ptr, None)
        return self._keep(srv) if keep else srv

    def _cbuffer(self) -> w.Com:
        d = w.D3D11_BUFFER_DESC(32, w.D3D11_USAGE_DEFAULT, w.D3D11_BIND_CONSTANT_BUFFER, 0, 0, 0)
        return self._keep(self.device.out(w.DEV_CreateBuffer, "CreateBuffer", (c_void_p, c_void_p),
                                          ctypes.byref(d), None))

    def _update_cb(self, cb: w.Com, src: tuple[int, int], dst: tuple[int, int], mode: int, scale: float):
        data = ctypes.create_string_buffer(struct.pack("<IIIIIfII", *src, *dst, mode, scale, 0, 0), 32)
        self.context.void(w.CTX_UpdateSubresource, (c_void_p, UINT, c_void_p, c_void_p, UINT, UINT),
                          cb.ptr, 0, None, data, 0, 0)

    # ---- the per-frame work --------------------------------------------------------------------------
    def process(self, tex: w.Com, content_size: tuple[int, int] | None = None,
                hdr_scale: float = 1.0) -> tuple[np.ndarray, np.ndarray, bool]:
        """Downscale `tex` (an ID3D11Texture2D) and read back (medium, small, is_hdr).

        `content_size` limits the source to its top-left (width, height) region (WGC frame pools can
        be larger than the captured content).
        """
        desc = texture_desc(tex)
        mode = _FORMAT_MODE.get(desc.Format)
        if mode is None:
            raise w.ComError(w.DXGI_ERROR_UNSUPPORTED, f"desktop format {desc.Format} is not supported")
        width, height = content_size or (desc.Width, desc.Height)
        width, height = min(width, desc.Width), min(height, desc.Height)

        self._ensure_rows(height)
        mw, mh = MEDIUM_SIZE
        params_h = ((width, height), (mw, height), mode, float(hdr_scale))
        if params_h != self._params_h:
            self._update_cb(self.cb_h, *params_h)
            self._params_h = params_h
        params_v = ((mw, height), MEDIUM_SIZE, MODE_LINEAR, 1.0)
        if params_v != self._params_v:
            self._update_cb(self.cb_v, *params_v)
            self._params_v = params_v
        ctx = self.context
        src_srv = self._source_srv(tex, desc)
        try:
            self._dispatch(self.cs_horiz, self.cb_h, src_srv.ptr, (self._rows_uav, None),
                           ((mw + 63) // 64, height))
        finally:
            src_srv.release()
        self._dispatch(self.cs_vert, self.cb_v, self._rows_srv.ptr, self.uav_med, _groups8(MEDIUM_SIZE))
        self._dispatch(self.cs_area, self.cb_small, self.srv_med_lin.ptr, self.uav_small,
                       _groups8(SMALL_SIZE))
        ctx.void(w.CTX_CopyResource, (c_void_p, c_void_p), self.med_stage.ptr, self.med_srgb.ptr)
        ctx.void(w.CTX_CopyResource, (c_void_p, c_void_p), self.small_stage.ptr, self.small_srgb.ptr)
        medium = self._read(self.med_stage, *MEDIUM_SIZE)
        small = self._read(self.small_stage, *SMALL_SIZE)
        return medium, small, mode == MODE_SCRGB

    def _dispatch(self, cs: w.Com, cb: w.Com, srv_ptr: int, uavs: tuple[w.Com, w.Com | None],
                  groups: tuple[int, int]) -> None:
        ctx = self.context
        srvs = (c_void_p * 1)(srv_ptr)
        uav_arr = (c_void_p * 2)(uavs[0].ptr, uavs[1].ptr if uavs[1] is not None else None)
        cbs = (c_void_p * 1)(cb.ptr)
        ctx.void(w.CTX_CSSetShader, (c_void_p, c_void_p, UINT), cs.ptr, None, 0)
        ctx.void(w.CTX_CSSetConstantBuffers, (UINT, UINT, c_void_p), 0, 1, cbs)
        ctx.void(w.CTX_CSSetUnorderedAccessViews, (UINT, UINT, c_void_p, c_void_p), 0, 2, uav_arr, None)
        ctx.void(w.CTX_CSSetShaderResources, (UINT, UINT, c_void_p), 0, 1, srvs)
        ctx.void(w.CTX_Dispatch, (UINT, UINT, UINT), groups[0], groups[1], 1)
        # Unbind, so the next pass can read what this one wrote and no desktop texture stays bound.
        ctx.void(w.CTX_CSSetShaderResources, (UINT, UINT, c_void_p), 0, 1, (c_void_p * 1)())
        no_uavs = (c_void_p * 2)()
        ctx.void(w.CTX_CSSetUnorderedAccessViews, (UINT, UINT, c_void_p, c_void_p), 0, 2, no_uavs, None)

    def _source_srv(self, tex: w.Com, desc: w.D3D11_TEXTURE2D_DESC) -> w.Com:
        if desc.BindFlags & w.D3D11_BIND_SHADER_RESOURCE and desc.MipLevels == 1 and desc.ArraySize == 1:
            return self._srv(tex, keep=False)
        # Not bindable as-is: copy into our own texture first (still on the GPU).
        key = (desc.Width, desc.Height, desc.Format)
        if self._copy_key != key:
            if self._copy_tex is not None:
                self._copy_tex.release()
            self._copy_tex = self._texture(desc.Width, desc.Height, desc.Format, w.D3D11_BIND_SHADER_RESOURCE,
                                           keep=False)
            self._copy_key = key
        self.context.void(w.CTX_CopyResource, (c_void_p, c_void_p), self._copy_tex.ptr, tex.ptr)
        return self._srv(self._copy_tex, keep=False)

    def _read(self, stage: w.Com, width: int, height: int) -> np.ndarray:
        m = w.D3D11_MAPPED_SUBRESOURCE()
        self.context.hr(w.CTX_Map, "Map", (c_void_p, UINT, UINT, UINT, c_void_p),
                        stage.ptr, 0, w.D3D11_MAP_READ, 0, ctypes.byref(m))
        try:
            buf = (ctypes.c_ubyte * (m.RowPitch * height)).from_address(m.pData)
            arr = pack_rgba_rows(buf, width, height, m.RowPitch)
        finally:
            self.context.void(w.CTX_Unmap, (c_void_p, UINT), stage.ptr, 0)
        arr.flags.writeable = False
        return arr

    # ---- test seam: run the same GPU path on an array ------------------------------------------------
    def process_array(self, rgb: np.ndarray, *, hdr: bool = False, hdr_scale: float = 1.0):
        """Upload a synthetic (h, w, 3|4) RGB image and run `process` on it.

        uint8 input is uploaded as B8G8R8A8_UNORM (the usual desktop format, so the channel swizzle is
        exercised); float input as R16G16B16A16_FLOAT (an HDR desktop).
        """
        h, wd = rgb.shape[:2]
        if hdr:
            data = np.ones((h, wd, 4), dtype=np.float16)
            data[..., :3] = rgb[..., :3]
            fmt, pitch = w.DXGI_FORMAT_R16G16B16A16_FLOAT, wd * 8
        else:
            data = np.full((h, wd, 4), 255, dtype=np.uint8)
            data[..., 0], data[..., 1], data[..., 2] = rgb[..., 2], rgb[..., 1], rgb[..., 0]
            fmt, pitch = w.DXGI_FORMAT_B8G8R8A8_UNORM, wd * 4
        data = np.ascontiguousarray(data)
        tex = self._texture(wd, h, fmt, w.D3D11_BIND_SHADER_RESOURCE, init=(data, pitch), keep=False)
        try:
            return self.process(tex, hdr_scale=hdr_scale)
        finally:
            tex.release()

    def close(self) -> None:
        if self.context is not None and self.context.ptr:
            self.context.void(w.CTX_ClearState)
        if self._copy_tex is not None:
            self._copy_tex.release()
            self._copy_tex = None
        w.release_all(self._rows_srv, self._rows_uav, self._rows)
        self._rows = self._rows_uav = self._rows_srv = None
        self._rows_height = 0
        while self._objs:
            self._objs.pop().release()
