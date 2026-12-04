"""Windows.Graphics.Capture fallback, with the cursor and the yellow capture border turned off.

Used when Desktop Duplication cannot run (for example the device is on another GPU than the output,
which WGC handles with a cross-adapter copy), or when `CaptureConfig(force_fallback=True)`.
The WinRT objects are driven through their ABI vtables with ctypes, so there is no extra dependency,
and the captured surface is handed to the same GPU downscaler as Desktop Duplication: the full frame
never leaves the GPU.

The frame pool is free-threaded and polled with `TryGetNextFrame`; with no FrameArrived delegate there
is no COM callback into Python. Polling sleeps 1 ms between tries, which bounds the added delay.
"""

from __future__ import annotations

import ctypes
import time
from typing import Any

from . import _win as w
from ._gpu import GpuDownscaler
from ._loop import Grab, ThreadedSource
from .duplication import hdr_scale_for, select_output
from .frame import CaptureConfig, CaptureUnavailable
from .timebase import QpcClock

c_void_p = ctypes.c_void_p

_PIXEL_BGRA8 = 87  # DirectXPixelFormat.B8G8R8A8UIntNormalized
_PIXEL_FP16 = 10  # DirectXPixelFormat.R16G16B16A16Float
_BUFFERS = 2
_POLL_S = 0.001


class WgcSource(ThreadedSource):
    backend = "windows_graphics_capture"

    def __init__(self, config: CaptureConfig | None = None, *, fallback_reason: str | None = None):
        super().__init__(config)
        self._fallback_reason = fallback_reason
        self._ro_init = False
        self._adapter = self._adapter3 = None
        self._device = self._context = self._rt_device = None
        self._item = self._pool = self._session = None
        self._gpu: GpuDownscaler | None = None
        self._clock: QpcClock | None = None
        self._pool_size = (0, 0)
        self._pixel = _PIXEL_BGRA8
        self._hdr_scale = 1.0
        self._fresh = True

    def _open(self) -> None:
        w.set_thread_dpi_per_monitor_v2()
        self._ro_init = w.ro_initialize_mta()
        self._clock = QpcClock.calibrated()
        factory = w.create_factory()
        try:
            info, self._adapter, output = select_output(factory, self.config)
            output.release()
        finally:
            factory.release()
        if not info.hmonitor:
            raise CaptureUnavailable(f"{info.device_name} has no monitor handle")
        self._adapter3 = self._adapter.try_query(w.IID_IDXGIAdapter3)
        self._device, self._context, level = w.create_device(self._adapter)
        w.set_multithread_protected(self._device)
        self._gpu = GpuDownscaler(self._device, self._context)
        self._rt_device = w.winrt_device(self._device)
        nits, self._hdr_scale = hdr_scale_for(info, self.config)
        self._pixel = _PIXEL_FP16 if (info.hdr and self.config.allow_hdr) else _PIXEL_BGRA8

        try:
            interop = w.activation_factory("Windows.Graphics.Capture.GraphicsCaptureItem",
                                           w.IID_IGraphicsCaptureItemInterop)
        except w.ComError as e:
            raise CaptureUnavailable(f"Windows.Graphics.Capture is not available: {e}") from e
        try:
            self._item = interop.out(w.ITEMINTEROP_CreateForMonitor, "CreateForMonitor", (c_void_p, c_void_p),
                                     c_void_p(info.hmonitor), ctypes.byref(w.IID_IGraphicsCaptureItem))
        finally:
            interop.release()
        size = w.SizeInt32()
        self._item.hr(w.ITEM_get_Size, "GraphicsCaptureItem.Size", (c_void_p,), ctypes.byref(size))

        statics = w.activation_factory("Windows.Graphics.Capture.Direct3D11CaptureFramePool",
                                       w.IID_IDirect3D11CaptureFramePoolStatics2)
        try:
            self._pool = statics.out(w.POOLSTATICS2_CreateFreeThreaded, "CreateFreeThreaded",
                                     (c_void_p, ctypes.c_int32, ctypes.c_int32, w.SizeInt32),
                                     self._rt_device.ptr, self._pixel, _BUFFERS, size)
        finally:
            statics.release()
        self._pool_size = (size.Width, size.Height)
        self._session = self._pool.out(w.POOL_CreateCaptureSession, "CreateCaptureSession", (c_void_p,),
                                       self._item.ptr)
        cursor = self._set_flag(w.IID_IGraphicsCaptureSession2, w.SESSION2_put_IsCursorCaptureEnabled)
        border = self._set_flag(w.IID_IGraphicsCaptureSession3, w.SESSION3_put_IsBorderRequired)
        self._session.hr(w.SESSION_StartCapture, "StartCapture")
        self._fresh = True
        with self._lock:
            self._info = {
                "device": info.device_name,
                "adapter": info.adapter_name,
                "api": "Windows.Graphics.Capture",
                "feature_level": f"{level >> 12}_{(level >> 8) & 0xF}",
                "mode_size": self._pool_size,
                "pixel_format": "R16G16B16A16Float" if self._pixel == _PIXEL_FP16 else "B8G8R8A8UNorm",
                "display_hdr": info.hdr,
                "sdr_white_nits": nits,
                "cursor_off": cursor,
                "border_off": border,
                "fallback_reason": self._fallback_reason,
                "present_time": "WGC SystemRelativeTime: the compositor's target display time; it can be "
                "later than when the frame reaches us, so present-to-available can be negative",
            }

    def _set_flag(self, iid: w.GUID, index: int) -> str:
        """Set a session boolean to false. Returns 'yes', or why the OS did not allow it."""
        iface = self._session.try_query(iid)
        if iface is None:
            return "unsupported (older Windows)"
        try:
            hr = iface.try_hr(index, (ctypes.c_ubyte,), 0)
        finally:
            iface.release()
        return "yes" if hr < 0x80000000 else f"refused (HRESULT 0x{hr:08X})"

    def _grab(self, timeout_ms: int) -> Grab | None:
        deadline = time.perf_counter() + timeout_ms / 1000.0
        frame = self._next_frame()
        while frame is None:
            if time.perf_counter() >= deadline or self._stop.is_set():
                self._count("timeouts")
                return None
            time.sleep(_POLL_S)
            frame = self._next_frame()
        acquired = time.perf_counter_ns()
        initial, self._fresh = self._fresh, False
        missed = 0
        surface = access = tex = None
        try:
            while True:  # drain to the newest queued frame
                newer = self._next_frame()
                if newer is None:
                    break
                w.close_winrt(frame)
                frame = newer
                missed += 1
            size = w.SizeInt32()
            frame.hr(w.FRAME_get_ContentSize, "ContentSize", (c_void_p,), ctypes.byref(size))
            when = ctypes.c_int64()
            frame.hr(w.FRAME_get_SystemRelativeTime, "SystemRelativeTime", (c_void_p,), ctypes.byref(when))
            surface = frame.out(w.FRAME_get_Surface, "Surface")
            access = surface.query(w.IID_IDirect3DDxgiInterfaceAccess, "QueryInterface(DxgiInterfaceAccess)")
            tex = access.out(w.DXGIACCESS_GetInterface, "GetInterface(ID3D11Texture2D)", (c_void_p,),
                             ctypes.byref(w.IID_ID3D11Texture2D))
            content = (size.Width, size.Height)
            medium, small, hdr = self._gpu.process(tex, content_size=content, hdr_scale=self._hdr_scale)
        finally:
            w.release_all(tex, access, surface)
            w.close_winrt(frame)
        if content != self._pool_size and content[0] > 0 and content[1] > 0:
            self._recreate(content)
        return Grab(
            medium=medium,
            small=small,
            present_ns=self._clock.hns_to_perf_ns(when.value) if when.value else None,
            source_size=content,
            hdr=hdr,
            acquired_ns=acquired,
            missed=missed,
            initial=initial,
        )

    def _next_frame(self) -> w.Com | None:
        return self._pool.out_or_none(w.POOL_TryGetNextFrame, "TryGetNextFrame")

    def _recreate(self, size: tuple[int, int]) -> None:
        """The captured display changed size: resize the frame pool."""
        self._pool.hr(w.POOL_Recreate, "Recreate", (c_void_p, ctypes.c_int32, ctypes.c_int32, w.SizeInt32),
                      self._rt_device.ptr, self._pixel, _BUFFERS, w.SizeInt32(*size))
        self._pool_size = size
        with self._lock:
            self._info["mode_size"] = size

    def _memory(self) -> dict[str, Any]:
        with self._lock:
            if self._adapter3 is None:
                return {}
            local, nonlocal_ = w.adapter_memory(self._adapter3)
        return {"gpu_local_bytes": local, "gpu_nonlocal_bytes": nonlocal_}

    def _close(self) -> None:
        w.close_winrt(self._session)
        w.close_winrt(self._pool)
        self._session = self._pool = None
        w.release_all(self._item, self._rt_device)
        self._item = self._rt_device = None
        if self._gpu is not None:
            self._gpu.close()
            self._gpu = None
        with self._lock:
            adapter3, self._adapter3 = self._adapter3, None
        w.release_all(self._context, self._device, adapter3, self._adapter)
        self._device = self._context = self._adapter = None
        if self._ro_init:
            w.ro_uninitialize()
            self._ro_init = False
