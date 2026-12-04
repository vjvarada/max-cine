"""DXGI Desktop Duplication on a D3D11 device created on the adapter that scans out the chosen output.

Duplication only works from the adapter that owns the output. On the hybrid laptop the panel
(`\\\\.\\DISPLAY1`) belongs to the Intel GPU, so the device is made there, not on the NVIDIA GPU.
`DuplicateOutput1` asks for a 16-bit float desktop when the display is in HDR mode and 8-bit BGRA
otherwise; if it is unavailable the 8-bit `DuplicateOutput` is used.
"""

from __future__ import annotations

import ctypes
import time
from typing import Any

from . import _win as w
from ._gpu import GpuDownscaler, texture_desc
from ._loop import Grab, ThreadedSource
from .frame import CaptureConfig, CaptureUnavailable
from .timebase import QpcClock

c_void_p = ctypes.c_void_p
UINT = w.UINT


def select_output(factory: w.Com, config: CaptureConfig) -> tuple[w.OutputInfo, w.Com, w.Com]:
    """Find the configured output. Returns (info, adapter, output); the caller releases the Coms."""
    chosen = None
    seen = []
    for info, adapter, output in w.iter_outputs(factory):
        seen.append(info.device_name)
        if chosen is None and _matches(info, config):
            chosen = (info, adapter, output)
        else:
            w.release_all(output, adapter)
    if chosen is None:
        want = config.device or f"adapter {config.adapter_index} output {config.output_index}"
        if config.device is None and config.adapter_index is None:
            want = "the primary display"
        raise CaptureUnavailable(f"no DXGI output matches {want}; outputs: {', '.join(seen) or 'none'}")
    return chosen


def _matches(info: w.OutputInfo, config: CaptureConfig) -> bool:
    if config.device is not None:
        return same_device(info.device_name, config.device)
    if config.adapter_index is not None:
        return info.adapter_index == config.adapter_index and info.output_index == (config.output_index or 0)
    return info.attached and info.desktop_rect[:2] == (0, 0)


def same_device(a: str, b: str) -> bool:
    r"""Compare GDI device names, tolerating lost shell escaping: `\\.\DISPLAY1` == `DISPLAY1`."""
    return a.rstrip("\\").rsplit("\\", 1)[-1].lower() == b.rstrip("\\").rsplit("\\", 1)[-1].lower()


def hdr_scale_for(info: w.OutputInfo, config: CaptureConfig) -> tuple[float, float]:
    """(SDR white nits, the factor that maps scRGB so SDR white = 1.0)."""
    nits = config.hdr_white_nits or w.sdr_white_nits(info.device_name) or 80.0
    return nits, 80.0 / nits


class DuplicationSource(ThreadedSource):
    backend = "desktop_duplication"

    def __init__(self, config: CaptureConfig | None = None):
        super().__init__(config)
        self._factory = self._adapter = self._adapter3 = self._output = None
        self._device = self._context = self._dup = None
        self._gpu: GpuDownscaler | None = None
        self._clock: QpcClock | None = None
        self._hdr_scale = 1.0
        self._holding_frame = False
        self._fresh = True  # the next image is the first since DuplicateOutput

    def _open(self) -> None:
        w.set_thread_dpi_per_monitor_v2()
        self._clock = QpcClock.calibrated()
        self._factory = w.create_factory()
        info, self._adapter, self._output = select_output(self._factory, self.config)
        self._adapter3 = self._adapter.try_query(w.IID_IDXGIAdapter3)
        self._device, self._context, level = w.create_device(self._adapter)
        self._gpu = GpuDownscaler(self._device, self._context)
        nits, self._hdr_scale = hdr_scale_for(info, self.config)
        self._dup, api = self._duplicate()
        self._fresh = True
        d = w.DXGI_OUTDUPL_DESC()
        self._dup.void(w.DUP_GetDesc, (c_void_p,), ctypes.byref(d))
        rr = d.ModeDesc.RefreshRate
        with self._lock:
            self._info = {
                "device": info.device_name,
                "adapter": info.adapter_name,
                "api": api,
                "feature_level": f"{level >> 12}_{(level >> 8) & 0xF}",
                "mode_size": (d.ModeDesc.Width, d.ModeDesc.Height),
                "desktop_format": d.ModeDesc.Format,
                "refresh_hz": round(rr.Numerator / rr.Denominator, 3) if rr.Denominator else None,
                "rotation": d.Rotation,
                "display_hdr": info.hdr,
                "sdr_white_nits": nits,
                "image_in_system_memory": bool(d.DesktopImageInSystemMemory),
                "present_time": "DXGI LastPresentTime: when the compositor presented, before scan-out",
            }

    def _duplicate(self) -> tuple[w.Com, str]:
        """IDXGIOutput5::DuplicateOutput1 (float16 allowed) or IDXGIOutput1::DuplicateOutput (8-bit)."""
        errors = []
        out5 = self._output.try_query(w.IID_IDXGIOutput5)
        if out5 is not None:
            fmts = [w.DXGI_FORMAT_B8G8R8A8_UNORM]
            if self.config.allow_hdr:
                fmts.insert(0, w.DXGI_FORMAT_R16G16B16A16_FLOAT)
            arr = (UINT * len(fmts))(*fmts)
            try:
                dup = out5.out(w.OUTPUT_DuplicateOutput1, "DuplicateOutput1",
                               (c_void_p, UINT, UINT, c_void_p), self._device.ptr, 0, len(fmts), arr)
                return dup, "DuplicateOutput1"
            except w.ComError as e:
                errors.append(str(e))
            finally:
                out5.release()
        out1 = self._output.query(w.IID_IDXGIOutput1, "QueryInterface(IDXGIOutput1)")
        try:
            return out1.out(w.OUTPUT_DuplicateOutput, "DuplicateOutput", (c_void_p,), self._device.ptr), \
                "DuplicateOutput"
        except w.ComError as e:
            errors.append(str(e))
            hint = ""
            if e.hresult == w.DXGI_ERROR_UNSUPPORTED:
                hint = " (the device is not on the adapter that scans out this output, or no desktop)"
            elif e.hresult == w.E_ACCESSDENIED:
                hint = " (secure desktop, a locked session, or no interactive desktop)"
            raise CaptureUnavailable("; ".join(errors) + hint) from e
        finally:
            out1.release()

    def _grab(self, timeout_ms: int) -> Grab | None:
        try:
            return self._grab_once(timeout_ms)
        except w.ComError as e:
            if e.hresult != w.DXGI_ERROR_ACCESS_LOST:
                raise
        # Mode change, secure desktop, a full-screen app or another GPU client: the duplication is
        # invalid. Re-create just the duplication, at once; a failure here goes to the full reopen.
        self._count("access_lost")
        self._holding_frame = False
        self._dup.release()
        self._dup, _ = self._duplicate()
        self._fresh = True
        return None

    def _grab_once(self, timeout_ms: int) -> Grab | None:
        info = w.DXGI_OUTDUPL_FRAME_INFO()
        res = c_void_p()
        if self._holding_frame:
            self._release_frame()
        hr = self._dup.try_hr(w.DUP_AcquireNextFrame, (UINT, c_void_p, c_void_p),
                              timeout_ms, ctypes.byref(info), ctypes.byref(res))
        if hr == w.DXGI_ERROR_WAIT_TIMEOUT:
            self._count("timeouts")
            return None
        if hr & 0x80000000:
            raise w.ComError(hr, "AcquireNextFrame")
        acquired = time.perf_counter_ns()
        self._holding_frame = True
        resource = w.Com(res.value) if res.value else None
        try:
            if info.LastPresentTime == 0 or resource is None:
                self._count("pointer_only")
                return None  # only the pointer moved: no new desktop image
            initial, self._fresh = self._fresh, False
            tex = resource.query(w.IID_ID3D11Texture2D, "QueryInterface(ID3D11Texture2D)")
            try:
                d = texture_desc(tex)
                medium, small, hdr = self._gpu.process(tex, hdr_scale=self._hdr_scale)
            finally:
                tex.release()
        finally:
            if resource is not None:
                resource.release()
            self._release_frame()
        return Grab(
            medium=medium,
            small=small,
            present_ns=self._clock.ticks_to_perf_ns(info.LastPresentTime),
            source_size=(d.Width, d.Height),
            hdr=hdr,
            acquired_ns=acquired,
            missed=max(0, info.AccumulatedFrames - 1),
            protected=bool(info.ProtectedContentMaskedOut),
            initial=initial,
        )

    def _release_frame(self) -> None:
        self._holding_frame = False
        hr = self._dup.try_hr(w.DUP_ReleaseFrame)
        if hr & 0x80000000 and hr != w.DXGI_ERROR_INVALID_CALL:
            raise w.ComError(hr, "ReleaseFrame")

    def _memory(self) -> dict[str, Any]:
        with self._lock:
            if self._adapter3 is None:
                return {}
            local, nonlocal_ = w.adapter_memory(self._adapter3)
        return {"gpu_local_bytes": local, "gpu_nonlocal_bytes": nonlocal_}

    def _close(self) -> None:
        if self._dup is not None and self._holding_frame:
            try:
                self._release_frame()
            except w.ComError:
                pass
        if self._gpu is not None:
            self._gpu.close()
            self._gpu = None
        with self._lock:
            adapter3, self._adapter3 = self._adapter3, None
        w.release_all(self._dup, self._context, self._device, self._output, adapter3, self._adapter,
                      self._factory)
        self._factory = self._adapter = self._output = None
        self._device = self._context = self._dup = None
