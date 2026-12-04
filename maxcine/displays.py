"""Enumerate Windows display outputs and resolve the TV / projector roles from the config.

Uses the display-configuration API (QueryDisplayConfig, DisplayConfigGetDeviceInfo) through ctypes,
so it adds no dependency. Read-only: it never changes a display, driver or BIOS setting.
"""

from __future__ import annotations

import ctypes
import sys
from ctypes import wintypes
from dataclasses import asdict, dataclass
from typing import Any

IGNORED_ADAPTER_MARKERS = ("parsec",)

_TECH = {
    0: "vga",
    1: "svideo",
    2: "composite",
    3: "component",
    4: "dvi",
    5: "hdmi",
    6: "lvds",
    8: "d_jpn",
    9: "sdi",
    10: "displayport",
    11: "displayport_embedded",
    12: "udi",
    13: "udi_embedded",
    14: "sdtv_dongle",
    15: "miracast",
    16: "indirect_wired",
    17: "indirect_virtual",
    0x80000000: "internal",
}
_INTERNAL = {"internal", "displayport_embedded", "udi_embedded", "lvds"}
_ROTATION = {1: 0, 2: 90, 3: 180, 4: 270}


class DisplayError(LookupError):
    """A role matched no output, or matched more than one."""


@dataclass(frozen=True)
class Output:
    device_name: str  # Windows GDI name, DISPLAY2 on the desktop
    edid_name: str  # monitor friendly name from EDID, may be empty
    manufacturer: str  # 3-letter EDID PNP id, e.g. BNQ
    connector: str  # hdmi, displayport, displayport_embedded, internal, ...
    adapter_luid: str  # "high:low" hex
    adapter_name: str
    bounds: tuple[int, int, int, int]  # left, top, width, height in physical pixels
    native_resolution: tuple[int, int]  # as reported by the target preferred mode
    refresh_hz: float
    rotation: int  # degrees: 0, 90, 180, 270
    dpi_scale: float  # 1.0 = 100%
    scaled_bounds: tuple[int, int, int, int]  # bounds divided by dpi_scale (what a DPI-unaware app sees)

    @property
    def is_internal(self) -> bool:
        return self.connector in _INTERNAL

    @property
    def role_hint(self) -> str:
        if self.is_internal:
            return "internal panel: likely the TV stand-in"
        return "external output: likely the projector"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# --- ctypes structures (wingdi.h) -------------------------------------------------------------


class _LUID(ctypes.Structure):
    _fields_ = [("Low", wintypes.DWORD), ("High", wintypes.LONG)]


class _Rational(ctypes.Structure):
    _fields_ = [("Numerator", wintypes.UINT), ("Denominator", wintypes.UINT)]


class _SourceInfo(ctypes.Structure):
    _fields_ = [
        ("adapterId", _LUID),
        ("id", wintypes.UINT),
        ("modeInfoIdx", wintypes.UINT),
        ("statusFlags", wintypes.UINT),
    ]


class _TargetInfo(ctypes.Structure):
    _fields_ = [
        ("adapterId", _LUID),
        ("id", wintypes.UINT),
        ("modeInfoIdx", wintypes.UINT),
        ("outputTechnology", wintypes.UINT),
        ("rotation", wintypes.UINT),
        ("scaling", wintypes.UINT),
        ("refreshRate", _Rational),
        ("scanLineOrdering", wintypes.UINT),
        ("targetAvailable", wintypes.BOOL),
        ("statusFlags", wintypes.UINT),
    ]


class _PathInfo(ctypes.Structure):
    _fields_ = [("sourceInfo", _SourceInfo), ("targetInfo", _TargetInfo), ("flags", wintypes.UINT)]


class _SourceMode(ctypes.Structure):
    _fields_ = [
        ("width", wintypes.UINT),
        ("height", wintypes.UINT),
        ("pixelFormat", wintypes.UINT),
        ("x", wintypes.LONG),
        ("y", wintypes.LONG),
    ]


class _VideoSignal(ctypes.Structure):
    _fields_ = [
        ("pixelRate", ctypes.c_uint64),
        ("hSyncFreq", _Rational),
        ("vSyncFreq", _Rational),
        ("activeCx", wintypes.UINT),
        ("activeCy", wintypes.UINT),
        ("totalCx", wintypes.UINT),
        ("totalCy", wintypes.UINT),
        ("videoStandard", wintypes.UINT),
        ("scanLineOrdering", wintypes.UINT),
    ]


class _ModeUnion(ctypes.Union):
    _fields_ = [("target", _VideoSignal), ("source", _SourceMode)]


class _ModeInfo(ctypes.Structure):
    _fields_ = [("infoType", wintypes.UINT), ("id", wintypes.UINT), ("adapterId", _LUID), ("u", _ModeUnion)]


class _Header(ctypes.Structure):
    _fields_ = [("type", wintypes.UINT), ("size", wintypes.UINT), ("adapterId", _LUID), ("id", wintypes.UINT)]


class _SourceName(ctypes.Structure):
    _fields_ = [("header", _Header), ("viewGdiDeviceName", wintypes.WCHAR * 32)]


class _TargetName(ctypes.Structure):
    _fields_ = [
        ("header", _Header),
        ("flags", wintypes.UINT),
        ("outputTechnology", wintypes.UINT),
        ("edidManufactureId", wintypes.WORD),
        ("edidProductCodeId", wintypes.WORD),
        ("connectorInstance", wintypes.UINT),
        ("monitorFriendlyDeviceName", wintypes.WCHAR * 64),
        ("monitorDevicePath", wintypes.WCHAR * 128),
    ]


class _PreferredMode(ctypes.Structure):
    _fields_ = [
        ("header", _Header),
        ("width", wintypes.UINT),
        ("height", wintypes.UINT),
        ("targetMode", _VideoSignal),
    ]


class _DisplayDevice(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("DeviceName", wintypes.WCHAR * 32),
        ("DeviceString", wintypes.WCHAR * 128),
        ("StateFlags", wintypes.DWORD),
        ("DeviceID", wintypes.WCHAR * 128),
        ("DeviceKey", wintypes.WCHAR * 128),
    ]


class _MonitorInfoEx(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("rcMonitor", wintypes.RECT),
        ("rcWork", wintypes.RECT),
        ("dwFlags", wintypes.DWORD),
        ("szDevice", wintypes.WCHAR * 32),
    ]


_QDC_ONLY_ACTIVE_PATHS = 2
_MODE_SOURCE, _MODE_TARGET = 1, 2
_GET_SOURCE_NAME, _GET_TARGET_NAME, _GET_PREFERRED_MODE = 1, 2, 3


def _header(struct, kind: int, luid: _LUID, ident: int) -> None:
    struct.header.type = kind
    struct.header.size = ctypes.sizeof(struct)
    struct.header.adapterId = luid
    struct.header.id = ident


def _pnp_id(code: int) -> str:
    # EDID packs three 5-bit letters, stored byte-swapped relative to the Windows WORD.
    code = ((code & 0xFF) << 8) | (code >> 8)
    return "".join(chr(((code >> s) & 0x1F) + 64) for s in (10, 5, 0))


def _monitor_info() -> dict[str, tuple[float, tuple[int, int, int, int]]]:
    """Map device name -> (scale factor, desktop bounds), per monitor. Bounds include rotation."""
    user32, shcore = ctypes.windll.user32, ctypes.windll.shcore
    result: dict[str, tuple[float, tuple[int, int, int, int]]] = {}
    proc = ctypes.WINFUNCTYPE(
        wintypes.BOOL, wintypes.HMONITOR, wintypes.HDC, ctypes.POINTER(wintypes.RECT), wintypes.LPARAM
    )

    def callback(hmon, _hdc, _rect, _lparam):
        info = _MonitorInfoEx()
        info.cbSize = ctypes.sizeof(info)
        user32.GetMonitorInfoW(hmon, ctypes.byref(info))
        dx, dy = wintypes.UINT(), wintypes.UINT()
        if shcore.GetDpiForMonitor(hmon, 0, ctypes.byref(dx), ctypes.byref(dy)) == 0:
            r = info.rcMonitor
            result[info.szDevice] = (dx.value / 96.0, (r.left, r.top, r.right - r.left, r.bottom - r.top))
        return True

    user32.EnumDisplayMonitors(None, None, proc(callback), 0)
    return result


def _adapter_string(device_name: str) -> str:
    """The GPU name (DeviceString) of the adapter that owns this display source."""
    dev = _DisplayDevice()
    dev.cb = ctypes.sizeof(dev)
    i = 0
    while ctypes.windll.user32.EnumDisplayDevicesW(None, i, ctypes.byref(dev), 0):
        if dev.DeviceName.casefold() == device_name.casefold():
            return dev.DeviceString
        i += 1
    return ""


def enumerate_outputs() -> list[Output]:
    """Return every active output except those on ignored (virtual) adapters. Windows only."""
    if sys.platform != "win32":
        raise OSError("display enumeration needs Windows")
    user32 = ctypes.windll.user32
    try:  # per-monitor-v2: bounds come back as physical pixels
        user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except (AttributeError, OSError):
        pass

    n_paths, n_modes = wintypes.UINT(), wintypes.UINT()
    if user32.GetDisplayConfigBufferSizes(
        _QDC_ONLY_ACTIVE_PATHS, ctypes.byref(n_paths), ctypes.byref(n_modes)
    ):
        raise OSError("GetDisplayConfigBufferSizes failed")
    paths = (_PathInfo * n_paths.value)()
    modes = (_ModeInfo * n_modes.value)()
    if user32.QueryDisplayConfig(
        _QDC_ONLY_ACTIVE_PATHS, ctypes.byref(n_paths), paths, ctypes.byref(n_modes), modes, None
    ):
        raise OSError("QueryDisplayConfig failed")

    monitors = _monitor_info()
    outputs: list[Output] = []
    for path in paths[: n_paths.value]:
        src_luid, tgt = path.sourceInfo.adapterId, path.targetInfo

        sname = _SourceName()
        _header(sname, _GET_SOURCE_NAME, src_luid, path.sourceInfo.id)
        user32.DisplayConfigGetDeviceInfo(ctypes.byref(sname))
        device = sname.viewGdiDeviceName
        adapter = _adapter_string(device)
        if any(m in adapter.lower() for m in IGNORED_ADAPTER_MARKERS):
            continue

        tname = _TargetName()
        _header(tname, _GET_TARGET_NAME, tgt.adapterId, tgt.id)
        user32.DisplayConfigGetDeviceInfo(ctypes.byref(tname))

        pref = _PreferredMode()
        _header(pref, _GET_PREFERRED_MODE, tgt.adapterId, tgt.id)
        has_pref = user32.DisplayConfigGetDeviceInfo(ctypes.byref(pref)) == 0

        # modeInfoIdx is only valid for non-virtual-mode-aware paths; search by (type, adapter, id).
        src_mode = next(
            (
                m.u.source
                for m in modes[: n_modes.value]
                if m.infoType == _MODE_SOURCE
                and m.id == path.sourceInfo.id
                and m.adapterId.Low == src_luid.Low
                and m.adapterId.High == src_luid.High
            ),
            None,
        )
        if src_mode is None:
            continue
        # The source mode ignores rotation; the monitor rect is the real desktop bounds.
        scale, rect = monitors.get(device, (1.0, (src_mode.x, src_mode.y, src_mode.width, src_mode.height)))
        left, top, w, h = rect
        rate = tgt.refreshRate
        native = (pref.width, pref.height) if has_pref and pref.width else (w, h)
        outputs.append(
            Output(
                device_name=device,
                edid_name=tname.monitorFriendlyDeviceName,
                manufacturer=_pnp_id(tname.edidManufactureId) if tname.edidManufactureId else "",
                connector=_TECH.get(tgt.outputTechnology, f"unknown_{tgt.outputTechnology}"),
                adapter_luid=f"{src_luid.High:x}:{src_luid.Low:x}",
                adapter_name=adapter,
                bounds=(left, top, w, h),
                native_resolution=native,
                refresh_hz=round(rate.Numerator / rate.Denominator, 2) if rate.Denominator else 0.0,
                rotation=_ROTATION.get(tgt.rotation, 0),
                dpi_scale=round(scale, 2),
                scaled_bounds=(round(left / scale), round(top / scale), round(w / scale), round(h / scale)),
            )
        )
    return sorted(outputs, key=lambda o: o.device_name)


def role_matches(match: dict[str, str], output: Output) -> bool:
    """True when every given key (edid_name, connector, device_name) equals the output's, ignoring case."""
    fields = {"edid_name": output.edid_name, "connector": output.connector, "device_name": output.device_name}
    return bool(match) and all(fields[k].casefold() == v.casefold() for k, v in match.items())


def resolve_role(config: dict[str, Any], role: str, outputs: list[Output] | None = None) -> Output:
    """Return the one output that the config's display_roles[role] selects.

    Raises DisplayError on no match or an ambiguous match. Pass `outputs` to use a fake enumeration.
    """
    if role not in ("tv", "projector"):
        raise ValueError(f"unknown role {role!r}")
    match = config["display_roles"][role]
    found = [o for o in (enumerate_outputs() if outputs is None else outputs) if role_matches(match, o)]
    if not found:
        raise DisplayError(f"no output matches {role} {match}")
    if len(found) > 1:
        raise DisplayError(f"{role} {match} is ambiguous: {[o.device_name for o in found]}")
    return found[0]
