"""Thin ctypes layer over DXGI, D3D11 and WinRT COM. Windows only; imported lazily by the backends.

Vtable indices and IIDs were taken from the Windows SDK 10.0.22621 headers (`d3d11.h`, `dxgi1_2.h` ..
`dxgi1_6.h`, `windows.graphics.capture.h`, `Windows.Graphics.Capture.Interop.h`). Each index below names
its method so a reviewer can check it against the header's `...Vtbl` struct.
"""

from __future__ import annotations

import ctypes
import functools
import struct
import uuid
from ctypes import wintypes
from dataclasses import dataclass

HRESULT = ctypes.c_long
c_void_p = ctypes.c_void_p
UINT = ctypes.c_uint

_dxgi = ctypes.WinDLL("dxgi")
_d3d11 = ctypes.WinDLL("d3d11")
_user32 = ctypes.WinDLL("user32")
_kernel32 = ctypes.WinDLL("kernel32")

# ---- HRESULTs we branch on -------------------------------------------------------------------------
DXGI_ERROR_INVALID_CALL = 0x887A0001
DXGI_ERROR_NOT_FOUND = 0x887A0002
DXGI_ERROR_UNSUPPORTED = 0x887A0004
DXGI_ERROR_DEVICE_REMOVED = 0x887A0005
DXGI_ERROR_ACCESS_LOST = 0x887A0026
DXGI_ERROR_WAIT_TIMEOUT = 0x887A0027
DXGI_ERROR_SESSION_DISCONNECTED = 0x887A0028
E_ACCESSDENIED = 0x80070005
RPC_E_CHANGED_MODE = 0x80010106

# ---- Formats and flags --------------------------------------------------------------------------------
DXGI_FORMAT_R32G32B32A32_FLOAT = 2
DXGI_FORMAT_R16G16B16A16_FLOAT = 10
DXGI_FORMAT_R10G10B10A2_UNORM = 24
DXGI_FORMAT_R8G8B8A8_UNORM = 28
DXGI_FORMAT_R8G8B8A8_UNORM_SRGB = 29
DXGI_FORMAT_B8G8R8A8_UNORM = 87
DXGI_FORMAT_B8G8R8A8_UNORM_SRGB = 91

D3D11_USAGE_DEFAULT = 0
D3D11_USAGE_IMMUTABLE = 1
D3D11_USAGE_STAGING = 3
D3D11_BIND_CONSTANT_BUFFER = 0x4
D3D11_BIND_SHADER_RESOURCE = 0x8
D3D11_BIND_UNORDERED_ACCESS = 0x80
D3D11_CPU_ACCESS_READ = 0x20000
D3D11_MAP_READ = 1
D3D11_SDK_VERSION = 7
D3D11_CREATE_DEVICE_BGRA_SUPPORT = 0x20
D3D_DRIVER_TYPE_UNKNOWN = 0
D3D_DRIVER_TYPE_HARDWARE = 1
D3D_DRIVER_TYPE_WARP = 5
D3D_FEATURE_LEVEL_11_0 = 0xB000
D3D_FEATURE_LEVEL_11_1 = 0xB100

DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020 = 12

# ---- IIDs (from the SDK headers) -------------------------------------------------------------------


class GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", ctypes.c_ulong),
        ("Data2", ctypes.c_ushort),
        ("Data3", ctypes.c_ushort),
        ("Data4", ctypes.c_ubyte * 8),
    ]


def guid(text: str) -> GUID:
    return GUID.from_buffer_copy(uuid.UUID(text).bytes_le)


IID_IDXGIFactory1 = guid("770aae78-f26f-4dba-a829-253c83d1b387")
IID_IDXGIAdapter1 = guid("29038f61-3839-4626-91fd-086879011a05")
IID_IDXGIAdapter3 = guid("645967a4-1392-4310-a798-8053ce3e93fd")
IID_IDXGIOutput1 = guid("00cddea8-939b-4b83-a340-a685226666cc")
IID_IDXGIOutput5 = guid("80a07424-ab52-42eb-833c-0c42fd282d98")
IID_IDXGIOutput6 = guid("068346e8-aaec-4b84-add7-137f513f77a1")
IID_IDXGIDevice = guid("54ec77fa-1377-44e6-8c32-88fd5f44c84c")
IID_ID3D11Texture2D = guid("6f15aaf2-d208-4e89-9ab4-489535d34f9c")
IID_ID3D11Multithread = guid("9b7e4e00-342c-4106-a19f-4f2704f689f0")
IID_IClosable = guid("30d5a829-7fa4-4026-83bb-d75bae4ea99e")
IID_IDirect3DDevice = guid("a37624ab-8d5f-4650-9d3e-9eae3d9bc670")
IID_IDirect3DDxgiInterfaceAccess = guid("a9b3d012-3df2-4ee3-b8d1-8695f457d3c1")
IID_IGraphicsCaptureItemInterop = guid("3628e81b-3cac-4c60-b7f4-23ce0e0c3356")
IID_IGraphicsCaptureItem = guid("79c3f95b-31f7-4ec2-a464-632ef5d30760")
IID_IDirect3D11CaptureFramePoolStatics2 = guid("589b103f-6bbc-5df5-a991-02e28b3b66d5")
IID_IGraphicsCaptureSession2 = guid("2c39ae40-7d2e-5044-804e-8b6799d4cf9e")
IID_IGraphicsCaptureSession3 = guid("f2cdd966-22ae-5ea1-9596-3a289344c3be")


class ComError(OSError):
    """A failed HRESULT. `hresult` is the unsigned 32-bit code."""

    def __init__(self, hresult: int, what: str):
        self.hresult = hresult & 0xFFFFFFFF
        super().__init__(f"{what} failed: HRESULT 0x{self.hresult:08X}")


def check(hr: int, what: str) -> None:
    if hr < 0:
        raise ComError(hr, what)


@functools.lru_cache(maxsize=256)
def _proto(restype, argtypes: tuple):
    return ctypes.WINFUNCTYPE(restype, c_void_p, *argtypes)


class Com:
    """An owned COM interface pointer. `release()` drops the reference; it is safe to call twice."""

    __slots__ = ("ptr",)

    def __init__(self, ptr: int | None):
        if not ptr:
            raise ValueError("null COM pointer")
        self.ptr = int(ptr)

    def _fn(self, index: int, restype, argtypes: tuple):
        vtbl = ctypes.cast(self.ptr, ctypes.POINTER(ctypes.POINTER(c_void_p)))[0]
        return _proto(restype, argtypes)(vtbl[index])

    def hr(self, index: int, what: str, argtypes: tuple = (), *args) -> int:
        """Call a method that returns an HRESULT; raise ComError on failure, return the HRESULT."""
        hr = self._fn(index, HRESULT, argtypes)(self.ptr, *args)
        check(hr, what)
        return hr

    def try_hr(self, index: int, argtypes: tuple = (), *args) -> int:
        """Call a method that returns an HRESULT and hand the raw value back (unsigned)."""
        return self._fn(index, HRESULT, argtypes)(self.ptr, *args) & 0xFFFFFFFF

    def void(self, index: int, argtypes: tuple = (), *args) -> None:
        self._fn(index, None, argtypes)(self.ptr, *args)

    def out(self, index: int, what: str, argtypes: tuple = (), *args) -> Com:
        """Call a method whose last parameter is an interface out-pointer and wrap the result."""
        p = c_void_p()
        self.hr(index, what, argtypes + (c_void_p,), *args, ctypes.byref(p))
        return Com(p.value)

    def out_or_none(self, index: int, what: str, argtypes: tuple = (), *args) -> Com | None:
        p = c_void_p()
        self.hr(index, what, argtypes + (c_void_p,), *args, ctypes.byref(p))
        return Com(p.value) if p.value else None

    def query(self, iid: GUID, what: str = "QueryInterface") -> Com:
        return self.out(0, what, (c_void_p,), ctypes.byref(iid))

    def try_query(self, iid: GUID) -> Com | None:
        p = c_void_p()
        hr = self._fn(0, HRESULT, (c_void_p, c_void_p))(self.ptr, ctypes.byref(iid), ctypes.byref(p))
        return Com(p.value) if hr >= 0 and p.value else None

    def release(self) -> None:
        if self.ptr:
            self._fn(2, ctypes.c_ulong, ())(self.ptr)
            self.ptr = 0


def release_all(*objs: Com | None) -> None:
    for o in objs:
        if o is not None:
            o.release()


# ---- Structures ------------------------------------------------------------------------------------


class LUID(ctypes.Structure):
    _fields_ = [("LowPart", wintypes.DWORD), ("HighPart", wintypes.LONG)]


class DXGI_ADAPTER_DESC1(ctypes.Structure):
    _fields_ = [
        ("Description", wintypes.WCHAR * 128),
        ("VendorId", UINT),
        ("DeviceId", UINT),
        ("SubSysId", UINT),
        ("Revision", UINT),
        ("DedicatedVideoMemory", ctypes.c_size_t),
        ("DedicatedSystemMemory", ctypes.c_size_t),
        ("SharedSystemMemory", ctypes.c_size_t),
        ("AdapterLuid", LUID),
        ("Flags", UINT),
    ]


class DXGI_OUTPUT_DESC1(ctypes.Structure):
    _fields_ = [
        ("DeviceName", wintypes.WCHAR * 32),
        ("DesktopCoordinates", wintypes.RECT),
        ("AttachedToDesktop", wintypes.BOOL),
        ("Rotation", UINT),
        ("Monitor", c_void_p),
        ("BitsPerColor", UINT),
        ("ColorSpace", UINT),
        ("RedPrimary", ctypes.c_float * 2),
        ("GreenPrimary", ctypes.c_float * 2),
        ("BluePrimary", ctypes.c_float * 2),
        ("WhitePoint", ctypes.c_float * 2),
        ("MinLuminance", ctypes.c_float),
        ("MaxLuminance", ctypes.c_float),
        ("MaxFullFrameLuminance", ctypes.c_float),
    ]


class DXGI_OUTPUT_DESC(ctypes.Structure):
    _fields_ = DXGI_OUTPUT_DESC1._fields_[:5]


class DXGI_RATIONAL(ctypes.Structure):
    _fields_ = [("Numerator", UINT), ("Denominator", UINT)]


class DXGI_MODE_DESC(ctypes.Structure):
    _fields_ = [
        ("Width", UINT),
        ("Height", UINT),
        ("RefreshRate", DXGI_RATIONAL),
        ("Format", UINT),
        ("ScanlineOrdering", UINT),
        ("Scaling", UINT),
    ]


class DXGI_OUTDUPL_DESC(ctypes.Structure):
    _fields_ = [
        ("ModeDesc", DXGI_MODE_DESC),
        ("Rotation", UINT),
        ("DesktopImageInSystemMemory", wintypes.BOOL),
    ]


class DXGI_OUTDUPL_POINTER_POSITION(ctypes.Structure):
    _fields_ = [("Position", wintypes.POINT), ("Visible", wintypes.BOOL)]


class DXGI_OUTDUPL_FRAME_INFO(ctypes.Structure):
    _fields_ = [
        ("LastPresentTime", ctypes.c_int64),
        ("LastMouseUpdateTime", ctypes.c_int64),
        ("AccumulatedFrames", UINT),
        ("RectsCoalesced", wintypes.BOOL),
        ("ProtectedContentMaskedOut", wintypes.BOOL),
        ("PointerPosition", DXGI_OUTDUPL_POINTER_POSITION),
        ("TotalMetadataBufferSize", UINT),
        ("PointerShapeBufferSize", UINT),
    ]


class DXGI_QUERY_VIDEO_MEMORY_INFO(ctypes.Structure):
    _fields_ = [
        ("Budget", ctypes.c_uint64),
        ("CurrentUsage", ctypes.c_uint64),
        ("AvailableForReservation", ctypes.c_uint64),
        ("CurrentReservation", ctypes.c_uint64),
    ]


class DXGI_SAMPLE_DESC(ctypes.Structure):
    _fields_ = [("Count", UINT), ("Quality", UINT)]


class D3D11_TEXTURE2D_DESC(ctypes.Structure):
    _fields_ = [
        ("Width", UINT),
        ("Height", UINT),
        ("MipLevels", UINT),
        ("ArraySize", UINT),
        ("Format", UINT),
        ("SampleDesc", DXGI_SAMPLE_DESC),
        ("Usage", UINT),
        ("BindFlags", UINT),
        ("CPUAccessFlags", UINT),
        ("MiscFlags", UINT),
    ]


class D3D11_BUFFER_DESC(ctypes.Structure):
    _fields_ = [
        ("ByteWidth", UINT),
        ("Usage", UINT),
        ("BindFlags", UINT),
        ("CPUAccessFlags", UINT),
        ("MiscFlags", UINT),
        ("StructureByteStride", UINT),
    ]


class D3D11_SUBRESOURCE_DATA(ctypes.Structure):
    _fields_ = [("pSysMem", c_void_p), ("SysMemPitch", UINT), ("SysMemSlicePitch", UINT)]


class D3D11_MAPPED_SUBRESOURCE(ctypes.Structure):
    _fields_ = [("pData", c_void_p), ("RowPitch", UINT), ("DepthPitch", UINT)]


class SizeInt32(ctypes.Structure):
    _fields_ = [("Width", ctypes.c_int32), ("Height", ctypes.c_int32)]


# ---- Vtable indices (SDK header order) ------------------------------------------------------------
# IDXGIFactory1
FACTORY_EnumAdapters1 = 12
# IDXGIAdapter / IDXGIAdapter1 / IDXGIAdapter3
ADAPTER_EnumOutputs = 7
ADAPTER_GetDesc1 = 10
ADAPTER_QueryVideoMemoryInfo = 14
# IDXGIOutput .. IDXGIOutput6
OUTPUT_GetDesc = 7
OUTPUT_DuplicateOutput = 22
OUTPUT_DuplicateOutput1 = 26
OUTPUT_GetDesc1 = 27
# IDXGIOutputDuplication
DUP_GetDesc = 7
DUP_AcquireNextFrame = 8
DUP_ReleaseFrame = 14
# ID3D11Device
DEV_CreateBuffer = 3
DEV_CreateTexture2D = 5
DEV_CreateShaderResourceView = 7
DEV_CreateUnorderedAccessView = 8
DEV_CreateComputeShader = 18
# ID3D11DeviceContext
CTX_Map = 14
CTX_Unmap = 15
CTX_Dispatch = 41
CTX_CopyResource = 47
CTX_UpdateSubresource = 48
CTX_CSSetShaderResources = 67
CTX_CSSetUnorderedAccessViews = 68
CTX_CSSetShader = 69
CTX_CSSetConstantBuffers = 71
CTX_ClearState = 110
CTX_Flush = 111
# ID3D11Texture2D
TEX_GetDesc = 10
# ID3D11Multithread
MT_SetMultithreadProtected = 5
# ID3DBlob
BLOB_GetBufferPointer = 3
BLOB_GetBufferSize = 4
# WinRT (IInspectable has 6 slots: 0-2 IUnknown, 3-5 GetIids/GetRuntimeClassName/GetTrustLevel)
CLOSABLE_Close = 6
ITEMINTEROP_CreateForMonitor = 4  # IUnknown-based
ITEM_get_Size = 7
POOLSTATICS2_CreateFreeThreaded = 6
POOL_Recreate = 6
POOL_TryGetNextFrame = 7
POOL_CreateCaptureSession = 10
SESSION_StartCapture = 6
SESSION2_put_IsCursorCaptureEnabled = 7
SESSION3_put_IsBorderRequired = 7
FRAME_get_Surface = 6
FRAME_get_SystemRelativeTime = 7
FRAME_get_ContentSize = 8
DXGIACCESS_GetInterface = 3

# ---- Functions ----------------------------------------------------------------------------------------

_CreateDXGIFactory1 = _dxgi.CreateDXGIFactory1
_CreateDXGIFactory1.restype = HRESULT
_CreateDXGIFactory1.argtypes = [c_void_p, c_void_p]

_D3D11CreateDevice = _d3d11.D3D11CreateDevice
_D3D11CreateDevice.restype = HRESULT
_D3D11CreateDevice.argtypes = [
    c_void_p, UINT, c_void_p, UINT, c_void_p, UINT, UINT, c_void_p, c_void_p, c_void_p,
]

_CreateDirect3D11DeviceFromDXGIDevice = _d3d11.CreateDirect3D11DeviceFromDXGIDevice
_CreateDirect3D11DeviceFromDXGIDevice.restype = HRESULT
_CreateDirect3D11DeviceFromDXGIDevice.argtypes = [c_void_p, c_void_p]

_QueryPerformanceCounter = _kernel32.QueryPerformanceCounter
_QueryPerformanceCounter.argtypes = [ctypes.POINTER(ctypes.c_int64)]
_QueryPerformanceFrequency = _kernel32.QueryPerformanceFrequency
_QueryPerformanceFrequency.argtypes = [ctypes.POINTER(ctypes.c_int64)]


def qpc_ticks() -> int:
    v = ctypes.c_int64()
    _QueryPerformanceCounter(ctypes.byref(v))
    return v.value


def qpc_frequency() -> int:
    v = ctypes.c_int64()
    _QueryPerformanceFrequency(ctypes.byref(v))
    return v.value


def set_thread_dpi_per_monitor_v2() -> None:
    """Make the calling thread per-monitor DPI aware (v2). DuplicateOutput1 requires it."""
    fn = getattr(_user32, "SetThreadDpiAwarenessContext", None)
    if fn is not None:
        fn.restype = c_void_p
        fn.argtypes = [c_void_p]
        fn(c_void_p(-4))  # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2


def create_factory() -> Com:
    p = c_void_p()
    check(_CreateDXGIFactory1(ctypes.byref(IID_IDXGIFactory1), ctypes.byref(p)), "CreateDXGIFactory1")
    return Com(p.value)


def create_device(adapter: Com | None, *, warp: bool = False) -> tuple[Com, Com, int]:
    """Create a D3D11 device (feature level 11.0 or 11.1) on `adapter`, or on WARP, or the default GPU."""
    if adapter is not None:
        driver = D3D_DRIVER_TYPE_UNKNOWN
    else:
        driver = D3D_DRIVER_TYPE_WARP if warp else D3D_DRIVER_TYPE_HARDWARE
    levels = (UINT * 2)(D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0)
    dev, ctx, got = c_void_p(), c_void_p(), UINT()
    check(
        _D3D11CreateDevice(
            adapter.ptr if adapter else None, driver, None, D3D11_CREATE_DEVICE_BGRA_SUPPORT,
            levels, 2, D3D11_SDK_VERSION, ctypes.byref(dev), ctypes.byref(got), ctypes.byref(ctx),
        ),
        "D3D11CreateDevice",
    )
    return Com(dev.value), Com(ctx.value), got.value


def winrt_device(device: Com) -> Com:
    """Wrap a D3D11 device as a WinRT IDirect3DDevice (for Windows.Graphics.Capture)."""
    dxgi_dev = device.query(IID_IDXGIDevice, "QueryInterface(IDXGIDevice)")
    try:
        insp = c_void_p()
        check(
            _CreateDirect3D11DeviceFromDXGIDevice(dxgi_dev.ptr, ctypes.byref(insp)),
            "CreateDirect3D11DeviceFromDXGIDevice",
        )
    finally:
        dxgi_dev.release()
    inspectable = Com(insp.value)
    try:
        return inspectable.query(IID_IDirect3DDevice, "QueryInterface(IDirect3DDevice)")
    finally:
        inspectable.release()


def set_multithread_protected(device: Com) -> None:
    mt = device.try_query(IID_ID3D11Multithread)
    if mt is not None:
        mt._fn(MT_SetMultithreadProtected, wintypes.BOOL, (wintypes.BOOL,))(mt.ptr, True)
        mt.release()


# ---- Adapters and outputs ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OutputInfo:
    """One DXGI output (a display) and the adapter that scans it out."""

    adapter_index: int
    output_index: int
    adapter_name: str
    adapter_luid: tuple[int, int]
    device_name: str
    desktop_rect: tuple[int, int, int, int]  # left, top, right, bottom (physical pixels)
    attached: bool
    rotation: int
    hmonitor: int
    bits_per_color: int
    color_space: int

    @property
    def hdr(self) -> bool:
        return self.color_space == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020


def _enum(com: Com, index: int, i: int, what: str) -> Com | None:
    p = c_void_p()
    hr = com.try_hr(index, (UINT, c_void_p), i, ctypes.byref(p))
    if hr == DXGI_ERROR_NOT_FOUND:
        return None
    if hr & 0x80000000:
        raise ComError(hr, what)
    return Com(p.value)


def iter_outputs(factory: Com):
    """Yield (OutputInfo, adapter Com, output Com). The caller owns and must release both Coms."""
    ai = 0
    while True:
        adapter = _enum(factory, FACTORY_EnumAdapters1, ai, "EnumAdapters1")
        if adapter is None:
            return
        try:
            ad = DXGI_ADAPTER_DESC1()
            adapter.hr(ADAPTER_GetDesc1, "GetDesc1", (c_void_p,), ctypes.byref(ad))
            oi = 0
            while True:
                output = _enum(adapter, ADAPTER_EnumOutputs, oi, "EnumOutputs")
                if output is None:
                    break
                info = _output_info(ai, oi, ad, output)
                adapter._fn(1, ctypes.c_ulong, ())(adapter.ptr)  # AddRef: the caller owns this reference
                yield info, Com(adapter.ptr), output
                oi += 1
        finally:
            adapter.release()
        ai += 1


def _output_info(ai: int, oi: int, ad: DXGI_ADAPTER_DESC1, output: Com) -> OutputInfo:
    out6 = output.try_query(IID_IDXGIOutput6)
    if out6 is not None:
        od = DXGI_OUTPUT_DESC1()
        try:
            out6.hr(OUTPUT_GetDesc1, "GetDesc1", (c_void_p,), ctypes.byref(od))
        finally:
            out6.release()
        bpc, cs = od.BitsPerColor, od.ColorSpace
    else:
        od = DXGI_OUTPUT_DESC()
        output.hr(OUTPUT_GetDesc, "GetDesc", (c_void_p,), ctypes.byref(od))
        bpc, cs = 8, 0
    r = od.DesktopCoordinates
    return OutputInfo(
        adapter_index=ai,
        output_index=oi,
        adapter_name=ad.Description,
        adapter_luid=(ad.AdapterLuid.LowPart, ad.AdapterLuid.HighPart),
        device_name=od.DeviceName,
        desktop_rect=(r.left, r.top, r.right, r.bottom),
        attached=bool(od.AttachedToDesktop),
        rotation=od.Rotation,
        hmonitor=od.Monitor or 0,
        bits_per_color=bpc,
        color_space=cs,
    )


def list_outputs() -> list[OutputInfo]:
    factory = create_factory()
    try:
        infos = []
        for info, adapter, output in iter_outputs(factory):
            infos.append(info)
            release_all(output, adapter)
        return infos
    finally:
        factory.release()


def adapter_memory(adapter3: Com) -> tuple[int, int]:
    """This process's (local, non-local) video memory use on the adapter, in bytes."""
    out = []
    for group in (0, 1):
        info = DXGI_QUERY_VIDEO_MEMORY_INFO()
        adapter3.hr(ADAPTER_QueryVideoMemoryInfo, "QueryVideoMemoryInfo", (UINT, UINT, c_void_p),
                    0, group, ctypes.byref(info))
        out.append(int(info.CurrentUsage))
    return out[0], out[1]


# ---- SDR white level (for converting an HDR desktop to sRGB) -----------------------------------------

_QDC_ONLY_ACTIVE_PATHS = 2
_PATH_SIZE = 72  # sizeof(DISPLAYCONFIG_PATH_INFO)
_MODE_SIZE = 64  # sizeof(DISPLAYCONFIG_MODE_INFO)


def sdr_white_nits(device_name: str) -> float | None:
    """The Windows 'SDR content brightness' of the display, in nits, or None if it cannot be read."""
    try:
        n_paths, n_modes = UINT(), UINT()
        if _user32.GetDisplayConfigBufferSizes(_QDC_ONLY_ACTIVE_PATHS, ctypes.byref(n_paths),
                                               ctypes.byref(n_modes)) != 0:
            return None
        paths = ctypes.create_string_buffer(_PATH_SIZE * max(1, n_paths.value))
        modes = ctypes.create_string_buffer(_MODE_SIZE * max(1, n_modes.value))
        rc = _user32.QueryDisplayConfig(_QDC_ONLY_ACTIVE_PATHS, ctypes.byref(n_paths), paths,
                                        ctypes.byref(n_modes), modes, None)
        if rc != 0:
            return None
        for i in range(n_paths.value):
            base = i * _PATH_SIZE
            s_low, s_high, s_id = struct.unpack_from("<IiI", paths.raw, base)
            t_low, t_high, t_id = struct.unpack_from("<IiI", paths.raw, base + 20)
            # DISPLAYCONFIG_SOURCE_DEVICE_NAME: header (type, size, luid, id) + WCHAR[32]
            src = ctypes.create_string_buffer(struct.pack("<IIIiI", 1, 84, s_low, s_high, s_id) + b"\0" * 64)
            if _user32.DisplayConfigGetDeviceInfo(src) != 0:
                continue
            name = src.raw[20:84].decode("utf-16-le").split("\0", 1)[0]
            if name.lower() != device_name.lower():
                continue
            # DISPLAYCONFIG_SDR_WHITE_LEVEL (type 11): header + ULONG SDRWhiteLevel (1000 = 80 nits)
            white = ctypes.create_string_buffer(struct.pack("<IIIiII", 11, 24, t_low, t_high, t_id, 0))
            if _user32.DisplayConfigGetDeviceInfo(white) != 0:
                return None
            level = struct.unpack_from("<I", white.raw, 20)[0]
            return level * 80.0 / 1000.0 if level else None
    except (OSError, AttributeError):
        return None
    return None


# ---- WinRT activation ---------------------------------------------------------------------------------

_combase = ctypes.WinDLL("combase")
_combase.WindowsCreateString.argtypes = [wintypes.LPCWSTR, UINT, c_void_p]
_combase.WindowsCreateString.restype = HRESULT
_combase.WindowsDeleteString.argtypes = [c_void_p]
_combase.WindowsDeleteString.restype = HRESULT
_combase.RoGetActivationFactory.argtypes = [c_void_p, c_void_p, c_void_p]
_combase.RoGetActivationFactory.restype = HRESULT
_combase.RoInitialize.argtypes = [UINT]
_combase.RoInitialize.restype = HRESULT
_combase.RoUninitialize.argtypes = []
_combase.RoUninitialize.restype = None


def ro_initialize_mta() -> bool:
    """Initialise WinRT (multi-threaded) on this thread. True if the caller must RoUninitialize."""
    hr = _combase.RoInitialize(1)
    if (hr & 0xFFFFFFFF) == RPC_E_CHANGED_MODE:
        return False
    check(hr, "RoInitialize")
    return True


def ro_uninitialize() -> None:
    _combase.RoUninitialize()


def activation_factory(class_name: str, iid: GUID) -> Com:
    hs = c_void_p()
    check(_combase.WindowsCreateString(class_name, len(class_name), ctypes.byref(hs)), "WindowsCreateString")
    try:
        p = c_void_p()
        check(_combase.RoGetActivationFactory(hs, ctypes.byref(iid), ctypes.byref(p)),
              f"RoGetActivationFactory({class_name})")
        return Com(p.value)
    finally:
        _combase.WindowsDeleteString(hs)


def close_winrt(obj: Com | None) -> None:
    """IClosable.Close() then Release(). Ignores objects that are not closable."""
    if obj is None:
        return
    closable = obj.try_query(IID_IClosable)
    if closable is not None:
        closable.try_hr(CLOSABLE_Close)
        closable.release()
    obj.release()
