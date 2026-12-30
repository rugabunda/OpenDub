# procloop.py — per-process WASAPI loopback capture (Windows 10 2004+)
# Pattern from the MS ApplicationLoopback sample + public Python ports
# (call-captions audio_windows.py, pc2sonos per_app_audio.py).
#
# API:
#   cap = ProcessLoopback(pid, include_tree=True)   # raises OSError if unavailable
#   arr = cap.read()            # float32 mono 16 kHz, whatever is available (maybe empty)
#   cap.stop()
#
# Self-test (spawns a child that plays WAV, captures, then mutes its session):
#   python scripts/procloop.py WAV_FILE
#   or set OPENDUB_TEST_WAV to the WAV path.
import ctypes
import threading
import time
from ctypes import POINTER, byref, c_int, c_longlong, c_uint32, c_uint64, c_void_p, wintypes

import comtypes
import numpy as np
from comtypes import COMMETHOD, GUID, HRESULT, COMObject, IUnknown

AUDCLNT_SHAREMODE_SHARED = 0
AUDCLNT_STREAMFLAGS_LOOPBACK = 0x00020000
AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM = 0x80000000
AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY = 0x08000000
AUDCLNT_BUFFERFLAGS_SILENT = 0x2
WAVE_FORMAT_PCM = 1
VT_BLOB = 65
_ACT_TYPE_PL = 1
_PMODE_INCLUDE_TREE = 0
_VAD = "VAD\\Process_Loopback"
_BUFFER_DURATION = 7_000_000  # 700 ms in 100-ns units


class WAVEFORMATEX(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("wFormatTag", wintypes.WORD), ("nChannels", wintypes.WORD),
                ("nSamplesPerSec", wintypes.DWORD), ("nAvgBytesPerSec", wintypes.DWORD),
                ("nBlockAlign", wintypes.WORD), ("wBitsPerSample", wintypes.WORD),
                ("cbSize", wintypes.WORD)]


class _ProcessLoopbackParams(ctypes.Structure):
    _fields_ = [("TargetProcessId", wintypes.DWORD), ("ProcessLoopbackMode", c_int)]


class _ActivationParams(ctypes.Structure):
    _fields_ = [("ActivationType", c_int), ("ProcessLoopbackParams", _ProcessLoopbackParams)]


class _Blob(ctypes.Structure):
    _fields_ = [("cbSize", ctypes.c_ulong), ("pBlobData", c_void_p)]


class _PROPVARIANT(ctypes.Structure):
    _fields_ = [("vt", wintypes.USHORT), ("r1", wintypes.WORD), ("r2", wintypes.WORD),
                ("r3", wintypes.WORD), ("blob", _Blob)]


class IAudioClient(IUnknown):
    _iid_ = GUID("{1CB9AD4C-DBFA-4C32-B178-C2F568A703B2}")
    _methods_ = [
        COMMETHOD([], HRESULT, "Initialize",
                  (["in"], c_int, "ShareMode"),
                  (["in"], wintypes.DWORD, "StreamFlags"),
                  (["in"], c_longlong, "hnsBufferDuration"),
                  (["in"], c_longlong, "hnsPeriodicity"),
                  (["in"], POINTER(WAVEFORMATEX), "pFormat"),
                  (["in"], POINTER(GUID), "AudioSessionGuid")),
        COMMETHOD([], HRESULT, "GetBufferSize", (["out"], POINTER(c_uint32), "pNumBufferFrames")),
        COMMETHOD([], HRESULT, "GetStreamLatency", (["out"], POINTER(c_longlong), "phnsLatency")),
        COMMETHOD([], HRESULT, "GetCurrentPadding", (["out"], POINTER(c_uint32), "pNumPaddingFrames")),
        COMMETHOD([], HRESULT, "IsFormatSupported",
                  (["in"], c_int, "ShareMode"),
                  (["in"], POINTER(WAVEFORMATEX), "pFormat"),
                  (["out"], POINTER(POINTER(WAVEFORMATEX)), "ppClosestMatch")),
        COMMETHOD([], HRESULT, "GetMixFormat", (["out"], POINTER(POINTER(WAVEFORMATEX)), "ppDeviceFormat")),
        COMMETHOD([], HRESULT, "GetDevicePeriod",
                  (["out"], POINTER(c_longlong), "phnsDefaultDevicePeriod"),
                  (["out"], POINTER(c_longlong), "phnsMinimumDevicePeriod")),
        COMMETHOD([], HRESULT, "Start"),
        COMMETHOD([], HRESULT, "Stop"),
        COMMETHOD([], HRESULT, "Reset"),
        COMMETHOD([], HRESULT, "SetEventHandle", (["in"], wintypes.HANDLE, "eventHandle")),
        COMMETHOD([], HRESULT, "GetService",
                  (["in"], POINTER(GUID), "riid"),
                  (["out"], POINTER(POINTER(IUnknown)), "ppv")),
    ]


class IAudioCaptureClient(IUnknown):
    _iid_ = GUID("{C8ADBD64-E71E-48A0-A4DE-185C395CD317}")
    _methods_ = [
        COMMETHOD([], HRESULT, "GetBuffer",
                  (["out"], POINTER(c_void_p), "ppData"),
                  (["out"], POINTER(c_uint32), "pNumFramesToRead"),
                  (["out"], POINTER(wintypes.DWORD), "pdwFlags"),
                  (["out"], POINTER(c_uint64), "pu64DevicePosition"),
                  (["out"], POINTER(c_uint64), "pu64QPCPosition")),
        COMMETHOD([], HRESULT, "ReleaseBuffer", (["in"], c_uint32, "NumFramesRead")),
        COMMETHOD([], HRESULT, "GetNextPacketSize", (["out"], POINTER(c_uint32), "pNumFramesInNextPacket")),
    ]


class IActivateAudioInterfaceAsyncOperation(IUnknown):
    _iid_ = GUID("{72A22D78-CDE4-431D-B8CC-843A71199B6D}")
    _methods_ = [
        COMMETHOD([], HRESULT, "GetActivateResult",
                  (["out"], POINTER(ctypes.c_long), "activateResult"),
                  (["out"], POINTER(POINTER(IUnknown)), "activatedInterface")),
    ]


class IActivateAudioInterfaceCompletionHandler(IUnknown):
    _iid_ = GUID("{41D949AB-9862-444A-80F6-C261334DA5EB}")
    _methods_ = [
        COMMETHOD([], HRESULT, "ActivateCompleted",
                  (["in"], POINTER(IActivateAudioInterfaceAsyncOperation), "activateOperation")),
    ]


class IAgileObject(IUnknown):
    _iid_ = GUID("{94EA2B94-E9CC-49E0-C0FF-EE64CA8F5B90}")
    _methods_ = []


class _ActivationDone(COMObject):
    _com_interfaces_ = [IActivateAudioInterfaceCompletionHandler, IAgileObject]

    def __init__(self):
        super().__init__()
        self.event = threading.Event()

    def ActivateCompleted(self, activateOperation):
        self.event.set()

    IActivateAudioInterfaceCompletionHandler_ActivateCompleted = ActivateCompleted


_mmdevapi = ctypes.WinDLL("Mmdevapi.dll")
_ActivateAudioInterfaceAsync = _mmdevapi.ActivateAudioInterfaceAsync
_ActivateAudioInterfaceAsync.restype = HRESULT
_ActivateAudioInterfaceAsync.argtypes = [
    wintypes.LPCWSTR, POINTER(GUID), POINTER(_PROPVARIANT),
    POINTER(IActivateAudioInterfaceCompletionHandler), POINTER(c_void_p)]


def activate_process_loopback(pid: int, include_tree: bool = True, timeout: float = 5.0):
    """Uninitialized IAudioClient capturing what `pid` (and its child tree) plays."""
    params = _ActivationParams()
    params.ActivationType = _ACT_TYPE_PL
    params.ProcessLoopbackParams.TargetProcessId = int(pid)
    params.ProcessLoopbackParams.ProcessLoopbackMode = _PMODE_INCLUDE_TREE if include_tree else 1
    prop = _PROPVARIANT()
    prop.vt = VT_BLOB
    prop.blob.cbSize = ctypes.sizeof(params)
    prop.blob.pBlobData = ctypes.addressof(params)
    handler = _ActivationDone()
    op = POINTER(IActivateAudioInterfaceAsyncOperation)()
    hr = _ActivateAudioInterfaceAsync(_VAD, byref(IAudioClient._iid_), byref(prop),
                                      handler.QueryInterface(IActivateAudioInterfaceCompletionHandler),
                                      byref(op))
    if hr != 0:
        raise OSError(f"ActivateAudioInterfaceAsync failed: 0x{hr & 0xFFFFFFFF:08X}")
    if not handler.event.wait(timeout):
        raise TimeoutError("process-loopback activation timed out")
    res_hr, unknown = op.GetActivateResult()
    if res_hr != 0:
        raise OSError(f"process-loopback activation failed: 0x{res_hr & 0xFFFFFFFF:08X}")
    return unknown.QueryInterface(IAudioClient)


class ProcessLoopback:
    """Initialize a process-loopback capture for `pid` at the requested rate/channels (16 kHz mono default)."""

    def __init__(self, pid: int, include_tree: bool = True, rate: int = 16000, channels: int = 1,
                 preserve_channels: bool = False):
        self.rate = rate
        self.channels = channels
        self.preserve_channels = bool(preserve_channels)
        self._client = None
        self._capture = None
        self._com_ok = False
        try:
            comtypes.CoInitializeEx(comtypes.COINIT_MULTITHREADED)
            self._com_ok = True
        except Exception:
            pass
        try:
            client = activate_process_loopback(pid, include_tree)
            fmt = WAVEFORMATEX()
            fmt.wFormatTag = WAVE_FORMAT_PCM
            fmt.nChannels = channels
            fmt.nSamplesPerSec = rate
            fmt.wBitsPerSample = 16
            fmt.nBlockAlign = channels * 2
            fmt.nAvgBytesPerSec = rate * fmt.nBlockAlign
            fmt.cbSize = 0
            flags = AUDCLNT_STREAMFLAGS_LOOPBACK | AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY
            client.Initialize(AUDCLNT_SHAREMODE_SHARED, flags, _BUFFER_DURATION, 0, byref(fmt), None)
            cap = client.GetService(byref(IAudioCaptureClient._iid_)).QueryInterface(IAudioCaptureClient)
            client.Start()
            self._client = client
            self._capture = cap
        except Exception:
            if self._com_ok:
                try:
                    comtypes.CoUninitialize()
                except Exception:
                    pass
            raise

    def read(self) -> np.ndarray:
        """New audio since last call: float32 at self.rate (mono, or (frames, channels) when
        preserve_channels=True). Empty array/shape when no packet is available."""
        out = []
        cap = self._capture
        stereo = self.preserve_channels and self.channels > 1
        while True:
            n = cap.GetNextPacketSize()
            if not n:
                break
            data_ptr, frames, flags, _, _ = cap.GetBuffer()
            try:
                if frames:
                    shape = (frames, self.channels) if stereo else (frames,)
                    if (flags & AUDCLNT_BUFFERFLAGS_SILENT) or not data_ptr:
                        out.append(np.zeros(shape, dtype=np.float32))
                    else:
                        raw = ctypes.string_at(data_ptr, frames * 2 * self.channels)
                        a = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                        if self.channels > 1:
                            a = a.reshape(-1, self.channels)
                            if not stereo:
                                a = a.mean(axis=1)
                        out.append(a)
            finally:
                cap.ReleaseBuffer(frames)
        if not out:
            shape = (0, self.channels) if stereo else (0,)
            return np.zeros(shape, dtype=np.float32)
        return np.concatenate(out, axis=0)

    def stop(self):
        if self._client is not None:
            try:
                self._client.Stop()
            except Exception:
                pass
            self._client = None
            self._capture = None
        if self._com_ok:
            try:
                comtypes.CoUninitialize()
            except Exception:
                pass
            self._com_ok = False


# ------------------------------------------------------------------ self-test
def _run_test():
    import os
    import subprocess
    import sys
    from pycaw.pycaw import AudioUtilities

    wav = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("OPENDUB_TEST_WAV", "")
    if not wav or not os.path.isfile(wav):
        print("Usage: python scripts/procloop.py WAV_FILE   (or set OPENDUB_TEST_WAV)")
        return
    code = f"import winsound; winsound.PlaySound({wav!r}, winsound.SND_FILENAME)"
    child = subprocess.Popen([sys.executable, "-c", code])
    print("child pid:", child.pid, flush=True)
    time.sleep(0.6)

    def grab(seconds):
        cap = ProcessLoopback(child.pid)
        got = []
        t0 = time.time()
        while time.time() - t0 < seconds:
            a = cap.read()
            if len(a):
                got.append(a)
            else:
                time.sleep(0.01)
        cap.stop()
        x = np.concatenate(got) if got else np.zeros(0, dtype=np.float32)
        dur = len(x) / 16000.0
        rms = float(np.sqrt(np.mean(x ** 2))) if len(x) else 0.0
        return dur, rms

    d1, r1 = grab(2.0)
    print(f"capture 1 (normal): {d1:.2f} s audio, RMS {r1:.4f}", flush=True)

    # mute the child's audio session, measure again
    muted = 0
    for s in AudioUtilities.GetAllSessions():
        try:
            if s.ProcessId == child.pid:
                s.SimpleAudioVolume.SetMute(1, None)
                muted += 1
        except Exception:
            pass
    print("sessions muted:", muted, flush=True)
    d2, r2 = grab(2.0)
    print(f"capture 2 (child session MUTED): {d2:.2f} s audio, RMS {r2:.4f}", flush=True)

    for s in AudioUtilities.GetAllSessions():
        try:
            if s.ProcessId == child.pid:
                s.SimpleAudioVolume.SetMute(0, None)
        except Exception:
            pass
    child.terminate()


if __name__ == "__main__":
    _run_test()
