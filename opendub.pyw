#!/usr/bin/env python
# opendub.pyw — OpenDub: local live translation & dubbing desktop app (any language -> English; tkinter GUI)
# Voice: Qwen3-TTS via llama-server /tts · STT+MT: faster-whisper (translate) · capture: WASAPI loopback
# Launch: double-click OpenDub.cmd (pythonw, no console window).
from __future__ import annotations

import base64
import io
import json
import math
import os
import queue
import re
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path

_DEPS_ERR = None
try:
    import numpy as np
    import pyaudiowpatch as pa
    import requests
    from scipy.signal import resample_poly
except Exception as _e:  # missing pip packages -> app still opens and offers to install
    _DEPS_ERR = _e
    np = pa = requests = None

    def resample_poly(*a, **k):
        raise RuntimeError("numpy/scipy not installed")

ROOT = Path(__file__).resolve().parent
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
# local-first layout (self-contained repo folder); legacy machine paths kept as fallback
LLAMA_DIRS = [ROOT / "llama-cpp", Path(r"D:\AI\Audio\Qwen3-Omni\llama-cpp")]
MODELS_DIR = ROOT / "models"
ASSETS_DIR = ROOT / "assets"
TTS_MODEL = MODELS_DIR / "Qwen3-TTS-12Hz-1.7B-Base-Q8_0.gguf"
TTS_MMPROJ = MODELS_DIR / "mmproj-Qwen3-TTS-12Hz-1.7B-Base-Q8_0.gguf"
DEFAULT_REF = MODELS_DIR / "zen-default-voice-ref.wav"
DEFAULT_REF_TEXT = ("The Minister of Interior said that the city is witnessing a rise in temperature levels "
                    "this week and advised residents to drink plenty of water and avoid going out in the open.")
VOICES_DIR = ASSETS_DIR / "voices"
DEFAULT_VOICE_LABEL = "Native English — default (bundled)"
CUSTOM_VOICE_LABEL = "Custom reference clip… (use the file below)"


def list_voice_choices():
    """[(label, ref_path)] — default, assets/voices/*.wav, custom."""
    out = [(DEFAULT_VOICE_LABEL, None)]
    try:
        if VOICES_DIR.is_dir():
            for f in sorted(VOICES_DIR.glob("*.wav")):
                out.append((f.stem.replace("_", " "), str(f)))
    except Exception:
        pass
    out.append((CUSTOM_VOICE_LABEL, "custom"))
    return out


CONFIG_FILE = ROOT / "opendub-config.json"
TMP = ROOT / "tmp"
TMP.mkdir(exist_ok=True)

LLAMA_RELEASE_TAG = "b13705"
LLAMA_BUILDS = {
    "cuda-13.5": "Turing+ NVIDIA (compute ≥ 7.5), ~219 MB",
    "cuda-12.4": "older NVIDIA Maxwell/Pascal/Volta (compute < 7.5), ~374 MB",
    "vulkan":    "any GPU (AMD / Intel / old NVIDIA), ~30 MB",
}


def llama_zip_url(build: str) -> str:
    return (f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_RELEASE_TAG}/"
            f"llama-{LLAMA_RELEASE_TAG}-bin-win-{build}-x64.zip")


def detect_llama_build() -> str:
    """Pick the llama.cpp prebuilt matching this machine's GPU."""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=5)
        cc = float(r.stdout.strip().splitlines()[0].strip())
        return "cuda-13.5" if cc >= 7.5 else "cuda-12.4"
    except Exception:
        pass
    try:
        if subprocess.run(["nvidia-smi"], capture_output=True, timeout=5).returncode == 0:
            return "cuda-13.5"
    except Exception:
        pass
    return "vulkan"
TTS_REPO = "ggml-org/Qwen3-TTS-12Hz-1.7B-Base-GGUF"
TTS_FILES = {"tts_model": TTS_MODEL, "tts_mmproj": TTS_MMPROJ}
EXPECTED_SIZES = {TTS_MODEL.name: 1847874400, TTS_MMPROJ.name: 446422912, DEFAULT_REF.name: 364844}
WHISPER_REPOS = {"large-v3": "Systran/faster-whisper-large-v3",
                 "medium": "Systran/faster-whisper-medium",
                 "small": "Systran/faster-whisper-small"}
WHISPER_INFO = {
    "large-v3": {"dl": "~3.1 GB", "vram": 9 * 1024, "note": "best quality"},
    "medium":   {"dl": "~1.5 GB", "vram": 7 * 1024, "note": "balanced"},
    "small":    {"dl": "~0.5 GB", "vram": 6 * 1024, "note": "fastest, lower quality"},
}


def detect_hardware():
    """(vram_total_mib | None, ram_total_mib | None)"""
    vram = None
    ram = None
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=5)
        vram = int(float(r.stdout.strip().splitlines()[0].strip()))
    except Exception:
        pass
    try:
        import ctypes

        class _MEM(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

        m = _MEM()
        m.dwLength = ctypes.sizeof(m)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            ram = int(m.ullTotalPhys // (1024 * 1024))
    except Exception:
        pass
    return vram, ram


def find_llama_dir():
    for d in LLAMA_DIRS:
        if (d / "llama-server.exe").is_file():
            return d
    return None

TTS_PORT = 8081
TTS_URL = f"http://127.0.0.1:{TTS_PORT}"

DEFAULTS = {
    "voice_mode": "default",   # "default" (Qwen3-TTS native voice) | "clone"
    "ref_path": "",
    "ref_text": "",
    "capture": "",             # loopback device name ("" = system default loopback)
    "capture_mode": "app",     # "loopback" (system) | "app" (per-process; default -> silent sink while dubbing)
    "app_pid": 0,              # target process id for "app" mode
    "output": "",              # output device name ("" = first Speakers)
    "model": "large-v3",
    "lang": "auto",
    "threshold": 0.003,        # VAD floor (effective threshold auto-scales with speech level)
    "silence": 0.5,
    "maxseg": 5.0,
    "minseg": 0.8,
    "auto_server": True,
    "dark": True,
}

LANGS = ["AUTO", "AR", "EN", "FR", "ES", "DE", "IT", "PT", "RU", "TR", "FA", "UR", "HE",
         "ZH", "JA", "KO", "HI", "BN", "ID", "MS", "NL", "PL", "UK", "RO", "EL", "SV",
         "CS", "HU", "DA", "FI", "NO", "TH", "VI", "TA", "SW"]


def tts_healthy(timeout: float = 1.5) -> bool:
    try:
        r = requests.get(TTS_URL + "/health", timeout=timeout)
        return r.status_code == 200 and "ok" in r.text
    except Exception:
        return False


def _file_ok(p: Path, expected=None) -> bool:
    try:
        if not p.is_file():
            return False
        if expected and p.stat().st_size != expected:
            return False
        return True
    except Exception:
        return False


def whisper_repo(model: str) -> str:
    return WHISPER_REPOS.get(model, WHISPER_REPOS["large-v3"])


def whisper_cached(model: str) -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache
        p = try_to_load_from_cache(whisper_repo(model), "model.bin")
        return isinstance(p, str) and os.path.isfile(p)
    except Exception:
        return False


def components_status(model: str) -> dict:
    return {
        "llama": find_llama_dir() is not None,
        "tts_model": _file_ok(TTS_MODEL, EXPECTED_SIZES[TTS_MODEL.name]),
        "tts_mmproj": _file_ok(TTS_MMPROJ, EXPECTED_SIZES[TTS_MMPROJ.name]),
        "voice_ref": _file_ok(DEFAULT_REF) or _file_ok(ASSETS_DIR / DEFAULT_REF.name),
        "whisper": whisper_cached(model),
    }


COMPONENT_NAMES = {
    "llama": "llama.cpp runtime (llama-server.exe — auto: CUDA 13.5 / 12.4 / Vulkan)",
    "tts_model": "Qwen3-TTS-12Hz-1.7B-Base Q8_0 backbone (1.72 GB)",
    "tts_mmproj": "Qwen3-TTS mmproj Q8_0 (0.42 GB)",
    "voice_ref": "default voice reference clip (bundled assets)",
    "whisper": "whisper model (Hugging Face cache)",
}


def _download_file(url: str, dest: Path, log, label: str):
    import urllib.request
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "opendub"})
    with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        last = 0.0
        t0 = time.time()
        while True:
            chunk = r.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            now = time.time()
            if now - last > 2.0:
                last = now
                pct = f" {done * 100 // total}%" if total else ""
                log(f"  {label}{pct} ({done / 1048576:.0f} MB, {(done / 1048576) / max(0.1, now - t0):.0f} MB/s)")
    tmp.replace(dest)


def setup_missing(model: str, log) -> bool:
    """Download everything the app needs that is missing. Returns True when all present."""
    MODELS_DIR.mkdir(exist_ok=True)
    if find_llama_dir() is None:
        import zipfile
        build = detect_llama_build()
        log(f"setup: detected llama.cpp build: {build} — {LLAMA_BUILDS.get(build, '')}")
        zip_path = TMP / f"llama-{LLAMA_RELEASE_TAG}-win-{build}-x64.zip"
        try:
            _download_file(llama_zip_url(build), zip_path, log, "llama.cpp")
            log("setup: extracting llama.cpp…")
            target = ROOT / "llama-cpp"
            target.mkdir(exist_ok=True)
            with zipfile.ZipFile(zip_path) as z:
                z.extractall(target)
            try:
                zip_path.unlink()
            except Exception:
                pass
        except Exception as e:
            log(f"setup: llama.cpp download failed: {e}")
    for key, path in TTS_FILES.items():
        if not _file_ok(path, EXPECTED_SIZES.get(path.name)):
            log(f"setup: downloading {path.name} (~{EXPECTED_SIZES[path.name] / 1073741824:.2f} GB)…")
            try:
                from huggingface_hub import hf_hub_download
                hf_hub_download(repo_id=TTS_REPO, filename=path.name, local_dir=str(MODELS_DIR))
            except Exception as e:
                log(f"setup: download failed: {e}")
    if not _file_ok(DEFAULT_REF):
        src = ASSETS_DIR / DEFAULT_REF.name
        if src.is_file():
            import shutil
            shutil.copyfile(src, DEFAULT_REF)
            log("setup: copied bundled default voice reference → models")
        else:
            log("setup: default voice reference missing (assets/zen-default-voice-ref.wav)")
    if not whisper_cached(model):
        log(f"setup: downloading whisper model '{model}' ({whisper_repo(model)})…")
        try:
            from huggingface_hub import snapshot_download
            snapshot_download(repo_id=whisper_repo(model))
        except Exception as e:
            log(f"setup: whisper download failed: {e}")
    st = components_status(model)
    miss = [COMPONENT_NAMES.get(k, k) for k, ok in st.items() if not ok]
    if miss:
        log("setup: still missing → " + "; ".join(miss))
        return False
    log("setup: all components ready ✓")
    return True


_JOB_HANDLES = []


def attach_kill_on_close_job(proc):
    """Put the child process in a Job Object with KILL_ON_JOB_CLOSE:
    if OpenDub dies (even force-killed), Windows kills the server too."""
    try:
        import ctypes
        from ctypes import wintypes

        k32 = ctypes.windll.kernel32
        k32.CreateJobObjectW.restype = wintypes.HANDLE
        k32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
        k32.SetInformationJobObject.restype = wintypes.BOOL
        k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD]
        k32.AssignProcessToJobObject.restype = wintypes.BOOL
        k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]

        class _BASIC(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_longlong),
                ("PerJobUserTimeLimit", ctypes.c_longlong),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class _IO(ctypes.Structure):
            _fields_ = [(n, ctypes.c_ulonglong) for n in (
                "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

        class _EXT(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", _BASIC),
                ("IoInfo", _IO),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        job = k32.CreateJobObjectW(None, None)
        if not job:
            return None
        info = _EXT()
        info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):
            return None
        if not k32.AssignProcessToJobObject(job, wintypes.HANDLE(int(proc._handle))):
            return None
        _JOB_HANDLES.append(int(job))
        return job
    except Exception:
        return None


class TTSServer:
    """Starts llama-server (Qwen3-TTS) on demand; only kills what it started."""

    def __init__(self):
        self.proc = None
        self._job = None

    def ensure(self, log=print) -> bool:
        if tts_healthy():
            return True
        if not (self.proc and self.proc.poll() is None):
            ldir = find_llama_dir()
            if ldir is None:
                log("llama-server.exe not found — use 'Setup / Models…' to download the runtime")
                return False
            log("starting TTS server (llama-server · Qwen3-TTS 1.7B)…")
            self.proc = subprocess.Popen(
                [str(ldir / "llama-server.exe"), "-m", str(TTS_MODEL), "--mmproj", str(TTS_MMPROJ),
                 "-ngl", "99", "-c", "4096", "-np", "1", "--host", "127.0.0.1", "--port", str(TTS_PORT)],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            try:
                self._job = attach_kill_on_close_job(self.proc)
            except Exception:
                self._job = None
        for _ in range(140):
            if tts_healthy():
                return True
            if self.proc and self.proc.poll() is not None:
                return False
            time.sleep(0.75)
        return False

    def shutdown(self):
        if self.proc and self.proc.poll() is None:
            try:
                self.proc.terminate()
            except Exception:
                pass

    def stop(self, log=print) -> bool:
        """Stop the TTS server — ours or one left running externally (llama-server on :8081)."""
        killed = False
        if self.proc and self.proc.poll() is None:
            try:
                self.proc.terminate()
                killed = True
            except Exception:
                pass
        try:
            out = subprocess.run(["netstat", "-ano", "-p", "TCP"], capture_output=True, text=True, timeout=5).stdout
            for line in out.splitlines():
                parts = line.split()
                if len(parts) >= 5 and parts[3].upper() == "LISTENING" and parts[1].endswith(f":{TTS_PORT}"):
                    pid = parts[4]
                    tl = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
                                        capture_output=True, text=True, timeout=5).stdout.lower()
                    if "llama-server" in tl:
                        subprocess.run(["taskkill", "/F", "/PID", pid], capture_output=True, timeout=5)
                        killed = True
        except Exception:
            pass
        for _ in range(20):
            if not tts_healthy(0.5):
                break
            time.sleep(0.25)
        return killed


def wav_bytes_to_float(wav_bytes: bytes, target_sr: int) -> np.ndarray:
    w = wave.open(io.BytesIO(wav_bytes), "rb")
    sr, ch, sw, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
    raw = w.readframes(n)
    w.close()
    if sw == 2:
        x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        x = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif sw == 1:
        x = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"unsupported sample width {sw}")
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    if sr != target_sr:
        g = math.gcd(sr, target_sr)
        x = resample_poly(x, target_sr // g, sr // g).astype(np.float32)
    return x


class DubEngine:
    """capture loopback -> VAD chunks -> whisper translate -> /tts -> playback"""

    def __init__(self, cfg, ref_b64, log, on_rms=None, ref_text=""):
        self.cfg = cfg
        self.ref_b64 = ref_b64
        self.ref_text = ref_text
        self.log = log
        self.on_rms = on_rms
        self.stop_ev = threading.Event()
        self.playing = threading.Event()
        self.chunks_q = queue.Queue()
        self.audio_q = queue.Queue()
        self.out_sr = 48000

    def start(self):
        self._pa = pa.PyAudio()
        if (self.cfg.get("capture_mode") or "loopback") == "app":
            self._switch_default_to_sink()
        self._threads = []
        for fn in (self._worker, self._player, self._capture):
            t = threading.Thread(target=fn, daemon=True)
            t.start()
            self._threads.append(t)

    def stop(self, join_timeout: float = 4.0):
        self.stop_ev.set()
        self.chunks_q.put(None)
        self.audio_q.put(None)
        deadline = time.time() + join_timeout
        for t in getattr(self, "_threads", []):
            t.join(timeout=max(0.05, deadline - time.time()))
        st = getattr(self, "_sink_thread", None)
        if st is not None:
            st.join(timeout=1.0)
        self._restore_default_device()
        if getattr(self, "_pa", None) is not None:
            try:
                self._pa.terminate()
            except Exception:
                pass
            self._pa = None

    def _switch_default_to_sink(self):
        try:
            import comtypes
            try:
                comtypes.CoInitialize()
            except Exception:
                pass
            from pycaw.pycaw import AudioUtilities
            from pycaw.constants import EDataFlow, ERole
            roles = [ERole.eConsole, ERole.eMultimedia, ERole.eCommunications]
            en = AudioUtilities.GetDeviceEnumerator()
            prev = {}
            for r in roles:
                try:
                    prev[r] = en.GetDefaultAudioEndpoint(EDataFlow.eRender.value, r.value).GetId()
                except Exception:
                    pass
            self._prev_default_ids = prev
            sink = None
            for d in AudioUtilities.GetAllDevices():
                if (d.FriendlyName or "").startswith("Voicemeeter Input"):
                    sink = d
                    break
            if sink is None:
                self.log("app mode: no silent sink found (inactive 'Voicemeeter Input' endpoint) — default device not switched")
                return
            AudioUtilities.SetDefaultDevice(sink.id, roles=roles)
            self._sink_switched = True
            self._sink_id = sink.id
            self._sink_thread = threading.Thread(target=self._sink_watchdog, daemon=True)
            self._sink_thread.start()
            self.log(f"app mode: default output switched to silent sink ({sink.FriendlyName}) — you hear only the dub")
        except Exception as e:
            self.log(f"could not switch default device: {e}")

    def _sink_watchdog(self):
        # keep the default output on the silent sink for the whole dubbing session
        try:
            import comtypes
            try:
                comtypes.CoInitialize()
            except Exception:
                pass
            from pycaw.pycaw import AudioUtilities
            while not self.stop_ev.is_set():
                try:
                    if AudioUtilities.GetSpeakers().id != getattr(self, "_sink_id", None):
                        AudioUtilities.SetDefaultDevice(self._sink_id)
                        self.log("app mode: default output re-switched to silent sink")
                except Exception:
                    pass
                self.stop_ev.wait(1.5)
        except Exception:
            pass

    def _restore_default_device(self):
        if getattr(self, "_sink_switched", False) and getattr(self, "_prev_default_ids", None):
            try:
                import comtypes
                try:
                    comtypes.CoInitialize()
                except Exception:
                    pass
                from pycaw.pycaw import AudioUtilities
                for r, did in self._prev_default_ids.items():
                    try:
                        AudioUtilities.SetDefaultDevice(did, roles=[r])
                    except Exception as e:
                        self.log(f"could not restore {r.name}: {e}")
                self.log("default output restored")
            except Exception as e:
                self.log(f"could not restore default device: {e}")
            self._sink_switched = False

    # ---- whisper + tts worker ----
    def _worker(self):
        cfg = self.cfg
        try:
            from faster_whisper import WhisperModel
            t0 = time.time()
            try:
                wm = WhisperModel(cfg["model"], device="cuda", compute_type="float16")
                dev = "cuda/float16"
            except Exception as e:
                self.log(f"whisper CUDA failed ({e}); CPU fallback")
                wm = WhisperModel(cfg["model"], device="cpu", compute_type="int8")
                dev = "cpu/int8"
            self.log(f"whisper {cfg['model']} loaded on {dev} in {time.time() - t0:.1f}s")
        except Exception as e:
            self.log(f"whisper load failed: {e}")
            self.stop_ev.set()
            return
        lang = (cfg.get("lang") or "ar").strip().lower()
        lang_arg = None if lang == "auto" else lang
        recent = []         # last emitted normalized texts -> duplicate/loop guard
        pending = None      # held short fragment waiting for merge
        pending_t = 0.0
        MERGE_MIN = 2.2     # fragments shorter than this (s of audio) are held and merged with the next chunk
        IDLE_FLUSH = 0.9    # ... flushed after this much quiet
        HOLD_CAP = 9.0
        while not self.stop_ev.is_set():
            try:
                seg = self.chunks_q.get(timeout=0.25)
                is_idle = False
            except queue.Empty:
                seg = None
                is_idle = True
            if is_idle and pending is None:
                continue
            if (not is_idle) and seg is None:
                break
            now = time.time()
            if not is_idle:
                pending = seg if pending is None else np.concatenate([pending, seg])
                pending_t = now
            dur = len(pending) / 16000.0
            flush = (((not is_idle) and dur >= MERGE_MIN) or dur >= HOLD_CAP
                     or (is_idle and (now - pending_t) >= IDLE_FLUSH))
            if not flush:
                continue
            audio = pending
            pending = None
            t1 = time.time()
            try:
                segs, _info = wm.transcribe(audio, task="translate", language=lang_arg,
                                            condition_on_previous_text=False)
                text = " ".join(s.text.strip() for s in segs).strip()
                if lang == "auto" and lang_arg is None and _info is not None and getattr(_info, "language", None):
                    lang_arg = _info.language
                    self.log(f"auto language detected: {lang_arg} (locked for this session)")
            except Exception as e:
                self.log(f"whisper error: {e}")
                continue
            t2 = time.time()
            if not text:
                continue
            norm = " ".join(re.findall(r"[a-z0-9']+", text.lower()))
            if norm and any(norm == p or (len(norm) >= 24 and (norm in p or p in norm)) for p in recent):
                self.log(f"skipped duplicate | {text}")
                continue
            body = {"input": text, "lang": "en"}
            if self.ref_b64:
                body["speaker_ref_b64"] = self.ref_b64
                if self.ref_text:
                    body["speaker_ref_text"] = self.ref_text
            try:
                r = requests.post(TTS_URL + "/tts", json=body, timeout=180)
                if r.status_code != 200:
                    self.log(f"TTS HTTP {r.status_code}: {r.text[:160]}")
                    continue
            except Exception as e:
                self.log(f"TTS error: {e}")
                continue
            t3 = time.time()
            try:
                au = wav_bytes_to_float(r.content, self.out_sr)
            except Exception as e:
                self.log(f"TTS decode error: {e}")
                continue
            self.audio_q.put(au)
            recent.append(norm)
            del recent[:-3]
            self.log(f"in {dur:.1f}s → text {t2 - t1:.1f}s → tts {t3 - t2:.1f}s | {text}")

    # ---- playback ----
    def _player(self):
        p = self._pa
        try:
            wasapi = p.get_host_api_info_by_type(pa.paWASAPI)["index"]
            want = (self.cfg.get("output") or "").strip()
            dev = None
            for i in range(p.get_device_count()):
                d = p.get_device_info_by_index(i)
                if d.get("hostApi") == wasapi and d.get("maxOutputChannels", 0) >= 2 and not d.get("isLoopbackDevice", False):
                    if want and d["name"] == want:
                        dev = d
                        break
            if dev is None:
                for i in range(p.get_device_count()):
                    d = p.get_device_info_by_index(i)
                    if d.get("hostApi") == wasapi and d.get("maxOutputChannels", 0) >= 2 and not d.get("isLoopbackDevice", False) and "Speakers" in d["name"]:
                        dev = d
                        break
            if dev is None:
                raise RuntimeError("no output device found")
            self.out_sr = int(dev["defaultSampleRate"])
            self.log(f"playback: {dev['name']} ({self.out_sr} Hz)")
            out = p.open(format=pa.paFloat32, channels=2, rate=self.out_sr, output=True,
                         output_device_index=dev["index"], frames_per_buffer=1024)
            while not self.stop_ev.is_set():
                try:
                    au = self.audio_q.get(timeout=0.2)
                except queue.Empty:
                    continue
                if au is None:
                    break
                self.playing.set()
                st = np.repeat(au[:, None], 2, axis=1).astype(np.float32)
                pos = 0
                while pos < len(st) and not self.stop_ev.is_set():
                    out.write(st[pos:pos + 2048].tobytes())
                    pos += 2048
                time.sleep(0.05)
                self.playing.clear()
            out.stop_stream()
            out.close()
        except Exception as e:
            self.log(f"playback error: {e}")

    # ---- capture + VAD ----
    def _capture(self):
        if (self.cfg.get("capture_mode") or "loopback") == "app":
            self._capture_app()
        else:
            self._capture_loopback()

    def _capture_loopback(self):
        cfg = self.cfg
        p = self._pa
        try:
            want = (cfg.get("capture") or "").strip()
            lb = None
            if want:
                for d in p.get_loopback_device_info_generator():
                    if d["name"] == want:
                        lb = d
                        break
            if lb is None:
                lb = p.get_default_wasapi_loopback()
            in_sr, in_ch = int(lb["defaultSampleRate"]), lb["maxInputChannels"]
            self.log(f"capturing: {lb['name']} ({in_sr} Hz x{in_ch})")
            stream = p.open(format=pa.paFloat32, channels=in_ch, rate=in_sr, input=True,
                            input_device_index=lb["index"], frames_per_buffer=960)
            block = int(in_sr * 0.02)
            speech, pre = [], []
            silent_blocks = 0
            run = 0
            in_speech = False
            lvl = 0.0          # adaptive VAD speech-level envelope
            threshold = float(cfg["threshold"])
            silence = float(cfg["silence"])
            maxseg = float(cfg["maxseg"])
            minseg = float(cfg.get("minseg", 0.8))
            while not self.stop_ev.is_set():
                raw = stream.read(block, exception_on_overflow=False)
                x = np.frombuffer(raw, dtype=np.float32).reshape(-1, in_ch).mean(axis=1)
                x16 = resample_poly(x, 16000, in_sr).astype(np.float32) if in_sr != 16000 else x
                if self.playing.is_set():
                    speech, pre, in_speech, silent_blocks, run = [], [], False, 0, 0
                    continue
                rms = float(np.sqrt(np.mean(x16 ** 2)))
                # adaptive VAD: threshold follows recent speech peaks (quiet/gentle voices still register)
                lvl = rms if lvl <= 0.0 else (lvl + (rms - lvl) * 0.25 if rms > lvl else lvl * 0.995)
                thr = max(threshold, lvl * 0.22)
                if self.on_rms:
                    self.on_rms(min(1.0, rms / 0.25))
                if not in_speech:
                    pre.append(x16)
                    if len(pre) > 10:
                        pre.pop(0)
                    if rms > thr:
                        run += 1
                        if run >= 3:
                            in_speech = True
                            speech = list(pre)
                            silent_blocks = 0
                    else:
                        run = 0
                else:
                    speech.append(x16)
                    silent_blocks = silent_blocks + 1 if rms < thr else 0
                    dur = sum(len(s) for s in speech) / 16000
                    if silent_blocks * 0.02 >= silence or dur >= maxseg:
                        seg = np.concatenate(speech).astype(np.float32)
                        speech, in_speech, silent_blocks, run, pre = [], False, 0, 0, []
                        if dur >= minseg:
                            self.chunks_q.put(seg)
                            self.log(f"chunk {dur:.1f}s")
            stream.stop_stream()
            stream.close()
        except Exception as e:
            self.log(f"capture error: {e}")

    def _capture_app(self):
        cfg = self.cfg
        pid = int(cfg.get("app_pid") or 0)
        if pid <= 0:
            self.log("app mode: no app selected")
            return
        try:
            from procloop import ProcessLoopback
            cap = ProcessLoopback(pid)
        except Exception as e:
            self.log(f"app capture unavailable: {e}")
            return
        self.log(f"capturing app pid {pid} (process loopback, 16 kHz mono)")
        try:
            threshold = float(cfg["threshold"])
            silence = float(cfg["silence"])
            maxseg = float(cfg["maxseg"])
            minseg = float(cfg.get("minseg", 0.8))
            speech, pre = [], []
            silent_blocks = 0
            run = 0
            in_speech = False
            lvl = 0.0          # adaptive VAD speech-level envelope
            pending = np.zeros(0, dtype=np.float32)
            while not self.stop_ev.is_set():
                a = cap.read()
                if len(a) == 0:
                    time.sleep(0.004)
                    continue
                pending = np.concatenate([pending, a]) if len(pending) else a
                n = (len(pending) // 320) * 320
                if n == 0:
                    continue
                blocks = pending[:n]
                pending = pending[n:]
                for i in range(0, n, 320):
                    x16 = blocks[i:i + 320]
                    rms = float(np.sqrt(np.mean(x16 ** 2)))
                    # adaptive VAD: threshold follows recent speech peaks (quiet/gentle voices still register)
                    lvl = rms if lvl <= 0.0 else (lvl + (rms - lvl) * 0.25 if rms > lvl else lvl * 0.995)
                    thr = max(threshold, lvl * 0.22)
                    if self.on_rms:
                        self.on_rms(min(1.0, rms / 0.25))
                    if not in_speech:
                        pre.append(x16)
                        if len(pre) > 10:
                            pre.pop(0)
                        if rms > thr:
                            run += 1
                            if run >= 3:
                                in_speech = True
                                speech = list(pre)
                                silent_blocks = 0
                        else:
                            run = 0
                    else:
                        speech.append(x16)
                        silent_blocks = silent_blocks + 1 if rms < thr else 0
                        dur = sum(len(s) for s in speech) / 16000
                        if silent_blocks * 0.02 >= silence or dur >= maxseg:
                            seg = np.concatenate(speech).astype(np.float32)
                            speech, in_speech, silent_blocks, run, pre = [], False, 0, 0, []
                            if dur >= minseg:
                                self.chunks_q.put(seg)
                                self.log(f"chunk {dur:.1f}s")
            cap.stop()
        except Exception as e:
            self.log(f"app capture error: {e}")
            try:
                cap.stop()
            except Exception:
                pass


# ============================== GUI ==============================

import tkinter as tk
from tkinter import ttk, filedialog, messagebox


class OpenDubApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.withdraw()
        self.title("OpenDub — Realtime Local Translation & Dubbing")
        self.geometry("820x700")
        self.minsize(780, 620)
        self.cfg = self._load_cfg()
        self._native_theme = ttk.Style(self).theme_use()
        self.v_dark = tk.BooleanVar(value=bool(self.cfg.get("dark", True)))
        self.server = TTSServer()
        self.engine = None
        self.engine_busy = False
        self._server_starting = False
        self.ui_q = queue.Queue()
        self.cap_map = {}
        self.out_map = {}
        self.app_map = {}
        self.hw = detect_hardware()
        self._build_ui()
        self._apply_theme()
        self._make_frameless()
        self._show_splash()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(80, self._pump)
        self.after(120, self._refresh_devices)
        self.after(220, self._refresh_apps)
        self.after(700, self._startup_check)
        self.after(900, self._autostart_server)
        threading.Thread(target=self._server_poll, daemon=True).start()

    # ---------- theme ----------
    def _theme_toggled(self):
        self._apply_theme()
        self._save_cfg()

    def _apply_theme(self):
        dark = bool(self.v_dark.get())
        st = ttk.Style(self)
        st.theme_use("clam")
        if dark:
            P = dict(bg="#1e1e22", fg="#e8e8ea", field="#2c2c34", btn="#33333d", btn_act="#454556",
                     bord="#3c3c46", trough="#2a2a31", sel="#4a6fa5", sel_fg="#ffffff",
                     txt_bg="#16161b", txt_fg="#d9d9de", head="#9fd0ff", dim="#a0a0aa", prog="#3b82f6",
                     accent="#2f6fed", accent_act="#4a84ff", accent_press="#1e54c4")
        else:
            P = dict(bg="#f0f0f0", fg="#000000", field="#ffffff", btn="#e4e4e4", btn_act="#d0d0d0",
                     bord="#b8b8b8", trough="#d9d9d9", sel="#cce0ff", sel_fg="#000000",
                     txt_bg="#ffffff", txt_fg="#000000", head="#0a4f8f", dim="#555555", prog="#2f7fe0",
                     accent="#0b57d0", accent_act="#2f6fed", accent_press="#0842a0")
        st.configure(".", background=P["bg"], foreground=P["fg"], fieldbackground=P["field"],
                     bordercolor=P["bord"], lightcolor=P["bg"], darkcolor=P["bg"],
                     troughcolor=P["trough"], selectbackground=P["sel"], selectforeground=P["sel_fg"],
                     insertcolor=P["fg"], font=("Segoe UI", 9))
        st.configure("TFrame", background=P["bg"])
        st.configure("TLabelframe", background=P["bg"], bordercolor=P["bord"])
        st.configure("TLabelframe.Label", background=P["bg"], foreground=P["head"], font=("Segoe UI", 9, "bold"))
        st.configure("TLabel", background=P["bg"], foreground=P["fg"])
        st.configure("Title.TLabel", background=P["bg"], foreground=P["head"], font=("Segoe UI", 18, "bold"))
        st.configure("Sub.TLabel", background=P["bg"], foreground=P["dim"], font=("Segoe UI", 10))
        st.configure("Hint.TLabel", background=P["bg"], foreground=P["dim"], font=("Segoe UI", 8))
        st.configure("TRadiobutton", background=P["bg"], foreground=P["fg"])
        st.configure("TCheckbutton", background=P["bg"], foreground=P["fg"])
        st.map("TRadiobutton", background=[("active", P["bg"])])
        st.map("TCheckbutton", background=[("active", P["bg"])])
        st.configure("TButton", background=P["btn"], foreground=P["fg"], bordercolor=P["bord"], padding=(8, 4))
        st.map("TButton", background=[("active", P["btn_act"]), ("pressed", P["trough"])])
        st.configure("Accent.TButton", background=P["accent"], foreground="#ffffff", bordercolor=P["accent"],
                     padding=(14, 7), font=("Segoe UI", 10, "bold"))
        st.map("Accent.TButton", background=[("active", P["accent_act"]), ("pressed", P["accent_press"])],
               foreground=[("active", "#ffffff"), ("pressed", "#ffffff")])
        st.configure("TBar.TFrame", background=P["bg"])
        st.configure("TBar.TButton", background=P["bg"], foreground=P["fg"], bordercolor=P["bg"],
                     padding=(8, 3), font=("Segoe UI", 10))
        st.map("TBar.TButton", background=[("active", P["btn_act"])])
        st.configure("TEntry", fieldbackground=P["field"], foreground=P["fg"], insertcolor=P["fg"])
        st.map("TEntry", fieldbackground=[("readonly", P["field"])])
        st.configure("TCombobox", fieldbackground=P["field"], foreground=P["fg"], arrowcolor=P["fg"], background=P["btn"])
        st.map("TCombobox", fieldbackground=[("readonly", P["field"])], foreground=[("readonly", P["fg"])])
        st.configure("TSpinbox", fieldbackground=P["field"], foreground=P["fg"], arrowcolor=P["fg"], background=P["btn"])
        st.configure("TScale", background=P["bg"], troughcolor=P["trough"])
        st.configure("Horizontal.TProgressbar", background=P["prog"], troughcolor=P["trough"],
                     bordercolor=P["bord"], lightcolor=P["prog"], darkcolor=P["prog"])
        st.configure("TScrollbar", background=P["btn"], troughcolor=P["bg"], bordercolor=P["bg"], arrowcolor=P["fg"])
        self.option_add("*TCombobox*Listbox.background", P["field"])
        self.option_add("*TCombobox*Listbox.foreground", P["fg"])
        self.option_add("*TCombobox*Listbox.selectBackground", P["sel"])
        self.option_add("*TCombobox*Listbox.selectForeground", P["sel_fg"])
        self.configure(bg=P["bg"])
        self.txt.configure(bg=P["txt_bg"], fg=P["txt_fg"], insertbackground=P["txt_fg"],
                           selectbackground=P["sel"], highlightbackground=P["bord"])
        self.lbl_server.configure(bg=P["bg"])
        self._pal = P

    def _dialog(self, title, message, yesno=False):
        """Themed modal dialog (follows dark/light theme). Returns True=OK, False=Cancel."""
        P = getattr(self, "_pal", None) or dict(bg="#1e1e22", fg="#e8e8ea", bord="#3c3c46")
        top = tk.Toplevel(self)
        top.withdraw()
        top.overrideredirect(True)
        top.transient(self)
        top.configure(bg=P["bg"])
        fr = tk.Frame(top, bg=P["bg"], highlightbackground=P["bord"], highlightthickness=1)
        fr.pack(fill="both", expand=True)
        tk.Label(fr, text=title, bg=P["bg"], fg=P["fg"], font=("Segoe UI", 10, "bold"),
                 anchor="w").pack(fill="x", padx=14, pady=(12, 2))
        tk.Label(fr, text=message, bg=P["bg"], fg=P["fg"], font=("Segoe UI", 9),
                 justify="left", anchor="w", wraplength=540).pack(fill="both", expand=True, padx=14, pady=(4, 12))
        btns = tk.Frame(fr, bg=P["bg"])
        btns.pack(fill="x", padx=14, pady=(0, 12))
        result = {"v": False}

        def close(v):
            result["v"] = bool(v)
            try:
                top.grab_release()
            except Exception:
                pass
            top.destroy()

        if yesno:
            ttk.Button(btns, text="Cancel", command=lambda: close(False)).pack(side="right")
            ttk.Button(btns, text="OK", style="Accent.TButton", command=lambda: close(True)).pack(side="right", padx=(0, 8))
        else:
            ttk.Button(btns, text="OK", style="Accent.TButton", command=lambda: close(True)).pack(side="right")
        top.bind("<Escape>", lambda e: close(False))
        top.bind("<Return>", lambda e: close(True))
        top.update_idletasks()
        w, h = top.winfo_reqwidth(), top.winfo_reqheight()
        x = self.winfo_rootx() + (self.winfo_width() - w) // 2
        y = self.winfo_rooty() + (self.winfo_height() - h) // 2
        top.geometry(f"+{max(0, x)}+{max(0, y)}")
        top.deiconify()
        top.grab_set()
        try:
            top.focus_force()
        except Exception:
            pass
        self.wait_window(top)
        return result["v"]

    # ---------- frameless window ----------
    def _make_frameless(self):
        self.overrideredirect(True)
        self.after(30, self._fix_taskbar)

    def _show_splash(self):
        self._splash_active = True
        sp = tk.Toplevel(self)
        sp.overrideredirect(True)
        try:
            sp.attributes("-topmost", True)
        except Exception:
            pass
        W, H = 560, 300
        sw, sh = sp.winfo_screenwidth(), sp.winfo_screenheight()
        sp.geometry(f"{W}x{H}+{(sw - W) // 2}+{(sh - H) // 2}")
        sp.configure(bg="#14161c")
        cv = tk.Canvas(sp, width=W, height=H, bg="#14161c", highlightthickness=1,
                       highlightbackground="#2c3a55")
        cv.pack()
        cv.create_text(W // 2, 104, text="OpenDub", fill="#7cc0ff", font=("Segoe UI", 34, "bold"))
        cv.create_text(W // 2, 150, text="Realtime Local Translation & Dubbing", fill="#9aa4b8", font=("Segoe UI", 12))
        cv.create_text(W // 2, 240, text="loading…", fill="#5c6478", font=("Segoe UI", 9))
        n, bw, gap = 21, 8, 4
        x0 = (W - (n * bw + (n - 1) * gap)) // 2
        bars = [cv.create_rectangle(x0 + i * (bw + gap), 198, x0 + i * (bw + gap) + bw, 198,
                                    fill="#3b82f6", outline="") for i in range(n)]
        ph = {"k": 0.0}

        def anim():
            if not sp.winfo_exists():
                return
            ph["k"] += 0.16
            for i in range(n):
                env = 0.35 + 0.65 * math.exp(-((i - n // 2) / 7.0) ** 2)
                v = (0.12 + 0.88 * abs(math.sin(ph["k"] + i * 0.45))) * env
                h = 4 + 36 * v
                x = x0 + i * (bw + gap)
                cv.coords(bars[i], x, 198 - h, x + bw, 198)
            sp.after(40, anim)

        anim()
        self._splash = sp
        sp.lift()
        self.after(2200, self._close_splash)

    def _close_splash(self):
        try:
            if getattr(self, "_splash", None) is not None:
                self._splash.destroy()
                self._splash = None
        except Exception:
            pass
        self._splash_active = False
        try:
            self._fix_taskbar()
        except Exception:
            pass

    def _fix_taskbar(self):
        try:
            import ctypes
            GWL_EXSTYLE = -20
            WS_EX_APPWINDOW = 0x00040000
            WS_EX_TOOLWINDOW = 0x00000080
            hwnd = ctypes.windll.user32.GetParent(self.winfo_id())
            style = ctypes.windll.user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
            style = (style & ~WS_EX_TOOLWINDOW) | WS_EX_APPWINDOW
            ctypes.windll.user32.SetWindowLongW(hwnd, GWL_EXSTYLE, style)
            if getattr(self, "_splash_active", False):
                return
            self.withdraw()
            self.after(20, self.deiconify)
        except Exception:
            pass

    def _drag_start(self, e):
        try:
            self.focus_force()
        except Exception:
            pass
        self._ds = (e.x_root - self.winfo_x(), e.y_root - self.winfo_y())

    def _drag_move(self, e):
        if getattr(self, "_maximized", False) or not hasattr(self, "_ds"):
            return
        self.geometry(f"+{e.x_root - self._ds[0]}+{e.y_root - self._ds[1]}")

    def _win_min(self):
        try:
            import ctypes
            hwnd = ctypes.windll.user32.GetParent(self.winfo_id())
            ctypes.windll.user32.ShowWindow(hwnd, 6)  # SW_MINIMIZE
        except Exception:
            pass

    def _win_max(self):
        try:
            if getattr(self, "_maximized", False):
                self.geometry(self._normal_geom)
                self._maximized = False
                return
            self._normal_geom = self.geometry()
            import ctypes
            from ctypes import wintypes
            rect = wintypes.RECT()
            ctypes.windll.user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(rect), 0)
            w, h = rect.right - rect.left, rect.bottom - rect.top
            self.geometry(f"{w}x{h}+{rect.left}+{rect.top}")
            self._maximized = True
        except Exception:
            pass

    def _resize_start(self, e):
        self._rs = (e.x_root, e.y_root, self.winfo_width(), self.winfo_height())

    def _resize_drag(self, e):
        if getattr(self, "_maximized", False) or not hasattr(self, "_rs"):
            return
        x0, y0, w0, h0 = self._rs
        w = max(780, w0 + e.x_root - x0)
        h = max(620, h0 + e.y_root - y0)
        self.geometry(f"{w}x{h}")

    # ---------- config ----------
    def _load_cfg(self):
        cfg = dict(DEFAULTS)
        try:
            if CONFIG_FILE.exists():
                cfg.update(json.loads(CONFIG_FILE.read_text(encoding="utf-8")))
        except Exception:
            pass
        if abs(float(cfg.get("threshold", 0.003)) - 0.012) < 1e-9:
            cfg["threshold"] = 0.003   # migrate old fixed-threshold default to the new VAD floor
        return cfg

    def _collect_cfg(self):
        def fnum(var, default):
            try:
                return float(var.get())
            except Exception:
                return default

        return {
            "voice_mode": "custom" if self.v_voice.get() == CUSTOM_VOICE_LABEL else "preset",
            "voice_label": self.v_voice.get(),
            "ref_path": self.v_ref.get().strip(),
            "ref_text": self.v_reftext.get().strip(),
            "capture": self.v_cap.get(),
            "capture_mode": self.v_mode.get(),
            "app_pid": int(self.app_map.get(self.v_app.get(), 0) or 0),
            "output": self.v_out.get(),
            "model": self.v_model.get(),
            "lang": self.v_lang.get().strip() or "AUTO",
            "threshold": round(float(self.v_thr.get()), 4),
            "silence": fnum(self.v_silence, 0.5),
            "maxseg": fnum(self.v_maxseg, 5.0),
            "minseg": float(self.cfg.get("minseg", 0.8)),
            "auto_server": bool(self.v_auto.get()),
            "dark": bool(self.v_dark.get()),
        }

    def _save_cfg(self):
        try:
            self.cfg = self._collect_cfg()
            CONFIG_FILE.write_text(json.dumps(self.cfg, indent=2), encoding="utf-8")
        except Exception:
            pass

    # ---------- UI ----------
    def _build_ui(self):
        frm = ttk.Frame(self, padding=(14, 8, 14, 12))
        frm.pack(fill="both", expand=True)

        hdr = ttk.Frame(frm)
        hdr.pack(fill="x")
        lbl_title = ttk.Label(hdr, text="OpenDub", style="Title.TLabel")
        lbl_title.pack(side="left")
        lbl_sub = ttk.Label(hdr, text="Realtime Local Translation & Dubbing", style="Sub.TLabel")
        lbl_sub.pack(side="left", padx=(10, 0), pady=(6, 0))
        tbox = ttk.Frame(hdr)
        tbox.pack(side="right", anchor="n")
        ttk.Button(tbox, text="—", style="TBar.TButton", width=3, command=self._win_min).pack(side="left")
        ttk.Button(tbox, text="▢", style="TBar.TButton", width=3, command=self._win_max).pack(side="left")
        ttk.Button(tbox, text="✕", style="TBar.TButton", width=3, command=self._on_close).pack(side="left")
        for w in (hdr, lbl_title, lbl_sub):
            w.bind("<ButtonPress-1>", self._drag_start)
            w.bind("<B1-Motion>", self._drag_move)
            w.bind("<Double-Button-1>", lambda e: self._win_max())

        top = ttk.Frame(frm)
        top.pack(fill="x", pady=(6, 2))
        self.lbl_server = tk.Label(top, text="○ TTS server …", anchor="w")
        self.lbl_server.pack(side="left")
        self.v_auto = tk.BooleanVar(value=bool(self.cfg.get("auto_server", True)))
        ttk.Checkbutton(top, text="auto-start server", variable=self.v_auto, command=self._auto_toggled).pack(side="left", padx=12)
        ttk.Checkbutton(top, text="Dark mode", variable=self.v_dark, command=self._theme_toggled).pack(side="left", padx=4)
        self.btn_server = ttk.Button(top, text="Start TTS server", command=self._server_btn_click)
        self.btn_server.pack(side="right")
        ttk.Button(top, text="Setup / Models…", command=self._setup_models).pack(side="right", padx=(0, 6))

        # voice
        v = ttk.LabelFrame(frm, text="Voice", padding=10)
        v.pack(fill="x", pady=(8, 4))
        self.voice_choices = list_voice_choices()
        self._voice_map = {lbl: p for lbl, p in self.voice_choices if p and p != "custom"}
        labels = [lbl for lbl, _ in self.voice_choices]
        self.v_voice = tk.StringVar()
        ttk.Label(v, text="Voice:").grid(row=0, column=0, sticky="w")
        self.cb_voice = ttk.Combobox(v, textvariable=self.v_voice, values=labels, state="readonly", width=44)
        self.cb_voice.grid(row=0, column=1, sticky="we", padx=4)
        ttk.Button(v, text="▶ Preview voice", command=self._preview_voice).grid(row=0, column=2, sticky="e")
        sel = self.cfg.get("voice_label") or ""
        if sel not in labels:
            sel = CUSTOM_VOICE_LABEL if self.cfg.get("voice_mode") in ("clone", "custom") else DEFAULT_VOICE_LABEL
        self.v_voice.set(sel)
        ttk.Label(v, text="Custom clip (3–30 s) — used when “Custom reference clip…” is selected:",
                  style="Hint.TLabel").grid(row=1, column=0, columnspan=3, sticky="w", pady=(10, 0))
        self.v_ref = tk.StringVar(value=self.cfg["ref_path"])
        ttk.Entry(v, textvariable=self.v_ref, width=58).grid(row=2, column=0, columnspan=2, sticky="we", padx=(0, 4), pady=(2, 2))
        ttk.Button(v, text="Browse…", command=self._pick_ref).grid(row=2, column=2, sticky="e", pady=(2, 2))
        self.v_reftext = tk.StringVar(value=self.cfg["ref_text"])
        ttk.Entry(v, textvariable=self.v_reftext, width=58).grid(row=3, column=0, columnspan=2, sticky="we", padx=(0, 4))
        ttk.Label(v, text="transcript (optional)", style="Hint.TLabel").grid(row=3, column=2, sticky="w", padx=(4, 0))
        v.columnconfigure(1, weight=1)

        # audio
        a = ttk.LabelFrame(frm, text="Audio", padding=10)
        a.pack(fill="x", pady=4)
        ttk.Label(a, text="Capture mode:").grid(row=0, column=0, sticky="w")
        mf = ttk.Frame(a)
        mf.grid(row=0, column=1, sticky="w", padx=4)
        self.v_mode = tk.StringVar(value=self.cfg.get("capture_mode", "app"))
        ttk.Radiobutton(mf, text="System loopback", variable=self.v_mode, value="loopback").pack(side="left")
        ttk.Radiobutton(mf, text="App (Mute and Dub Over)", variable=self.v_mode, value="app").pack(side="left", padx=(10, 0))
        ttk.Label(a, text="Loopback device:").grid(row=1, column=0, sticky="w")
        self.v_cap = tk.StringVar()
        self.cb_cap = ttk.Combobox(a, textvariable=self.v_cap, state="readonly", width=56)
        self.cb_cap.grid(row=1, column=1, sticky="we", padx=4)
        ttk.Label(a, text="App to capture:").grid(row=2, column=0, sticky="w")
        self.v_app = tk.StringVar()
        self.cb_app = ttk.Combobox(a, textvariable=self.v_app, state="readonly", width=56)
        self.cb_app.grid(row=2, column=1, sticky="we", padx=4)
        ttk.Label(a, text="Play dub to:").grid(row=3, column=0, sticky="w")
        self.v_out = tk.StringVar()
        self.cb_out = ttk.Combobox(a, textvariable=self.v_out, state="readonly", width=56)
        self.cb_out.grid(row=3, column=1, sticky="we", padx=4)
        ttk.Button(a, text="Refresh", command=self._refresh_all).grid(row=0, column=2, rowspan=4, sticky="n")
        ttk.Label(a, text="App mode: stream app output is moved to a silent sink (Voicemeeter Input) while dubbing — you hear only the English dub.",
                  style="Hint.TLabel").grid(row=4, column=0, columnspan=3, sticky="w", pady=(3, 0))
        a.columnconfigure(1, weight=1)
        self.app_map = {}

        # engine
        e = ttk.LabelFrame(frm, text="Engine", padding=10)
        e.pack(fill="x", pady=4)
        ttk.Label(e, text="Whisper:").grid(row=0, column=0, sticky="w")
        self.v_model = tk.StringVar(value=self.cfg["model"] if self.cfg["model"] in WHISPER_INFO else "large-v3")
        self.cb_model = ttk.Combobox(e, textvariable=self.v_model, values=["large-v3", "medium", "small"], state="readonly", width=9)
        self.cb_model.grid(row=0, column=1, sticky="w", padx=4)
        self.cb_model.bind("<<ComboboxSelected>>", lambda *_: self._update_fit())
        ttk.Label(e, text="Source language:").grid(row=0, column=2, sticky="w", padx=(12, 0))
        self.v_lang = tk.StringVar(value=str(self.cfg["lang"]).upper() if str(self.cfg["lang"]).upper() in LANGS else "AUTO")
        ttk.Combobox(e, textvariable=self.v_lang, values=LANGS, state="readonly", width=7).grid(row=0, column=3, sticky="w", padx=4)
        ttk.Label(e, text="Max chunk (s):").grid(row=0, column=4, sticky="w", padx=(12, 0))
        self.v_maxseg = tk.StringVar(value=str(self.cfg["maxseg"]))
        ttk.Spinbox(e, from_=2, to=15, increment=1, textvariable=self.v_maxseg, width=4).grid(row=0, column=5, sticky="w", padx=4)
        ttk.Label(e, text="VAD floor:").grid(row=1, column=0, sticky="w", pady=(6, 0))
        self.v_thr = tk.DoubleVar(value=float(self.cfg["threshold"]))
        ttk.Scale(e, from_=0.001, to=0.03, variable=self.v_thr, length=180, command=lambda *_: self._thr_label()).grid(row=1, column=1, columnspan=2, sticky="we", padx=4, pady=(6, 0))
        self.lbl_thr = ttk.Label(e, text="")
        self.lbl_thr.grid(row=1, column=3, sticky="w", pady=(6, 0))
        ttk.Label(e, text="Silence gap (s):").grid(row=1, column=4, sticky="w", padx=(12, 0), pady=(6, 0))
        self.v_silence = tk.StringVar(value=str(self.cfg["silence"]))
        ttk.Spinbox(e, from_=0.2, to=2.0, increment=0.1, textvariable=self.v_silence, width=4).grid(row=1, column=5, sticky="w", padx=4, pady=(6, 0))
        self._thr_label()
        self.lbl_engine_info = ttk.Label(e, text="", style="Hint.TLabel")
        self.lbl_engine_info.grid(row=2, column=0, columnspan=6, sticky="w", pady=(6, 0))
        self._update_fit()

        # controls
        bar = ttk.Frame(frm)
        bar.pack(fill="x", pady=(10, 4))
        self.btn_toggle = ttk.Button(bar, text="▶  Start dubbing", command=self._toggle, style="Accent.TButton")
        self.btn_toggle.pack(side="left")
        self.lbl_state = ttk.Label(bar, text="idle")
        self.lbl_state.pack(side="left", padx=12)
        self.meter = ttk.Progressbar(bar, length=170, maximum=100)
        self.meter.pack(side="right")

        # log
        lg = ttk.Frame(frm)
        self.grip = ttk.Label(frm, text="◢", style="Hint.TLabel", cursor="size_nw_se")
        self.grip.pack(side="bottom", anchor="e", pady=(2, 0))
        self.grip.bind("<ButtonPress-1>", self._resize_start)
        self.grip.bind("<B1-Motion>", self._resize_drag)
        lg.pack(fill="both", expand=True)
        self.txt = tk.Text(lg, height=10, state="disabled", wrap="word", font=("Consolas", 9))
        sb = ttk.Scrollbar(lg, command=self.txt.yview)
        self.txt.configure(yscrollcommand=sb.set)
        self.txt.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")

    def _thr_label(self):
        try:
            self.lbl_thr.config(text=f"{self.v_thr.get():.3f}")
        except Exception:
            pass

    def _update_fit(self, *a):
        try:
            vram, ram = getattr(self, "hw", (None, None))
            m = self.v_model.get()
            info = WHISPER_INFO.get(m, WHISPER_INFO["large-v3"])
            parts = []
            parts.append(f"GPU {vram / 1024:.0f} GB VRAM" if vram else "no NVIDIA GPU detected")
            if ram:
                parts.append(f"RAM {ram / 1024:.0f} GB")
            if vram is None:
                fit = "needs an NVIDIA GPU for real-time"
            elif vram >= info["vram"]:
                fit = "fits ✓"
            else:
                fit = "tight — may fall back to CPU"
            self.lbl_engine_info.config(
                text=f"{' · '.join(parts)}   |   whisper {m}: {info['dl']} download, needs ~{info['vram'] / 1024:.0f} GB VRAM ({info['note']}) → {fit}")
        except Exception:
            pass

    # ---------- helpers ----------
    def _ui_log(self, s):
        self.ui_q.put(("log", s))

    def _append_log(self, line):
        self.txt.configure(state="normal")
        self.txt.insert("end", time.strftime("%H:%M:%S ") + str(line) + "\n")
        self.txt.see("end")
        self.txt.configure(state="disabled")

    def _pump(self):
        try:
            while True:
                kind, val = self.ui_q.get_nowait()
                if kind == "log":
                    self._append_log(val)
                elif kind == "rms":
                    self.meter["value"] = max(0.0, min(100.0, float(val) * 100.0))
                elif kind == "server":
                    if val is None:
                        self.lbl_server.config(text="◌ TTS server loading…", fg="#e0a800")
                        try:
                            self.btn_server.config(text="Starting…")
                        except Exception:
                            pass
                    elif val:
                        self.lbl_server.config(text="● TTS server ready (:8081)", fg="#1a7f37")
                        try:
                            self.btn_server.config(text="Stop TTS server")
                        except Exception:
                            pass
                    else:
                        self.lbl_server.config(text="○ TTS server not running", fg="#a00")
                        try:
                            self.btn_server.config(text="Start TTS server")
                        except Exception:
                            pass
                elif kind == "devices":
                    loops, outs, def_name = val
                    self.cap_map = {n: i for i, n in loops}
                    self.out_map = {n: i for i, n in outs}
                    self.cb_cap["values"] = [n for _, n in loops]
                    self.cb_out["values"] = [n for _, n in outs]
                    if loops:
                        pref = self.cfg.get("capture") or ""
                        self.v_cap.set(pref if pref in self.cap_map else (def_name or loops[0][1]))
                    if outs:
                        pref = self.cfg.get("output") or ""
                        if pref in self.out_map:
                            self.v_out.set(pref)
                        else:
                            self.v_out.set(next((n for _, n in outs if "Speakers" in n), outs[0][1]))
                elif kind == "apps":
                    self.app_map = {f"{n} (pid {p})": p for n, p in val}
                    self.cb_app["values"] = list(self.app_map.keys())
                    want = int(self.cfg.get("app_pid") or 0)
                    sel = next((k for k, v in self.app_map.items() if v == want), "")
                    if not sel:
                        sel = next(iter(self.app_map), "")
                    self.v_app.set(sel)
                elif kind == "state":
                    self.lbl_state.config(text=val)
                elif kind == "btn_idle":
                    self.btn_toggle.config(text="▶  Start dubbing")
        except queue.Empty:
            pass
        self.after(80, self._pump)

    def _server_poll(self):
        while True:
            if not getattr(self, "_server_starting", False):
                self.ui_q.put(("server", tts_healthy()))
            time.sleep(5)

    def _refresh_all(self):
        self._refresh_devices()
        self._refresh_apps()

    def _refresh_apps(self):
        def run():
            try:
                import comtypes
                try:
                    comtypes.CoInitialize()
                except Exception:
                    pass
                from pycaw.pycaw import AudioUtilities
                items = []
                seen = set()
                for s in AudioUtilities.GetAllSessions():
                    try:
                        p = s.Process
                        if p is None:
                            continue
                        name = p.name()
                        pid = s.ProcessId
                    except Exception:
                        continue
                    key = (name, pid)
                    if key in seen:
                        continue
                    seen.add(key)
                    try:
                        st = int(s.State)
                    except Exception:
                        st = 0
                    items.append((name, pid, st))
                items.sort(key=lambda t: (0 if t[2] == 1 else 1, t[0].lower()))
                self.ui_q.put(("apps", [(n, p) for n, p, _ in items]))
            except Exception as e:
                self._ui_log(f"app scan failed: {e}")

        threading.Thread(target=run, daemon=True).start()

    def _refresh_devices(self):
        def run():
            try:
                p = pa.PyAudio()
                loops = [(d["index"], d["name"]) for d in p.get_loopback_device_info_generator()]
                try:
                    def_name = p.get_default_wasapi_loopback()["name"]
                except Exception:
                    def_name = ""
                wasapi = p.get_host_api_info_by_type(pa.paWASAPI)["index"]
                outs = []
                for i in range(p.get_device_count()):
                    d = p.get_device_info_by_index(i)
                    if d.get("hostApi") == wasapi and d.get("maxOutputChannels", 0) >= 2 and not d.get("isLoopbackDevice", False):
                        outs.append((i, d["name"]))
                p.terminate()
                self.ui_q.put(("devices", (loops, outs, def_name)))
            except Exception as e:
                self._ui_log(f"device scan failed: {e}")

        threading.Thread(target=run, daemon=True).start()

    def _pick_ref(self):
        fn = filedialog.askopenfilename(
            title="Reference voice clip (3–30 s)",
            filetypes=[("Audio", "*.wav *.mp3 *.flac *.m4a *.ogg"), ("All files", "*.*")])
        if fn:
            self.v_ref.set(fn)

    def _autostart_server(self):
        try:
            if self.v_auto.get() and not tts_healthy():
                threading.Thread(target=self._ensure_server, daemon=True).start()
        except Exception:
            pass

    def _auto_toggled(self):
        self._autostart_server()

    def _ensure_server(self) -> bool:
        """server.ensure() with a yellow 'loading' state shown in the UI."""
        self._server_starting = True
        self.ui_q.put(("server", None))
        try:
            return self.server.ensure(self._ui_log)
        finally:
            self._server_starting = False
            self.ui_q.put(("server", tts_healthy()))

    def _server_btn_click(self):
        if getattr(self, "_server_starting", False):
            return

        def work():
            if tts_healthy():
                self._ui_log("stopping TTS server…")
                ok = self.server.stop(self._ui_log)
                self._ui_log("TTS server stopped" if ok else "no TTS server found to stop")
                self.ui_q.put(("server", tts_healthy()))
            else:
                self._ensure_server()

        threading.Thread(target=work, daemon=True).start()

    def _startup_check(self):
        try:
            st = components_status(self.v_model.get())
            miss = [k for k, ok in st.items() if not ok]
            if not miss:
                return
            self._append_log("missing components: " + ", ".join(miss) +
                             " — click 'Setup / Models…' to download them")
            model = self.v_model.get()
            lines = ["✗ " + COMPONENT_NAMES.get(k, k) for k in miss]
            if self._dialog(
                    "OpenDub — first-run setup",
                    "Some components are missing:\n\n" + "\n".join(lines) +
                    f"\n\nDownload them now? (whisper: {model} {WHISPER_INFO.get(model, WHISPER_INFO['large-v3'])['dl']})",
                    yesno=True):
                self._setup_models(confirm=False)
        except Exception:
            pass

    def _setup_models(self, confirm=True):
        model = self.v_model.get()
        st = components_status(model)
        lines = [("✓ " if ok else "✗ ") + COMPONENT_NAMES.get(k, k) + (f" [{model}]" if k == "whisper" else "")
                 for k, ok in st.items()]
        if all(st.values()):
            if confirm:
                self._dialog("OpenDub — models", "All components present:\n\n" + "\n".join(lines))
            return
        if confirm:
            wlines = "\n".join(f"  {k}: {v['dl']} download, ~{v['vram'] / 1024:.0f} GB VRAM — {v['note']}"
                               for k, v in WHISPER_INFO.items())
            info = WHISPER_INFO.get(model, WHISPER_INFO["large-v3"])
            ans = self._dialog(
                "OpenDub — download models",
                "Components:\n\n" + "\n".join(lines) +
                f"\n\nWhisper (chosen in Engine dropdown): {model} — {info['dl']}\n" + wlines +
                "\n\nDownload the missing ones now?\n(TTS model ~2.3 GB · llama.cpp ~220 MB)",
                yesno=True)
            if not ans:
                return
        self._ui_log("setup: checking/downloading missing components…")

        def run():
            try:
                setup_missing(model, self._ui_log)
            except Exception as e:
                self._ui_log(f"setup failed: {e}")

        threading.Thread(target=run, daemon=True).start()

    def _preview_voice(self):
        # snapshot Tk state on the UI thread (Tk calls from worker threads can hang)
        label = self.v_voice.get()
        ref_p = self.v_ref.get().strip()
        ref_t = self.v_reftext.get().strip()
        asset_p = self._voice_map.get(label)

        def run():
            if not self._ensure_server():
                self._ui_log("TTS server not available")
                return
            body = {"input": "This is a preview of the dubbing voice. The weather today is warm and calm.", "lang": "en"}
            if label == CUSTOM_VOICE_LABEL:
                if not ref_p or not os.path.isfile(ref_p):
                    self._ui_log("custom voice: pick a reference clip first")
                    return
                body["speaker_ref_b64"] = base64.b64encode(open(ref_p, "rb").read()).decode("ascii")
                if ref_t:
                    body["speaker_ref_text"] = ref_t
            elif asset_p and os.path.isfile(asset_p):
                body["speaker_ref_b64"] = base64.b64encode(open(asset_p, "rb").read()).decode("ascii")
            elif DEFAULT_REF.is_file():
                body["speaker_ref_b64"] = base64.b64encode(DEFAULT_REF.read_bytes()).decode("ascii")
                body["speaker_ref_text"] = DEFAULT_REF_TEXT
            try:
                r = requests.post(TTS_URL + "/tts", json=body, timeout=120)
                if r.status_code != 200:
                    self._ui_log(f"preview failed: HTTP {r.status_code}")
                    return
                f = TMP / "preview.wav"
                f.write_bytes(r.content)
                import winsound
                winsound.PlaySound(str(f), winsound.SND_FILENAME)
            except Exception as e:
                self._ui_log(f"preview error: {e}")

        threading.Thread(target=run, daemon=True).start()

    # ---------- start / stop ----------
    def _toggle(self):
        if self.engine is not None:
            eng = self.engine
            self.engine = None
            self.btn_toggle.config(text="▶  Start dubbing")
            self.lbl_state.config(text="idle")
            self._save_cfg()
            t = threading.Thread(target=eng.stop, daemon=True)
            t.start()
            self._stop_thread = t
            return
        if self.engine_busy:
            return
        cfg = self._collect_cfg()
        if cfg.get("capture_mode") == "app" and not cfg.get("app_pid"):
            self._dialog("OpenDub", "App mode: pick the stream app from the list (or use System loopback).")
            return
        st = components_status(cfg["model"])
        if not (st["llama"] and st["tts_model"] and st["tts_mmproj"]):
            self._dialog("OpenDub", "Models/runtime missing — click 'Setup / Models…' to download them.")
            return
        label = cfg.get("voice_label") or ""
        if label == DEFAULT_VOICE_LABEL and not st["voice_ref"]:
            self._dialog("OpenDub", "Default voice reference missing — click 'Setup / Models…' or pick a custom clip.")
            return
        if label == CUSTOM_VOICE_LABEL:
            if not cfg["ref_path"] or not os.path.isfile(cfg["ref_path"]):
                self._dialog("OpenDub", "Custom voice: pick a reference clip file (or choose the default voice).")
                return
        elif label != DEFAULT_VOICE_LABEL and label not in self._voice_map:
            self._dialog("OpenDub", "Voice choice not found — pick a listed voice or a custom clip.")
            return
        self._save_cfg()
        self.engine_busy = True
        self.btn_toggle.config(text="■  Stop")
        self.lbl_state.config(text="starting…")
        threading.Thread(target=self._start_engine, args=(cfg,), daemon=True).start()

    def _start_engine(self, cfg):
        try:
            prev = getattr(self, "_stop_thread", None)
            if prev is not None and prev.is_alive():
                prev.join(timeout=6.0)
            ok = tts_healthy()
            if not ok:
                if cfg.get("auto_server", True):
                    ok = self._ensure_server()
                else:
                    ok = False
            if not ok:
                self._ui_log("TTS server not ready — press 'Start TTS server'")
                self.ui_q.put(("state", "error: TTS server not running"))
                self.ui_q.put(("btn_idle", True))
                return
            ref_b64 = None
            ref_text = ""
            label = cfg.get("voice_label") or ""
            if label == CUSTOM_VOICE_LABEL:
                ref_b64 = base64.b64encode(open(cfg["ref_path"], "rb").read()).decode("ascii")
                ref_text = cfg.get("ref_text", "")
            elif label in self._voice_map:
                ref_b64 = base64.b64encode(open(self._voice_map[label], "rb").read()).decode("ascii")
                ref_text = ""
            elif DEFAULT_REF.is_file():
                ref_b64 = base64.b64encode(DEFAULT_REF.read_bytes()).decode("ascii")
                ref_text = DEFAULT_REF_TEXT
            eng = DubEngine(cfg, ref_b64,
                            log=lambda s: self.ui_q.put(("log", s)),
                            on_rms=lambda v: self.ui_q.put(("rms", v)),
                            ref_text=ref_text)
            self.engine = eng
            eng.start()
            self.ui_q.put(("state", "listening — dubbing live"))
        except Exception as e:
            self._ui_log(f"start failed: {e}")
            self.ui_q.put(("state", "error"))
            self.ui_q.put(("btn_idle", True))
        finally:
            self.engine_busy = False

    # ---------- lifecycle ----------
    def _on_close(self):
        self._save_cfg()
        try:
            if self.engine:
                self.engine.stop()
        except Exception:
            pass
        try:
            self.server.stop(lambda s: None)
        except Exception:
            try:
                self.server.shutdown()
            except Exception:
                pass
        self.destroy()


def main():
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    if _DEPS_ERR is not None:
        r = tk.Tk()
        r.withdraw()
        venv_dir = ROOT / ".venv"
        venv_py = venv_dir / "Scripts" / "python.exe"
        use_venv = messagebox.askyesnocancel(
            "OpenDub — missing Python packages",
            f"Missing packages:\n{_DEPS_ERR}\n\n"
            "Install into a private virtual environment in the app folder (.venv)?\n\n"
            "Yes  →  create .venv here and install there (recommended; keeps your Python clean)\n"
            "No   →  install into this Python:\n"
            f"          {sys.executable}\n"
            "Cancel → quit")
        if use_venv is None:
            r.destroy()
            return
        try:
            if use_venv:
                if not venv_py.exists():
                    import venv as _venv
                    _venv.create(str(venv_dir), with_pip=True)
                subprocess.run([str(venv_py), "-m", "pip", "install", "-r", str(ROOT / "requirements.txt")],
                               check=False)
                messagebox.showinfo("OpenDub", "Packages installed into .venv — OpenDub.cmd will use it automatically. Start OpenDub again.")
            else:
                subprocess.run([sys.executable, "-m", "pip", "install", "-r", str(ROOT / "requirements.txt")],
                               check=False)
                messagebox.showinfo("OpenDub", "Install finished. Start OpenDub again.")
        except Exception as e:
            messagebox.showerror("OpenDub", f"pip failed: {e}")
        r.destroy()
        return
    app = OpenDubApp()
    if "--selftest" in sys.argv:
        def _fin():
            try:
                print("SELFTEST server:", app.lbl_server.cget("text"))
                print("SELFTEST dark:", bool(app.v_dark.get()), "| theme:", ttk.Style(app).theme_use())
                print("SELFTEST devices: cap=%d out=%d | selected cap=%r out=%r" % (
                    len(app.cap_map), len(app.out_map), app.v_cap.get(), app.v_out.get()))
                print("SELFTEST log lines:", app.txt.get("1.0", "end").strip().splitlines())
            except Exception as e:
                print("SELFTEST error:", repr(e))
            finally:
                try:
                    app._on_close()
                except Exception:
                    pass
        app.after(4500, _fin)
    app.mainloop()


if __name__ == "__main__":
    main()
