#!/usr/bin/env python
# opendub.pyw — OpenDub: local live translation & dubbing desktop app (any language -> English; tkinter GUI)
# Voice: Qwen3-TTS via llama-server /tts · STT+MT: faster-whisper transcribe → Hy-MT3 (direct translate fallback) · capture: WASAPI loopback
# Launch: double-click OpenDub.cmd (pythonw, no console window).
from __future__ import annotations

import base64
import io
import json
import math
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path

# pythonw.exe has no console: sys.stdout / sys.stderr are None, which breaks libraries that
# print progress (huggingface_hub / tqdm -> "'NoneType' object has no attribute 'write'").
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8", errors="replace")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8", errors="replace")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

IS_WIN = os.name == "nt"
IS_LINUX = sys.platform.startswith("linux")


def _is_wsl() -> bool:
    if not IS_LINUX:
        return False
    try:
        if os.environ.get("WSL_DISTRO_NAME") or os.path.exists("/mnt/wslg/PulseServer"):
            return True
        return "microsoft" in Path("/proc/version").read_text(errors="ignore").lower()
    except Exception:
        return False


IS_WSL = _is_wsl()
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)   # hide helper consoles (nvidia-smi, netstat, pip, ...)
AUDIO_OUTPUT_BUFFER_FRAMES = 4096   # ~85 ms at 48 kHz: absorbs GIL/CPU jitter from chunk VAD/Whisper
STEM_BUS_SR = 48000
STEM_BUS_CALIBRATION_SECONDS = 1.0
STEM_BUS_PREFILL_SECONDS = 0.30
STEM_BUS_RING_SECONDS = 3.0
STEM_BUS_RETRY_SECONDS = 5.0
STEM_BUS_NOMINAL_DELAY_FRAMES = 2528   # HarmoChrono sep_base_48k: 1568 pad + 2*480 lookahead
SPEECH_MUSIC_DUCK_GAIN = 0.16          # speech_over_music original bed: hold at -16 dB while speech active/queued
SPEECH_MUSIC_DUCK_ATTACK_S = 0.12
SPEECH_MUSIC_DUCK_RELEASE_S = 1.0

if IS_WSL and not os.environ.get("HF_HOME"):
    # WSL convenience: reuse the Windows Hugging Face cache instead of downloading models again
    try:
        for _cand in sorted(Path("/mnt/c/Users").glob("*/.cache/huggingface")):
            if (_cand / "hub").is_dir():
                os.environ["HF_HOME"] = str(_cand)
                break
    except Exception:
        pass


def _wsl_ip() -> str:
    """WSL2 mirrored networking: Linux listeners on 127.0.0.1 are shadowed by the Windows
    loopback, so services bind 0.0.0.0 and are reached through the WSL interface IP."""
    try:
        out = subprocess.run(["hostname", "-I"], capture_output=True, text=True, timeout=3).stdout.split()
        if out:
            return out[0]
    except Exception:
        pass
    return "127.0.0.1"


_DEPS_ERR = None
try:
    import numpy as np
    import requests
    from scipy.signal import resample_poly
    if IS_WIN:
        import pyaudiowpatch as pa
    else:
        pa = None      # Linux audio goes through scripts/pulse.py (PulseAudio tools)
except Exception as _e:  # missing pip packages -> app still opens and offers to install
    _DEPS_ERR = _e
    np = pa = requests = None

    def resample_poly(*a, **k):
        raise RuntimeError("numpy/scipy not installed")

ROOT = Path(__file__).resolve().parent


def app_version() -> str:
    """Running app version from the VERSION file ('' when unavailable)."""
    try:
        lines = (ROOT / "VERSION").read_text(encoding="utf-8").splitlines()
        return lines[0].strip() if lines else ""
    except Exception:
        return ""


PROJECT_URL = "https://github.com/rugabunda/OpenDub"


if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
# local-first layout (self-contained app folder); optional OPENDUB_LLAMA_DIR override
LLAMA_BIN = "llama-server.exe" if IS_WIN else "llama-server"
if IS_WIN:
    LLAMA_DIRS = [ROOT / "llama-cpp"]
else:
    LLAMA_DIRS = [ROOT / "llama-cpp-linux", ROOT / "llama-cpp"]
_env_llama_dir = os.environ.get("OPENDUB_LLAMA_DIR", "").strip()
if _env_llama_dir:
    LLAMA_DIRS.insert(0, Path(_env_llama_dir).expanduser())
MODELS_DIR = ROOT / "models"
ASSETS_DIR = ROOT / "assets"
TTS_MODEL = MODELS_DIR / "Qwen3-TTS-12Hz-1.7B-Base-Q8_0.gguf"   # default Q8_0 path (use tts_model_path for selection)
TTS_MMPROJ = MODELS_DIR / "mmproj-Qwen3-TTS-12Hz-1.7B-Base-Q8_0.gguf"
DEFAULT_REF = MODELS_DIR / "zen-default-voice-ref.wav"
DEFAULT_REF_ASSET = ASSETS_DIR / "zen-default-voice-ref.wav"     # bundled fallback copy (git-tracked)
DEFAULT_REF_TEXT = ("The Minister of Interior said that the city is witnessing a rise in temperature levels "
                    "this week and advised residents to drink plenty of water and avoid going out in the open.")
# Optional FireRedVAD AED music/speech detector (FireRedTeam/FireRedVAD, Apache-2.0, CPU ONNX):
MUSIC_GATE_MODEL = MODELS_DIR / "fireredvad_aed.onnx"
MUSIC_GATE_CMVN = MODELS_DIR / "firered_cmvn.ark"
MUSIC_GATE_MODEL_SIZE = 2390544
MUSIC_GATE_CMVN_SIZE = 1311
MUSIC_GATE_MODEL_URL = ("https://raw.githubusercontent.com/FireRedTeam/FireRedVAD/main/"
                        "pretrained_models/onnx_models/fireredvad_aed.onnx")
MUSIC_GATE_CMVN_URL = ("https://raw.githubusercontent.com/FireRedTeam/FireRedVAD/main/"
                       "pretrained_models/onnx_models/cmvn.ark")
# Optional live music splitter: HarmoChrono (package + sep_base_48k FP16/INT8 weights; weights CC-BY-NC-SA-4.0)
HARMOCRONO_CACHE_DIR = MODELS_DIR / ".cache" / "harmochrono-hf"
HARMOCRONO_REPO_ID = "VoVanPhuc/HarmoChrono"
HARMOCRONO_PACKAGE_SPEC = "harmochrono>=1.2.0"
HARMOCRONO_MODEL_FILES = ("config.json", "sep_base_48k/model_fp16.onnx", "sep_base_48k/model_int8.onnx")
HARMOCRONO_DL_LABEL = "~46 MB weights + package"
BG_DEMUCS_LABEL = "Keep background music/noise (Demucs removes voices — App mode)"
BG_HARMOCRONO_LABEL = "Keep background music/noise (HarmoChrono removes voices — App mode)"
VOICES_DIR = ASSETS_DIR / "voices"
# Every voice is a reference clip for Qwen3-TTS zero-shot voice cloning: the SAME timbre speaks
# every target language (the language comes from Target language, not from the voice label).
DEFAULT_VOICE_LABEL = "Bundled voice (reference clip)"
REALTIME_CLONE_LABEL = "Realtime clone (unlimited live speakers)"   # per-chunk fresh clone
REALTIME_CLONE_SINGLE_LABEL = "Realtime clone (1 live speaker)"     # locked ~8 s profile, diarization off
REALTIME_CLONE_SINGLE_DIAR_LABEL = "Realtime clone (up to 8 live speakers)"  # locked profile per tracked speaker
REALTIME_CLONE_SINGLE_LABELS = (REALTIME_CLONE_SINGLE_LABEL, REALTIME_CLONE_SINGLE_DIAR_LABEL)
REALTIME_CLONE_LABELS = (REALTIME_CLONE_LABEL,) + REALTIME_CLONE_SINGLE_LABELS
CUSTOM_VOICE_LABEL = "Custom reference clip… (use the file below)"
VOICE_HINT = "Any voice speaks every target language — the timbre is cloned, the language follows Target language."

# ---- UI language (app interface: English + all Target languages + العربية; "auto" = OS UI language) ----
# Tables + selector labels live in scripts/ui_i18n.py (UI_LANGS, UI_STRINGS, _t, set_ui_lang, …).
from ui_i18n import (  # noqa: E402
    UI_LANGS, UI_LANG_LABEL_BY_CODE, UI_LANG_CODE_BY_LABEL, set_ui_lang, _t, current_ui_lang,
    ui_target_label as _i18n_target_label, INFO_TIPS, TARGET_HINT_EN,
)
from chunker import (  # noqa: E402
    CHUNK_OVERLAP_S, CHUNK_OVERLAP_MIN, CHUNK_OVERLAP_MAX,
    chunk_overlap_seconds, effective_overlap_seconds, chunk_ramp_limits, CHUNK_RAMP_IDLE_RESET_S, _VadChunker,
    OverlapState,
)
from speech_guide import SpeechGuide, is_speech_active, merge_segment_meta  # noqa: E402
from live_queue import take_live_cue  # noqa: E402
from incident_ring import IncidentRecorder, SpeechNoChunkTrigger, SustainedCondition  # noqa: E402
from config_store import (  # noqa: E402
    _as_float, live_auto_reset_seconds, live_auto_reset_due, normalize_config, record_mode_value,
    same_lang_bypass_enabled, same_lang_bypass_mode, should_bypass_mt, target_uses_mt,
)
from mt_glossary import glossary_prompt_prefix, load_glossary  # noqa: E402
from mt_models import (  # noqa: E402
    MT_MODELS, DEFAULT_MT_MODEL, mt_model_key, mt_model_meta, mt_model_display_key,
    demucs_gpu_fits_stack, format_size as format_mt_size, GPU_DEMUCS_PEAK_MIB, MOE_CACHE_MAX_MIB,
    live_stack_peak_mib, moe_cache_mib, moe_full_gpu_fits, moe_full_gpu_required_mib, mt_extra_args,
    normalize_moe_cache_override,
)
from tts_models import (  # noqa: E402
    TTS_MODELS, DEFAULT_TTS_QUANT, TTS_MMPROJ_FILE, TTS_MMPROJ_SIZE, TTS_MMPROJ_REPO,
    tts_quant_key, tts_model_meta, is_blackwell,
)
from model_recommend import recommend_models, describe_recommendation, default_lang_lock  # noqa: E402
from text_guard import TextGuardState, source_label_kind  # noqa: E402
from transcribe_policy import get_whisper_policy, transcribe_with_policy  # noqa: E402
from language_state import LanguageState  # noqa: E402
from music_gate import (  # noqa: E402
    WindowMusicGate, MusicGateStream, ExponentialGainRamp, RampedLayerGain, DuckGain, MUSIC_DUCK_GAIN,
    relative_start_gain,
)
from music_scene import MusicSceneRouter  # noqa: E402
from music_gate import (  # noqa: E402
    DEFAULT_WINDOW_S as MUSIC_GATE_WINDOW_S, DEFAULT_HOP_S as MUSIC_GATE_HOP_S,
    SPEECH_GUIDE_WINDOW_S, SPEECH_GUIDE_HOP_S,
)
from voice_book import (  # noqa: E402
    LIVE_VOICE_MAX_S, LIVE_VOICE_HARD_MAX_S, LIVE_VOICE_MIN_S, LIVE_VOICE_GAP_MS, LIVE_VOICE_FADE_MS,
    split_active_speech, normalize_voice_ref, _fade_piece, join_voice_pieces, wav16_b64, LiveVoiceBook,
)
from log_util import log_swallowed_once  # noqa: E402
from output_recorder import OutputRecorder  # noqa: E402
from audio_speed import (  # noqa: E402
    DEFAULT_SPEED, SPEED_MIN, SPEED_MAX, SPEED_STEP, clamp_playback_speed,
    pitch_preserve_speed,
)


def _ui_target_label(lbl: str) -> str:
    """Display label for a target-language combobox entry in the current UI language."""
    return _i18n_target_label(lbl, current_ui_lang())


def target_ui_code(label: str) -> str:
    """Resolve a (possibly translated) target-language combobox label back to its code ('auto' included)."""
    label = (label or "").strip()
    if label in TARGET_CODE_BY_LABEL:
        return TARGET_CODE_BY_LABEL[label]
    for code, lbl, _ in TARGET_LANGS:
        if _ui_target_label(lbl) == label:
            return code
    if _ui_target_label(AUTO_TARGET_LABEL) == label:
        return "auto"
    return "auto"


LEGACY_VOICE_LABELS = {
    "Native English — default (bundled)": DEFAULT_VOICE_LABEL,
    # Realtime clone is now the out-of-the-box default; configs that saved the previous built-in
    # default switch to it, while the bundled reference clip stays selectable.
    "Default voice (bundled)": REALTIME_CLONE_LABEL,
    "Realtime clone (live speaker)": REALTIME_CLONE_LABEL,
}


def voice_display_label(stem: str) -> str:
    """'male_06_australian' -> 'Male 06 · Australian'; 'female_03' -> 'Female 03'."""
    parts = [p for p in str(stem).split("_") if p]
    if not parts:
        return str(stem)
    head = [parts[0].capitalize()]
    rest = []
    for p in parts[1:]:
        if p.isdigit():
            head.append(p)
        else:
            rest.append(p.capitalize())
    s = " ".join(head)
    if rest:
        s += " · " + " ".join(rest)
    return s


def _voice_label_aliases() -> dict:
    """Old saved voice labels -> current display labels (config compatibility)."""
    al = dict(LEGACY_VOICE_LABELS)
    try:
        if VOICES_DIR.is_dir():
            for f in VOICES_DIR.glob("*.wav"):
                old = f.stem.replace("_", " ")
                new = voice_display_label(f.stem)
                if old != new:
                    al[old] = new
    except Exception:
        pass
    return al


def list_voice_choices():
    """[(label, ref_path)] — realtime clone (default), bundled voice, assets/voices/*.wav, custom."""
    out = [(REALTIME_CLONE_LABEL, "live"), (REALTIME_CLONE_SINGLE_DIAR_LABEL, "live"),
           (DEFAULT_VOICE_LABEL, None)]
    try:
        if VOICES_DIR.is_dir():
            for f in sorted(VOICES_DIR.glob("*.wav")):
                out.append((voice_display_label(f.stem), str(f)))
    except Exception:
        pass
    out.append((CUSTOM_VOICE_LABEL, "custom"))
    return out


# Optional voice-assist models (downloaded by Setup / Models…):
#  • gender voice classifier — syntropicsignal-ai/gender-voice-classifier (MIT, 0.64 MB ONNX, 40 MFCCs)
#  • speaker diarization — polyvoice 1.0.0 models (~8.5 MB: powerset_int8.onnx + resnet34_int8.onnx + PLDA)
#  • background voice remover — HT-Demucs FT vocals specialist (MIT, 158 MB ONNX, fp16 weights; StemSplit
#    export of Meta's HT-Demucs): instrumental = mix − vocals, keeps music/noise while removing voices
GENDER_MODEL = MODELS_DIR / "gender_classifier_200k.onnx"
GENDER_MODEL_SIZE = 670311
GENDER_MODEL_URL = ("https://huggingface.co/syntropicsignal-ai/gender-voice-classifier/resolve/main/"
                    "gender_classifier_200k.onnx")
POLYVOICE_DIR = MODELS_DIR / "polyvoice"
POLYVOICE_FILES = ("powerset_int8.onnx", "resnet34_int8.onnx", "plda_lda.npy", "plda_mean1.npy",
                   "plda_mean2.npy", "plda_mu.npy", "plda_phi_computed.npy", "plda_transform.npy")
DEMUCS_MODEL = MODELS_DIR / "demucs" / "htdemucs_ft_vocals_fp16weights.onnx"
DEMUCS_MODEL_SIZE = 165612636
DEMUCS_MODEL_URL = ("https://huggingface.co/StemSplitio/htdemucs-ft-vocals-onnx/resolve/main/"
                    "htdemucs_ft_vocals_fp16weights.onnx")


def normalize_background_device(value) -> str:
    """Background separator device config -> canonical "cpu" or "cuda"."""
    return "cuda" if str(value or "").strip().lower() in ("cuda", "gpu") else "cpu"


def _app_python_exe() -> str:
    """Interpreter owning this app's packages (venv python when running from .venv)."""
    try:
        rel = ("Scripts", "python.exe") if IS_WIN else ("bin", "python")
        cand = Path(sys.prefix).joinpath(*rel)
        if cand.is_file():
            return str(cand)
    except Exception:
        pass
    return sys.executable


_PROBE_ORT_SCRIPT = r"""
import json, sysconfig, sys
try:
    sys.path.insert(0, __SCRIPTS_DIR__)
    from ort_dll_paths import prepare_cuda_dll_paths, activate_gpu_overlay
    activate_gpu_overlay()
    prepare_cuda_dll_paths()
except Exception:
    pass
out = {"providers": [], "version": "", "file": "", "error": "", "preload_error": "",
       "gpu_dist": "", "gpu_dist_path": "", "cpu_dist": "", "cpu_dist_path": "", "purelib": "",
       "cuda_version": "", "cuda_dlls_ok": True, "missing_dlls": []}
try:
    import importlib.metadata as md
    out["purelib"] = sysconfig.get_paths().get("purelib", "")
    for name, key in (("onnxruntime-gpu", "gpu"), ("onnxruntime", "cpu")):
        try:
            dist = md.distribution(name)
            out[key + "_dist"] = dist.version
            out[key + "_dist_path"] = str(dist.locate_file(""))
        except Exception:
            pass
    import onnxruntime as o
    out["version"] = str(getattr(o, "__version__", ""))
    out["file"] = str(getattr(o, "__file__", ""))
    try:
        fn = getattr(o, "preload_dlls", None)
        if callable(fn):
            fn()
    except Exception as e:
        out["preload_error"] = str(e)
    out["cuda_version"] = str(getattr(o, "cuda_version", "") or "")
    out["providers"] = list(o.get_available_providers())
    if sys.platform == "win32":
        if "CUDAExecutionProvider" in out["providers"]:
            import ctypes
            major = out["cuda_version"].split(".")[0] if out["cuda_version"] else "13"
            needed = [f"cudart64_{major}.dll", f"cublas64_{major}.dll",
                      f"cublasLt64_{major}.dll", "cudnn64_9.dll"]
            missing = []
            for dll in needed:
                try:
                    ctypes.CDLL(dll)
                except Exception:
                    missing.append(dll)
            out["missing_dlls"] = missing
            out["cuda_dlls_ok"] = not missing
        else:
            out["cuda_dlls_ok"] = False
except Exception as e:
    out["error"] = str(e)
print(json.dumps(out))
"""


def _probe_ort_details(python_exe: str, timeout: float = 60.0) -> dict:
    """Probe ONNX Runtime in a fresh subprocess (overlay active, CUDA/cuDNN DLLs registered)."""
    import json as _json
    out = {"providers": [], "version": "", "file": "", "error": "", "preload_error": "",
           "gpu_dist": "", "gpu_dist_path": "", "cpu_dist": "", "cpu_dist_path": "", "purelib": "",
           "cuda_version": "", "cuda_dlls_ok": not IS_WIN, "missing_dlls": []}
    try:
        code = _PROBE_ORT_SCRIPT.replace("__SCRIPTS_DIR__", repr(str(ROOT / "scripts")))
        r = subprocess.run(
            [str(python_exe), "-c", code],
            capture_output=True, text=True, timeout=timeout,
            creationflags=(NO_WINDOW if IS_WIN else 0))
        lines = [ln.strip() for ln in (r.stdout or "").splitlines() if ln.strip()]
        if lines:
            try:
                data = _json.loads(lines[-1])
                if isinstance(data, dict):
                    out.update(data)
            except Exception:
                pass
        if r.returncode != 0 and not out.get("error"):
            err_lines = (r.stderr or r.stdout or "").strip().splitlines()
            out["error"] = err_lines[-1] if err_lines else f"probe exit {r.returncode}"
    except Exception as e:
        out["error"] = _short_err(e)
    try:
        out["providers"] = list(out.get("providers") or [])
    except Exception:
        out["providers"] = []
    return out


def _probe_ort_providers(python_exe: str, timeout: float = 60.0):
    info = _probe_ort_details(python_exe, timeout=timeout)
    return set(info.get("providers") or []), (info.get("preload_error") or info.get("error") or "")


def _cuda_ready(info: dict) -> bool:
    """True when CUDA is listed AND required CUDA/cuDNN runtime DLLs actually load (Windows)."""
    if "CUDAExecutionProvider" not in set((info or {}).get("providers") or []):
        return False
    return bool((info or {}).get("cuda_dlls_ok", not IS_WIN))


def _missing_dll_text(info: dict) -> str:
    miss = list((info or {}).get("missing_dlls") or [])
    return f"; missing DLLs: {', '.join(miss)}" if miss else ""


def background_cuda_available() -> bool:
    """True when overlay-aware ONNX Runtime exposes CUDA AND required CUDA/cuDNN DLLs load."""
    info = _probe_ort_details(_app_python_exe(), timeout=25.0)
    return _cuda_ready(info)


def _pip_run(python_exe: str, args: list, timeout: float = 600.0):
    return subprocess.run([str(python_exe), "-m", "pip"] + list(args),
                          capture_output=True, text=True, timeout=timeout,
                          creationflags=(NO_WINDOW if IS_WIN else 0))


def _path_is_within(child, parent) -> bool:
    try:
        c = os.path.normcase(str(Path(child).resolve()))
        base = os.path.normcase(str(Path(parent).resolve())).rstrip("\\/")
        return c == base or c.startswith(base + os.sep)
    except Exception:
        return False


def _gpu_overlay_dir(purelib):
    try:
        from ort_dll_paths import ORT_GPU_DIR_NAME
    except Exception:
        ORT_GPU_DIR_NAME = "opendub_ort_gpu"
    return Path(purelib) / ORT_GPU_DIR_NAME


def _local_gpu_overlay_present() -> bool:
    """Cheap filesystem check for the overlay (no subprocess/ORT import) for instant UI paint."""
    try:
        import sysconfig
        try:
            from ort_dll_paths import ORT_GPU_DIR_NAME
        except Exception:
            ORT_GPU_DIR_NAME = "opendub_ort_gpu"
        p = Path(sysconfig.get_paths().get("purelib", "")) / ORT_GPU_DIR_NAME
        return (p / "onnxruntime").is_dir()
    except Exception:
        return False


def _local_gpu_overlay_info(info):
    """Return `(proper_local_install, overlay_path)` for an overlay-only onnxruntime-gpu install."""
    try:
        purelib = info.get("purelib") or ""
        if not purelib:
            return False, None
        overlay = _gpu_overlay_dir(purelib)
        if not (overlay / "onnxruntime").is_dir():
            return False, overlay
        gpu_path = info.get("gpu_dist_path") or ""
        ort_file = info.get("file") or ""
        ok = bool(info.get("gpu_dist") and info.get("version")
                  and info.get("gpu_dist") == info.get("version")
                  and gpu_path and _path_is_within(gpu_path, overlay)
                  and ort_file and _path_is_within(ort_file, gpu_path))
        return ok, overlay
    except Exception:
        return False, None


def _nv_pkg_present(overlay: Path, prefixes) -> bool:
    try:
        nv = Path(overlay) / "nvidia"
        if not nv.is_dir():
            return False
        for child in nv.iterdir():
            low = child.name.lower()
            if any(low == p or low.startswith(p) for p in prefixes):
                return True
    except Exception:
        pass
    return False


def _install_gpu_runtime_dlls(py: str, overlay: Path, info: dict, emit, timeout: float):
    """Install NVIDIA cuDNN/CUDA runtime wheel packages into the overlay when CUDA DLLs are missing.

    Stage 1 installs cuDNN 9 only (covers machines that already have the CUDA 13 runtime on PATH);
    Stage 2 adds CUDA 13 runtime/cuBLAS/cuFFT/cuRAND/NVRTC for truly clean machines.
    Returns `(cuda_ready, info, error_message)`.
    """

    def _probe():
        i = _probe_ort_details(py)
        return _cuda_ready(i), i

    if _cuda_ready(info):
        return True, info, ""
    nv = Path(overlay) / "nvidia"
    if not _nv_pkg_present(overlay, ("cudnn", "nvidia-cudnn")):
        emit("background GPU: downloading NVIDIA cuDNN 9 for onnxruntime-gpu (~1 GB installed)…")
        try:
            r = _pip_run(py, ["install", "--upgrade", "--target", str(overlay), "nvidia-cudnn-cu13"], timeout)
        except Exception as e:
            return False, info, f"cuDNN runtime install failed: {_short_err(e)}"
        if r.returncode != 0:
            tail = ((r.stderr or "") + " | " + (r.stdout or "")).strip().splitlines()[-2:]
            return False, info, f"cuDNN runtime install failed: {' '.join(tail)[:240]}"
        ready, info = _probe()
        if ready:
            return True, info, ""
    if not _nv_pkg_present(overlay, ("cublas", "cuda_runtime", "cuda-runtime")):
        emit("background GPU: downloading NVIDIA CUDA 13 runtime DLL packages (~0.8–1 GB installed)…")
        pkgs = ["nvidia-cuda-runtime", "nvidia-cublas", "nvidia-cufft", "nvidia-curand", "nvidia-cuda-nvrtc"]
        try:
            r = _pip_run(py, ["install", "--upgrade", "--target", str(overlay)] + pkgs, timeout)
        except Exception as e:
            return False, info, f"CUDA runtime DLL install failed: {_short_err(e)}"
        if r.returncode != 0:
            tail = ((r.stderr or "") + " | " + (r.stdout or "")).strip().splitlines()[-2:]
            return False, info, f"CUDA runtime DLL install failed: {' '.join(tail)[:240]}"
        ready, info = _probe()
        if ready:
            return True, info, ""
    ready, info = _probe()
    return ready, info, ""


def install_onnxruntime_gpu(log=print, python_exe=None, timeout: float = 600.0, tmp_root=None):
    """Install onnxruntime-gpu into a dedicated overlay inside the app venv and verify CUDA.

    The overlay (`<venv site-packages>/opendub_ort_gpu`) shadows CPU onnxruntime via sys.path only
    while present, so base/venv CPU `onnxruntime` is untouched and removal is clean. If CUDA DLLs
    are missing (fresh Windows machine), NVIDIA cuDNN 9 / CUDA 13 runtime wheel packages are
    downloaded into the same overlay automatically. Returns `(cuda_provider_available, message)`.
    """
    import tempfile
    emit = log if callable(log) else (lambda _s: None)
    py = str(python_exe or _app_python_exe())
    info = _probe_ort_details(py)
    provs = set(info.get("providers") or [])
    if _cuda_ready(info):
        return True, "onnxruntime CUDAExecutionProvider is already available"

    def _tail(r, limit=260):
        txt = ((getattr(r, "stderr", "") or "") + "\n" + (getattr(r, "stdout", "") or "")).strip()
        lines = [ln for ln in txt.splitlines() if ln.strip()]
        return " | ".join(lines[-3:])[-limit:] if lines else f"exit {getattr(r, 'returncode', '?')}"

    proper, overlay = _local_gpu_overlay_info(info)
    if overlay is None:
        return False, "Cannot locate the app site-packages directory for onnxruntime-gpu install"

    if not proper:
        root = Path(tmp_root) if tmp_root is not None else TMP
        try:
            root.mkdir(parents=True, exist_ok=True)
            work = Path(tempfile.mkdtemp(prefix="ortgpu-", dir=str(root)))
        except Exception:
            work = Path(tempfile.mkdtemp(prefix="ortgpu-"))
        try:
            emit("background GPU: downloading onnxruntime-gpu (~250–300 MB, one-time; installing into app .venv)…")
            try:
                dl = _pip_run(py, ["download", "--only-binary=:all:", "--no-deps", "--dest", str(work),
                                   "onnxruntime-gpu"], timeout)
            except Exception as e:
                return False, f"pip download failed: {_short_err(e)}"
            if dl.returncode != 0:
                return False, f"pip download failed (network/disk or pip unavailable): {_tail(dl)}"
            if not list(work.glob("onnxruntime_gpu-*.whl")):
                return False, "pip download produced no onnxruntime-gpu wheel"
            shutil.rmtree(overlay, ignore_errors=True)
            emit("background GPU: installing onnxruntime-gpu into the app environment…")
            try:
                inst = _pip_run(py, ["install", "--no-index", "--find-links", str(work), "--no-deps",
                                     "--target", str(overlay), "onnxruntime-gpu"], timeout)
            except Exception as e:
                inst = None
                inst_err = _short_err(e)
            if inst is None or inst.returncode != 0:
                reason = inst_err if inst is None else _tail(inst)
                shutil.rmtree(overlay, ignore_errors=True)   # clean rollback: CPU onnxruntime remains active
                return False, f"pip install onnxruntime-gpu failed: {reason}"
            info = _probe_ort_details(py)
            if _cuda_ready(info):
                emit(f"background GPU: onnxruntime-gpu {info.get('version')} ready "
                     f"(providers: {','.join(sorted(info.get('providers') or []))})")
                return True, (f"onnxruntime-gpu {info.get('version')} installed (CUDAExecutionProvider available) "
                              "— GPU background separator is ready")
        finally:
            try:
                shutil.rmtree(work, ignore_errors=True)
            except Exception:
                pass

    ready, info2, rt_err = _install_gpu_runtime_dlls(py, overlay, info, emit, timeout)
    provs2 = set(info2.get("providers") or [])
    if ready or _cuda_ready(info2):
        emit(f"background GPU: onnxruntime-gpu {info2.get('version') or info.get('version')} ready "
             f"(providers: {','.join(sorted(provs2))})")
        return True, (f"onnxruntime-gpu {info2.get('version') or info.get('version')} installed "
                      "(CUDAExecutionProvider available) — GPU background separator is ready")
    if rt_err:
        return False, f"{rt_err} — CPU fallback remains"
    detail = info2.get("preload_error") or info2.get("error") or ""
    return False, (f"onnxruntime-gpu {info2.get('version') or info.get('version') or ''} installed, but "
                   f"CUDAExecutionProvider is unavailable (providers: {','.join(sorted(provs2)) or 'none'}"
                   + (f"; {detail[:180]}" if detail else "") + _missing_dll_text(info2)
                   + "); needs CUDA 13 runtime + cuDNN 9 DLLs — CPU fallback remains")


def remove_onnxruntime_gpu(python_exe=None, log=print):
    """Delete the venv-local onnxruntime-gpu overlay (leaves CPU onnxruntime intact)."""
    emit = log if callable(log) else (lambda _s: None)
    py = str(python_exe or _app_python_exe())
    info = _probe_ort_details(py)
    overlay = None
    try:
        purelib = info.get("purelib") or ""
        if purelib:
            overlay = _gpu_overlay_dir(purelib)
    except Exception:
        overlay = None
    if overlay is None or not overlay.is_dir():
        return False, "onnxruntime-gpu is not installed in the app environment"
    size = 0
    try:
        for f in overlay.rglob("*"):
            if f.is_file():
                size += f.stat().st_size
    except Exception:
        pass
    try:
        shutil.rmtree(overlay)
    except Exception as e:
        return False, f"Could not remove onnxruntime-gpu: {_short_err(e)}"
    mb = size / (1024.0 * 1024.0)
    emit(f"background GPU: removed onnxruntime-gpu from app environment ({mb:.0f} MiB freed)")
    return True, f"onnxruntime-gpu removed from the app environment ({mb:.0f} MiB freed) — CPU onnxruntime active"

def bank_voice_files() -> dict:
    """{display label: Path} for assets/voices/*.wav."""
    out = {}
    try:
        if VOICES_DIR.is_dir():
            for f in sorted(VOICES_DIR.glob("*.wav")):
                out[voice_display_label(f.stem)] = f
    except Exception:
        pass
    return out


def bank_voice_labels(gender=None) -> list:
    """Voice-bank labels; with gender='male'/'female' only clips whose stem starts with that gender."""
    files = bank_voice_files()
    if not gender:
        return list(files.keys())
    return [lbl for lbl, f in files.items() if f.stem.lower().startswith(gender)]


def diarize_models_ok() -> bool:
    try:
        return all((POLYVOICE_DIR / f).is_file() for f in POLYVOICE_FILES)
    except Exception:
        return False


CONFIG_FILE = Path(os.environ.get("OPENDUB_CONFIG") or (ROOT / "opendub-config.json"))
LOGS_DIR = Path(os.environ.get("OPENDUB_LOGS_DIR") or (ROOT / "logs"))
RECORDINGS_DIR = Path(os.environ.get("OPENDUB_RECORDINGS_DIR") or (ROOT / "recordings"))
LOG_KEEP = 30
TMP = ROOT / "tmp"
TMP.mkdir(exist_ok=True)
_CFG_LOCK = threading.RLock()


def _atomic_write_text(path: Path, text: str):
    """Write text atomically (unique temp file + os.replace): a crash or a concurrent reader never sees
    a torn file, and concurrent writers cannot collide on a shared temp name (last writer wins)."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        for _ in range(5):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                time.sleep(0.02)        # target briefly open by a reader/writer on Windows: retry
        os.replace(tmp, path)
    finally:
        try:
            if tmp.exists():
                tmp.unlink()
        except Exception:
            pass


def engine_cfg_for_live_mode(cfg):
    """Effective engine config: unlimited live speakers disables diarization and auto-reset/graceful,
    while the saved config keeps those preferences for Realtime clone (1 live speaker)."""
    if (cfg.get("voice_label") or "") == REALTIME_CLONE_LABEL:
        out = dict(cfg)
        out["speaker_voices"] = False
        out["auto_reset_voices"] = False
        out["auto_reset_graceful"] = False
        return out
    return cfg


def live_graceful_reset_trigger(pending: bool, res, last_sid):
    """Return (trigger, current_sid) for a diarization result. trigger is True when a graceful
    auto-reset is pending and the known speaker differs from last_sid."""
    sid = None
    if res is not None and res.get("known"):
        try:
            sid = int(res.get("speaker", 0))
        except Exception:
            sid = None
    if sid is None:
        return False, last_sid
    return (bool(pending) and last_sid is not None and sid != last_sid), sid


def _acquire_instance_lock():
    """Exclusive non-blocking lock on tmp/opendub.lock. Returns (file_handle, already_running).
    file_handle None with already_running False means the lock mechanism is unavailable (never block startup)."""
    f = None
    try:
        lock_path = TMP / "opendub.lock"
        f = open(lock_path, "a+b")
        if IS_WIN:
            import msvcrt
            f.seek(0, os.SEEK_END)
            if f.tell() == 0:
                f.write(b"x")
                f.flush()
            f.seek(0)
            try:
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                f.close()
                return None, True
        else:
            import fcntl
            try:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                f.close()
                return None, True
        return f, False
    except Exception:
        if f is not None:
            try:
                f.close()
            except Exception:
                pass
        return None, False


def _release_instance_lock(f):
    try:
        if f is None:
            return
        if IS_WIN:
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)
    except Exception:
        pass
    try:
        f.close()
    except Exception:
        pass


def _other_instance_running(own_lock=None):
    """True when another OpenDub process holds the instance lock (False when this process owns it)."""
    if own_lock is not None:
        return False
    fh, running = _acquire_instance_lock()
    if running:
        return True
    _release_instance_lock(fh)
    return False


def _load_or_create_api_key() -> str:
    """Per-install random key for the local llama-server instances (they bind 0.0.0.0 on WSL)."""
    p = TMP / "api_key"
    try:
        if p.is_file():
            k = p.read_text(encoding="utf-8").strip()
            if len(k) >= 16:
                return k
        import secrets
        k = secrets.token_hex(16)
        try:
            fd = os.open(str(p), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(k)
        except Exception:
            p.write_text(k, encoding="utf-8")
        try:
            if os.name != "nt":
                os.chmod(p, 0o600)
        except Exception:
            pass
        return k
    except Exception:
        return ""


API_KEY = _load_or_create_api_key()
AUTH_HEADERS = {"Authorization": f"Bearer {API_KEY}"} if API_KEY else {}
_HTTP_TL = threading.local()


def _http() -> requests.Session:
    """Per-thread keep-alive HTTP session for the local llama-server calls."""
    s = getattr(_HTTP_TL, "s", None)
    if s is None:
        s = requests.Session()
        _HTTP_TL.s = s
    return s


LLAMA_RELEASE_TAG = "b13705"


def _machine_arch() -> str:
    try:
        import platform
        return "arm64" if platform.machine().lower() in ("arm64", "aarch64") else "x64"
    except Exception:
        return "x64"


ARCH = _machine_arch()          # "x64" or "arm64" (Windows & Linux llama.cpp release assets)
LLAMA_BUILDS = {
    "cuda-13.5": "Turing+ NVIDIA (compute ≥ 7.5), ~219 MB",
    "cuda-12.4": "older NVIDIA Maxwell/Pascal/Volta (compute < 7.5), ~374 MB",
    "vulkan":    "any GPU (AMD / Intel / old NVIDIA), ~30 MB",
    "cpu":       "CPU-only (no GPU / virtual machine), ~27 MB — works, but not real-time",
}


def llama_zip_url(build: str) -> str:
    if ARCH == "arm64" and build == "cuda-12.4":
        build = "cuda-13.5"        # no win-cuda-12.4 arm64 asset in this release
    return (f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_RELEASE_TAG}/"
            f"llama-{LLAMA_RELEASE_TAG}-bin-win-{build}-{ARCH}.zip")


# Linux release assets: (llama asset suffix, description). CUDA builds also need the matching
# cudart tarball (the binary's minor CUDA version must match the runtime it loads).
LLAMA_LINUX_BUILDS = {
    "cuda-13.5": ("ubuntu-cuda-13.5", "NVIDIA (compute ≥ 7.5), ~227 MB + cudart ~424 MB"),
    "cuda-12.4": ("ubuntu-cuda-12.8", "older NVIDIA (compute < 7.5), ~233 MB + cudart ~567 MB"),
    "vulkan":    ("ubuntu-vulkan", "any GPU (AMD / Intel / old NVIDIA), ~28 MB"),
    "cpu":       ("ubuntu", "CPU-only (no GPU / virtual machine), ~24 MB — works, but not real-time"),
}


def llama_linux_urls(build: str):
    """[(url, subdir|None)] — llama.cpp tarball (+ matching cudart for CUDA builds)."""
    if ARCH == "arm64" and build == "cuda-12.4":
        build = "cuda-13.5"        # no ubuntu-cuda-12.8 arm64 asset in this release
    base_suffix, _desc = LLAMA_LINUX_BUILDS.get(build, LLAMA_LINUX_BUILDS["cuda-13.5"])
    suffix = f"{base_suffix}-{ARCH}"
    tag = LLAMA_RELEASE_TAG
    base = f"https://github.com/ggml-org/llama.cpp/releases/download/{tag}/"
    out = [(base + f"llama-{tag}-bin-{suffix}.tar.gz", None)]
    if base_suffix.startswith("ubuntu-cuda-"):
        out.append((base + f"cudart-llama-{tag}-bin-{suffix}.tar.gz", "cudart"))
    return out


def _extract_tar_strip(tgz: Path, dest: Path):
    """Extract a .tar.gz while stripping the single top-level directory.
    Keeps regular files, directories and relative symlinks (llama.cpp ships lib*.so.1 -> lib*.so.1.x as
    symlinks; without them llama-server cannot load), rejects absolute and '..' member paths, chmods
    executables."""
    import tarfile
    dest = dest.resolve()
    dest.mkdir(parents=True, exist_ok=True)

    def _rel(name):
        parts = [p for p in Path(name).parts if p not in ("", ".", "/")]
        if len(parts) < 2 or any(p == ".." for p in parts):
            return None
        return Path(*parts[1:])

    with tarfile.open(tgz, "r:gz") as tf:
        for m in tf.getmembers():
            rel = _rel(m.name)
            if rel is None:
                continue
            out = dest / rel
            try:
                out.parent.mkdir(parents=True, exist_ok=True)
            except Exception:
                continue
            if m.isdir():
                try:
                    out.mkdir(exist_ok=True)
                except Exception:
                    pass
            elif m.issym():
                target = m.linkname or ""
                if not target or os.path.isabs(target) or ".." in Path(target).parts:
                    continue
                try:                                   # link must stay inside dest
                    (out.parent / target).resolve().relative_to(dest)
                except Exception:
                    continue
                try:
                    if out.is_symlink() or out.exists():
                        out.unlink()
                    os.symlink(target, out)
                except Exception:
                    pass
            elif m.isreg():
                try:
                    if out.is_symlink():
                        out.unlink()
                except Exception:
                    pass
                src = tf.extractfile(m)
                if src is None:
                    continue
                with open(out, "wb") as f:
                    f.write(src.read())
            # hardlinks / devices / fifos are not needed by llama.cpp and are skipped
    for f in dest.iterdir():
        if f.is_file() and not f.is_symlink() and ".so" not in f.name and f.name not in ("LICENSE", "README.md"):
            try:
                f.chmod(0o755)
            except Exception:
                pass


def _has_display_gpu() -> bool:
    """True when a real GPU adapter (AMD / Intel / ...) is present; False for basic / VM adapters."""
    try:
        if IS_WIN:
            import ctypes
            from ctypes import wintypes

            class _DD(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("DeviceName", wintypes.WCHAR * 32),
                            ("DeviceString", wintypes.WCHAR * 128), ("StateFlags", wintypes.DWORD),
                            ("DeviceID", wintypes.WCHAR * 128), ("DeviceKey", wintypes.WCHAR * 128)]

            bad = ("microsoft basic", "hyper-v", "vmware", "virtualbox", "vbox", "red hat", "qxl",
                   "standard vga", "citrix", "parallels", "remote display", "dameware", "bochs", "virtio")
            i = 0
            while True:
                dd = _DD()
                dd.cb = ctypes.sizeof(dd)
                if not ctypes.windll.user32.EnumDisplayDevicesW(None, i, ctypes.byref(dd), 0):
                    break
                i += 1
                s = (dd.DeviceString or "").lower()
                if s and not any(b in s for b in bad):
                    return True
            return False
        return Path("/dev/dri").is_dir()      # native Linux: DRM nodes -> Vulkan possible
    except Exception:
        return False


def _driver_cuda_version():
    """(major, minor) CUDA version supported by the installed NVIDIA driver (cuDriverGetVersion), or None."""
    try:
        import ctypes
        lib = ctypes.WinDLL("nvcuda.dll") if IS_WIN else ctypes.CDLL("libcuda.so.1")
        v = ctypes.c_int(0)
        if lib.cuDriverGetVersion(ctypes.byref(v)) != 0:
            return None
        n = int(v.value)
        if n <= 0:
            return None
        return (n // 1000, (n % 1000) // 10)
    except Exception:
        return None


def detect_llama_build() -> str:
    """Pick the llama.cpp prebuilt matching this machine:
    CUDA 13.5 (compute >= 7.5 AND driver CUDA >= 13.5) -> CUDA 12.x (older GPU or older driver) -> Vulkan -> CPU."""
    if os.environ.get("OPENDUB_LLAMA_BUILD"):
        return os.environ["OPENDUB_LLAMA_BUILD"]
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=5, creationflags=NO_WINDOW)
        cc = float(r.stdout.strip().splitlines()[0].strip())
        drv = _driver_cuda_version()
        if drv is not None and drv < (13, 5):
            # the 13.5 build silently fails to load on older drivers (missing cudart 13.5 symbols)
            if drv >= (12, 0):
                return "cuda-12.4"
            return "vulkan" if _has_display_gpu() else "cpu"
        return "cuda-13.5" if cc >= 7.5 else "cuda-12.4"
    except Exception:
        pass
    try:
        if subprocess.run(["nvidia-smi"], capture_output=True, timeout=5, creationflags=NO_WINDOW).returncode == 0:
            return "cuda-13.5"
    except Exception:
        pass
    return "vulkan" if _has_display_gpu() else "cpu"
TTS_REPO = TTS_MMPROJ_REPO
EXPECTED_SIZES = {TTS_MMPROJ.name: TTS_MMPROJ_SIZE, DEFAULT_REF.name: 364844}
WHISPER_REPOS = {"large-v3": "Systran/faster-whisper-large-v3",
                 "medium": "Systran/faster-whisper-medium",
                 "small": "Systran/faster-whisper-small"}
WHISPER_INFO = {
    "large-v3": {"dl": "~3.1 GB", "vram": 9 * 1024, "note": "best quality"},
    "medium":   {"dl": "~1.5 GB", "vram": 7 * 1024, "note": "balanced"},
    "small":    {"dl": "~0.5 GB", "vram": 6 * 1024, "note": "fastest, lower quality"},
}


def detect_gpu_compute_cap():
    """NVIDIA compute capability string from nvidia-smi (e.g. '8.6', '12.0'), or None."""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=5, creationflags=NO_WINDOW)
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip().splitlines()[0].strip()
    except Exception:
        pass
    return None


def detect_hardware():
    """(vram_total_mib | None, ram_total_mib | None)"""
    vram = None
    ram = None
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=5, creationflags=NO_WINDOW)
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
    if ram is None:
        try:
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemTotal:"):
                    ram = int(line.split()[1]) // 1024
                    break
        except Exception:
            pass
    return vram, ram


def find_llama_dir():
    for d in LLAMA_DIRS:
        if (d / LLAMA_BIN).is_file():
            return d
    return None


def _tts_bind_host() -> str:
    if IS_WIN:
        return "127.0.0.1"
    # WSL mirrored networking: bind all interfaces, clients use the WSL interface IP.
    # Native Linux (or OPENDUB_TTS_HOST override): loopback is fine.
    return "0.0.0.0" if (IS_WSL or os.environ.get("OPENDUB_TTS_HOST")) else "127.0.0.1"


TTS_PORT = int(os.environ.get("OPENDUB_TTS_PORT") or 8081)
TTS_HOST = os.environ.get("OPENDUB_TTS_HOST") or (_wsl_ip() if (IS_LINUX and IS_WSL) else "127.0.0.1")
TTS_BIND_HOST = _tts_bind_host()
TTS_URL = f"http://{TTS_HOST}:{TTS_PORT}"

# Text translator for all target languages by default (English can opt into direct Whisper translate): Hy-MT3 (Tencent, Apache-2.0, GGUF via llama-server)
# Catalog/quant metadata lives in scripts/mt_models.py; 1.8B Q8_0 is default, 1.8B Q4_K_M/7B/30B-A3B selectable in Setup / Models.
MT_MODEL = MODELS_DIR / MT_MODELS[DEFAULT_MT_MODEL]["file"]
MT_MODEL_SIZE = MT_MODELS[DEFAULT_MT_MODEL]["size"]
MT_MODEL_URL = MT_MODELS[DEFAULT_MT_MODEL]["url"]


def mt_model_spec(key=None) -> dict:
    """Selected translator model metadata plus resolved path."""
    k = mt_model_key(key)
    spec = mt_model_meta(k)
    spec["key"] = k
    spec["path"] = MODELS_DIR / spec["file"]
    return spec


def mt_model_path(key=None) -> Path:
    return mt_model_spec(key)["path"]


def tts_model_spec(key=None) -> dict:
    """Selected Qwen3-TTS quant metadata plus resolved path and Hugging Face URL."""
    k = tts_quant_key(key)
    spec = tts_model_meta(k)
    spec["key"] = k
    spec["path"] = MODELS_DIR / spec["file"]
    spec["url"] = f"https://huggingface.co/{spec['repo']}/resolve/main/{spec['file']}"
    return spec


def tts_model_path(key=None) -> Path:
    return tts_model_spec(key)["path"]
MT_PORT = int(os.environ.get("OPENDUB_MT_PORT") or (TTS_PORT + 1))
MT_URL = f"http://{TTS_HOST}:{MT_PORT}"

SILENT_SINK_PREFIXES = ("Voicemeeter Input", "CABLE Input")   # virtual outputs usable as the silent sink
VB_CABLE_PAGE = "https://vb-audio.com/Cable/"                 # official download page (current, security-patched build)


def find_silent_sink():
    """Windows: the first active virtual output usable as the silent sink (Voicemeeter Input, else CABLE Input).
    Returns the pycaw AudioDevice (has .id / .FriendlyName) or None. Linux creates its own null sink."""
    if not IS_WIN:
        return None
    try:
        import comtypes
        try:
            comtypes.CoInitialize()
        except Exception:
            pass
        from pycaw.pycaw import AudioUtilities
        devs = [d for d in AudioUtilities.GetAllDevices() if "Active" in str(getattr(d, "state", ""))]
        for pref in SILENT_SINK_PREFIXES:
            for d in devs:
                if (d.FriendlyName or "").startswith(pref):
                    return d
    except Exception:
        pass
    return None


DEFAULTS = {
    "voice_mode": "live",      # "live" (realtime clone, default) | "default" | "preset" | "custom"
    "voice_label": REALTIME_CLONE_LABEL,
    "ref_path": "",
    "ref_text": "",
    "capture": "",             # loopback device name ("" = system default loopback)
    "capture_mode": "app",     # "loopback" (system) | "app" (per-process; default -> silent sink while dubbing) | "mic" (microphone input)
    "app_pid": 0,              # target process id for "app" mode
    "mic_device": "",          # selected input device name for "mic" mode
    "mic_bleed_guard": False,  # pause microphone capture while the dub plays (speaker-feedback guard)
    "output": "",              # output device name ("" = first Speakers)
    "model": "large-v3",
    "lang": "auto",
    "lang_lock": True,         # source Auto lock; default is False on NVIDIA GPU, True on CPU (see _load_cfg/reset)
    "target_lang": "auto",     # output language: auto = this PC's default language; all targets default transcribe -> Hy-MT3 -> TTS
    "english_via_mt": True,    # English default: whisper transcribe -> Hy-MT3; False = direct whisper translate fallback
    "mt_same_lang_bypass": "off",  # "off" | "bypass" (passthrough) | "transcript" (passthrough + log transcript)
    "raw_bypass": False,           # App mode: hear selected app directly at Vol % with all processing muted (loaded)
    "harmochrono_bed": True,       # background backend: True = HarmoChrono (default) | False = Demucs
    "harmo_stem_bus_v2": False,    # internal Stage 2 output path: default legacy streaming worker until v2+gate path is live-verified
    "harmo_scene_router": False,   # Stage 3 two-axis scene routing; disabled until router rewrite
    "music_gate_early_speech_exit": False,  # keep original music layer while music >=50% instead of exiting on speech spikes
    "music_gate_speech_exit_windows": 10,  # consecutive speech windows (0.25 s hop) with music <50% before exiting music layer
    "music_passthrough": False,    # App/loopback live pre-gate: pass through clear non-vocal music (FireRedVAD)
    "music_ramp_enabled": False,   # Pass through music: hold at start % then ramp up to live Bg
    "music_ramp_start_percent": 10, # absolute output % for the hold stage (0-100)
    "music_ramp_hold_seconds": 15.0, # hold time before the ramp to live Bg
    "music_ramp_seconds": 2.0,     # ramp duration from hold level to live Bg (0.1-8.0 s)
    "mt_model": "Q8_0",        # Hy-MT3 key (Q8_0 default | Q4_K_M | 7B_Q4_K_M | 30B_A3B_Q4_K_M); selectable in Setup / Models
    "mt_moe_cache_mib": None,   # optional manual 30B CUDA MoE GPU expert cache MiB (0 disables; None/"auto" = auto)
    "mt_30b_full_gpu": False,   # 30B on CUDA: offload all experts to GPU when VRAM fits (ignores cache)
    "tts_quant": DEFAULT_TTS_QUANT,  # Qwen3-TTS quant key (Q8_0 default | IQ4_XS | Q4_K_M); selectable in Setup / Models
    "tts_level_match": True,       # match generated dub RMS to captured source chunk active RMS
    "tts_live_catchup": True,      # drop expired/backlogged ready TTS cues so dub follows live source
    "tts_live_catchup_max_age_s": 20.0,  # ready TTS cues older than this are never played (before Vol)
    "speech_guided_vad": True,     # FireRed speech-probability guided chunking (quiet-speech safe; original PCM to Whisper)
    "incident_bundles": True,      # auto-save rolling source-audio incident bundles under recordings/incidents
    "incident_ring_seconds": 60.0, # rolling source ring length kept for incident bundles
    "incident_min_interval_s": 180.0,  # minimum seconds between automatic incident bundles
    "incident_keep": 10,           # newest incident bundles retained
    "threshold": 0.003,        # VAD floor (effective threshold auto-scales with speech level)
    "silence": 2.0,            # silence gap (s) that ends a chunk
    "maxseg": 9.0,             # max chunk length (s)
    "use_overlap": True,       # enable max-cut boundary overlap
    "chunk_overlap": 0.3,      # max-cut boundary overlap (s), 0.1-0.85
    "ramp_up": True,           # fresh-start max-cut ramp adapted to maxseg/silence
    "ramp_up_after_music": True,   # restart chunk ramp after >=5 s without speech / no-speech skip
    "minseg": 0.8,
    "volume": 100,             # dub playback volume, percent (0-100), applied live in the player
    "background_volume": 100,  # background bed (music/noise layer) playback volume, percent (0-100), applied live
    "playback_speed": 1.0,     # dub playback speed (1.000-2.000, 0.025 steps), pitch-preserving WSOLA
    "gender_match": False,     # per chunk: pick a male/female bank voice matching the detected speaker gender
    "speaker_voices": False,   # per session speaker (polyvoice diarization): a different bank voice per speaker
    "auto_reset_voices": False,  # Realtime clone: periodically reset live voice profiles while dubbing
    "auto_reset_seconds": 240,   # auto-reset interval (s), clamped 1-3600
    "auto_reset_graceful": True, # wait for a tracked speaker change before resetting (with diarization)
    "keep_background": False,  # App mode: play the music/noise bed (voices removed) under the dub
    "keep_background_device": "cpu",   # background separator: "cpu" | "cuda" (needs ~8 GB free VRAM; falls back to CPU)
    "collapse_repeats": True,  # collapse repeated sentences/phrase loops in Whisper output (loop hallucination guard)
    "warmup_whisper": True,    # preload + warm Whisper while TTS/translator servers start
    "ui_lang": "auto",         # app UI language: "auto" (OS UI language) | en + all 10 target languages + ar (scripts/ui_i18n.py)
    "auto_server": True,
    "auto_update": False,      # check at startup + every 4 h and install updates automatically
    "log_to_file": False,      # write session log to logs/OpenDub-v<version>-<date>-<time>.log
    "verbose_log": False,      # opt-in diagnostic log detail (e.g. sub-threshold language candidates)
    "record_output": False,    # legacy bool: record_mode != "off"
    "record_mode": "off",      # "off" | "output" (dub voice) | "hear" (full output device mix)
    "update_repo": "",         # optional source git checkout (default: auto-detect / .opendub-build.json)
    "update_target": "",       # optional installed folder override (default: auto-detect)
    "update_manifest_url": "", # portable release manifest URL override (default: GitHub latest.json)
    "dark": True,
    "win_geom": "",            # last window geometry "WxH+X+Y", restored on launch
}

LANGS = ["AUTO", "AR", "EN", "FR", "ES", "DE", "IT", "PT", "RU", "TR", "FA", "UR", "HE",
         "ZH", "JA", "KO", "HI", "BN", "ID", "MS", "NL", "PL", "UK", "RO", "EL", "SV",
         "CS", "HU", "DA", "FI", "NO", "TH", "VI", "TA", "SW"]
# Source-language dropdown shows display names ("Auto", "Arabic", …); the config stores the code ("AUTO", "AR", …).
LANG_NAMES = {
    "AUTO": "Auto", "AR": "Arabic", "EN": "English", "FR": "French", "ES": "Spanish", "DE": "German",
    "IT": "Italian", "PT": "Portuguese", "RU": "Russian", "TR": "Turkish", "FA": "Persian", "UR": "Urdu",
    "HE": "Hebrew", "ZH": "Chinese", "JA": "Japanese", "KO": "Korean", "HI": "Hindi", "BN": "Bengali",
    "ID": "Indonesian", "MS": "Malay", "NL": "Dutch", "PL": "Polish", "UK": "Ukrainian", "RO": "Romanian",
    "EL": "Greek", "SV": "Swedish", "CS": "Czech", "HU": "Hungarian", "DA": "Danish", "FI": "Finnish",
    "NO": "Norwegian", "TH": "Thai", "VI": "Vietnamese", "TA": "Tamil", "SW": "Swahili",
}
LANG_LABELS = [LANG_NAMES.get(c, c.title()) for c in LANGS]
LANG_CODE_BY_LABEL = {LANG_NAMES.get(c, c.title()): c for c in LANGS}

# Output (target) languages: (Qwen3-TTS lang code, UI label, Hy-MT3 prompt name).
# Qwen3-TTS voices exactly these 10; all targets use transcribe -> Hy-MT3 by default (English can
# opt into the faster/lower-VRAM direct whisper translate fallback via `english_via_mt=false`).
TARGET_LANGS = [
    ("en", "English", "English"),
    ("es", "Spanish", "Spanish"),
    ("fr", "French", "French"),
    ("de", "German", "German"),
    ("it", "Italian", "Italian"),
    ("pt", "Portuguese", "Portuguese"),
    ("ru", "Russian", "Russian"),
    ("ja", "Japanese", "Japanese"),
    ("ko", "Korean", "Korean"),
    ("zh", "Chinese", "Chinese"),
]
TARGET_LABELS = [lbl for _, lbl, _ in TARGET_LANGS]
TARGET_CODE_BY_LABEL = {lbl: code for code, lbl, _ in TARGET_LANGS}
TARGET_NAME_BY_CODE = {code: name for code, _, name in TARGET_LANGS}

# "Auto" target language: the PC's default UI language, if Qwen3-TTS voices it, else English.
_LANGID_TO_TARGET = {0x09: "en", 0x0A: "es", 0x0C: "fr", 0x07: "de", 0x10: "it",
                     0x16: "pt", 0x19: "ru", 0x11: "ja", 0x12: "ko", 0x04: "zh"}


def pc_default_language() -> str:
    """Primary subtag of the PC's default UI language ('en', 'es', 'fr', ...), '' if unknown."""
    try:
        if IS_WIN:
            import ctypes
            langid = ctypes.windll.kernel32.GetUserDefaultUILanguage()
            code = _LANGID_TO_TARGET.get(langid & 0x3FF)
            if code:
                return code
            buf = ctypes.create_unicode_buffer(85)
            if ctypes.windll.kernel32.GetUserDefaultLocaleName(buf, 85) and buf.value:
                return buf.value.split("-")[0].lower()
            return ""
        env = ""
        for var in ("LC_ALL", "LC_MESSAGES", "LANG", "LANGUAGE"):
            val = os.environ.get(var, "").strip()
            if val:
                env = val.split(":")[0]
                break
        if not env:
            try:
                import locale
                env = locale.getlocale()[0] or ""
            except Exception:
                env = ""
        primary = re.split(r"[._@-]", env)[0].lower() if env else ""
        return "" if primary in ("", "c", "posix") else primary
    except Exception:
        return ""


PC_DEFAULT_LANG = pc_default_language()
AUTO_TARGET_LABEL = "Auto (%s)" % TARGET_NAME_BY_CODE.get(PC_DEFAULT_LANG, "English")
TARGET_LABEL_VALUES = [AUTO_TARGET_LABEL] + TARGET_LABELS      # combobox values (Auto first)
TARGET_CODE_BY_LABEL[AUTO_TARGET_LABEL] = "auto"


def detect_pc_language() -> str:
    """Target code used for 'auto': the PC's default language if Qwen3-TTS voices it, else English."""
    code = pc_default_language()
    return code if code in TARGET_NAME_BY_CODE else "en"


def resolve_target_code(value) -> str:
    """Effective output-language code for a config/UI value ('auto' = detect the PC's default language)."""
    v = str(value or "").strip().lower()
    if v in ("", "auto"):
        return detect_pc_language()
    return v if v in TARGET_NAME_BY_CODE else "en"


# Short voice-preview sentences in every voiced language (the preview is spoken in the current target language).
PREVIEW_TEXTS = {
    "en": "This is a preview of the dubbing voice. The weather today is warm and calm.",
    "es": "Esta es una muestra de la voz de doblaje. Hoy hace buen tiempo y el mar está tranquilo.",
    "fr": "Voici un aperçu de la voix de doublage. Le temps est doux aujourd'hui et la mer est calme.",
    "de": "Dies ist eine Hörprobe der Synchronstimme. Das Wetter ist heute warm und ruhig.",
    "it": "Questa è un'anteprima della voce di doppiaggio. Oggi il tempo è mite e il mare è calmo.",
    "pt": "Esta é uma prévia da voz de dublagem. O tempo hoje está quente e calmo.",
    "ru": "Это пример голоса для озвучивания. Сегодня тёплая и спокойная погода.",
    "ja": "これは吹き替え音声のサンプルです。今日は暖かく穏やかな天気です。",
    "ko": "이것은 더빙 목소리 미리듣기입니다. 오늘 날씨는 따뜻하고 잔잔합니다.",
    "zh": "这是配音音色的试听示例。今天天气温暖而平静。",
}


def tts_healthy(timeout: float = 1.5) -> bool:
    try:
        r = _http().get(TTS_URL + "/health", timeout=timeout, headers=AUTH_HEADERS)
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


def mt_healthy(timeout: float = 1.5) -> bool:
    try:
        r = _http().get(MT_URL + "/health", timeout=timeout, headers=AUTH_HEADERS)
        return r.status_code == 200 and "ok" in r.text
    except Exception:
        return False


def mt_model_ok(key=None) -> bool:
    spec = mt_model_spec(key)
    return _file_ok(spec["path"], spec["size"])


MT_GLOSSARY_FILE = MODELS_DIR / "mt_glossary.txt"


def mt_translate(text: str, target_name: str, timeout: float = 20.0) -> str:
    """Hy-MT3: translate text into target_name (full English language name, per the model card)."""
    base_prompt = ("Translate the following text into " + target_name +
                   ". Note that you should only output the translated result without any additional explanation:\n\n" + text)
    try:
        prefix = glossary_prompt_prefix(text, load_glossary(MT_GLOSSARY_FILE))
    except Exception:
        prefix = ""
    prompt = prefix + base_prompt
    body = {"messages": [{"role": "user", "content": prompt}], "temperature": 0.7, "top_p": 0.6,
            "top_k": 20, "max_tokens": max(64, min(512, len(text) * 3)), "stream": False}
    r = _http().post(MT_URL + "/v1/chat/completions", json=body, timeout=timeout, headers=AUTH_HEADERS)
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:120]}")
    j = r.json()
    return (j["choices"][0]["message"].get("content") or "").strip()


def whisper_repo(model: str) -> str:
    return WHISPER_REPOS.get(model, WHISPER_REPOS["large-v3"])


def whisper_cached(model: str) -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache
        p = try_to_load_from_cache(whisper_repo(model), "model.bin")
        return isinstance(p, str) and os.path.isfile(p)
    except Exception:
        return False


def resolve_default_ref():
    """Default voice reference clip: models/ copy if present, else the bundled assets/ copy (or None)."""
    for p in (DEFAULT_REF, DEFAULT_REF_ASSET):
        try:
            if p.is_file():
                return p
        except Exception:
            pass
    return None


CORE_COMPONENTS = ("llama", "tts_model", "tts_mmproj", "voice_ref", "whisper")


def tts_model_ok(key=None) -> bool:
    spec = tts_model_spec(key)
    return _file_ok(spec["path"], spec["size"])


def tts_mmproj_ok() -> bool:
    return _file_ok(TTS_MMPROJ, TTS_MMPROJ_SIZE)


def music_gate_models_ok() -> bool:
    """Both FireRedVAD AED ONNX and its Kaldi CMVN file are present at the expected sizes."""
    return (_file_ok(MUSIC_GATE_MODEL, MUSIC_GATE_MODEL_SIZE)
            and _file_ok(MUSIC_GATE_CMVN, MUSIC_GATE_CMVN_SIZE))


def harmochrono_package_ok() -> bool:
    """True when the optional `harmochrono` Python package is importable in this environment."""
    try:
        import importlib.util
        return importlib.util.find_spec("harmochrono") is not None
    except Exception:
        return False


def _harmochrono_cached_path(rel: str):
    """Path to a cached HarmoChrono snapshot file under the app cache dir, or None."""
    snaps = HARMOCRONO_CACHE_DIR / "models--VoVanPhuc--HarmoChrono" / "snapshots"
    try:
        for snap in snaps.iterdir():
            p = snap / rel
            try:
                if p.is_file() and p.stat().st_size > 0:
                    return p
            except Exception:
                pass
    except Exception:
        pass
    return None


def harmochrono_weights_ok() -> bool:
    return all(_harmochrono_cached_path(rel) is not None for rel in HARMOCRONO_MODEL_FILES)


def harmochrono_ready() -> bool:
    return harmochrono_package_ok() and harmochrono_weights_ok()


def components_status(model: str, tts_quant=None) -> dict:
    tts_key = tts_quant_key(tts_quant)
    return {
        "llama": find_llama_dir() is not None,
        "tts_model": tts_model_ok(tts_key),
        "tts_mmproj": tts_mmproj_ok(),
        "voice_ref": resolve_default_ref() is not None,
        "whisper": whisper_cached(model),
        "gender": _file_ok(GENDER_MODEL, GENDER_MODEL_SIZE),
        "diarize": diarize_models_ok(),
        "background": _file_ok(DEMUCS_MODEL, DEMUCS_MODEL_SIZE),
        "music_gate": music_gate_models_ok(),
        "harmochrono": harmochrono_ready(),
    }


COMPONENT_NAMES = {
    "llama": f"llama.cpp runtime ({LLAMA_BIN} — auto: CUDA 13.5 / 12.4 · Vulkan · CPU)",
    "tts_model": "Qwen3-TTS-(selected quant) backbone",
    "tts_mmproj": "Qwen3-TTS mmproj Q8_0 (0.42 GB)",
    "voice_ref": "default voice reference clip (bundled assets)",
    "whisper": "whisper model (Hugging Face cache)",
    "gender": "gender voice classifier (0.64 MB — voice gender matching)",
    "diarize": "speaker diarization models (polyvoice, ~8.5 MB — voice per speaker)",
    "background": "background voice remover (demucs vocals ONNX, ~158 MB — keep music/noise layer)",
    "music_gate": "FireRedVAD music/speech detector (2.3 MB — pass-through detected music)",
    "harmochrono": "HarmoChrono splitter (sep_base_48k FP16+INT8, ~46 MB + package — App-mode accompaniment bed)",
}


def _short_err(e) -> str:
    s = str(e).replace("\n", " ").strip()
    return s[:180] if s else e.__class__.__name__


def _with_retries(what: str, fn, log, attempts: int = 4, delay: float = 3.0, cancel=None):
    """Run fn() and retry with backoff on failure; logs every failed attempt visibly."""
    last = None
    for i in range(1, attempts + 1):
        if cancel is not None and cancel.is_set():
            raise RuntimeError("cancelled")
        try:
            return fn()
        except Exception as e:
            last = e
            if cancel is not None and cancel.is_set():
                raise RuntimeError("cancelled")
            if i < attempts:
                log(f"setup: {what} failed (attempt {i}/{attempts}): {_short_err(e)} — retrying in {delay:.0f}s…")
                wait = delay
                while wait > 0:
                    if cancel is not None and cancel.is_set():
                        raise RuntimeError("cancelled")
                    time.sleep(min(0.5, wait))
                    wait -= 0.5
                delay = min(delay * 2.0, 20.0)
            else:
                log(f"setup: {what} failed after {attempts} attempts: {_short_err(e)}")
    raise last if last is not None else RuntimeError("failed")


def _download_file(url: str, dest: Path, log, label: str, cancel=None):
    """Download url -> dest with resume (HTTP Range) and progress logging; raises on failure."""
    import urllib.request
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    have = tmp.stat().st_size if tmp.exists() else 0
    headers = {"User-Agent": "opendub"}
    if have:
        headers["Range"] = f"bytes={have}-"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=30) as r, open(tmp, "ab" if have else "wb") as f:
        if have and getattr(r, "status", 200) != 206:
            f.seek(0)
            f.truncate()
            have = 0
        total = int(r.headers.get("Content-Length") or 0) + have
        done = have
        last = 0.0
        t0 = time.time()
        while True:
            if cancel is not None and cancel.is_set():
                raise RuntimeError("cancelled")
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
    if total and done < total:
        raise RuntimeError(f"incomplete download ({done} of {total} bytes)")
    tmp.replace(dest)


def download_mt_model(log, cancel=None, key=None) -> bool:
    """Download the selected Hy-MT3 translator model into models/ (resumable)."""
    k = mt_model_key(key)
    spec = mt_model_spec(k)
    if mt_model_ok(k):
        return True
    MODELS_DIR.mkdir(exist_ok=True)
    log(f"setup: downloading {spec['file']} ({spec['dl']})…")
    try:
        _with_retries("translator model download",
                      lambda: _download_file(spec["url"], spec["path"], log, spec["label"], cancel),
                      log, cancel=cancel)
    except Exception as e:
        if not (cancel is not None and cancel.is_set()):
            log(f"setup: translator model download failed: {_short_err(e)}")
        return False
    ok = mt_model_ok(k)
    log(f"setup: translator model ready ✓ ({spec['label']})" if ok else "setup: translator model incomplete")
    return ok


def download_whisper_model(model: str, log, cancel=None) -> bool:
    """Download a Whisper model into the Hugging Face cache (used by Setup / Models)."""
    m = model if model in WHISPER_REPOS else "large-v3"
    if whisper_cached(m):
        return True
    log(f"setup: downloading whisper model '{m}' ({whisper_repo(m)})…")
    try:
        def _hf_snap():
            from huggingface_hub import snapshot_download
            return snapshot_download(repo_id=whisper_repo(m))
        _with_retries("whisper download", _hf_snap, log, cancel=cancel)
    except Exception as e:
        if not (cancel is not None and cancel.is_set()):
            log(f"setup: whisper download failed: {_short_err(e)}")
        return False
    ok = whisper_cached(m)
    log(f"setup: whisper model ready ✓ ({m})" if ok else f"setup: whisper model incomplete ({m})")
    return ok


def download_tts_model(log, cancel=None, key=None) -> bool:
    """Download the selected Qwen3-TTS backbone quant into models/ (resumable)."""
    k = tts_quant_key(key)
    spec = tts_model_spec(k)
    if tts_model_ok(k):
        return True
    MODELS_DIR.mkdir(exist_ok=True)
    log(f"setup: downloading {spec['file']} ({spec['dl']})…")
    try:
        _with_retries("TTS backbone download",
                      lambda: _download_file(spec["url"], spec["path"], log, spec["label"], cancel),
                      log, cancel=cancel)
    except Exception as e:
        if not (cancel is not None and cancel.is_set()):
            log(f"setup: TTS backbone download failed: {_short_err(e)}")
        return False
    ok = tts_model_ok(k)
    log(f"setup: Qwen3-TTS {k} backbone ready ✓" if ok else "setup: Qwen3-TTS backbone incomplete")
    return ok


def download_tts_mmproj(log, cancel=None) -> bool:
    """Download the shared Qwen3-TTS Q8_0 mmproj companion into models/ (resumable)."""
    if tts_mmproj_ok():
        return True
    MODELS_DIR.mkdir(exist_ok=True)
    url = f"https://huggingface.co/{TTS_MMPROJ_REPO}/resolve/main/{TTS_MMPROJ_FILE}"
    log(f"setup: downloading {TTS_MMPROJ_FILE} (0.42 GB)…")
    try:
        _with_retries("TTS mmproj download",
                      lambda: _download_file(url, TTS_MMPROJ, log, "TTS mmproj", cancel),
                      log, cancel=cancel)
    except Exception as e:
        if not (cancel is not None and cancel.is_set()):
            log(f"setup: TTS mmproj download failed: {_short_err(e)}")
        return False
    ok = tts_mmproj_ok()
    log("setup: Qwen3-TTS mmproj ready ✓" if ok else "setup: Qwen3-TTS mmproj incomplete")
    return ok


def download_music_gate_models(log, cancel=None) -> bool:
    """Download the FireRedVAD AED ONNX + Kaldi CMVN pair (~2.3 MB) for the music pre-gate."""
    def cancelled():
        return cancel is not None and cancel.is_set()

    files = (
        (MUSIC_GATE_MODEL, MUSIC_GATE_MODEL_URL, MUSIC_GATE_MODEL_SIZE, "FireRedVAD AED ONNX"),
        (MUSIC_GATE_CMVN, MUSIC_GATE_CMVN_URL, MUSIC_GATE_CMVN_SIZE, "FireRedVAD CMVN"),
    )
    if all(_file_ok(p, sz) for p, _u, sz, _l in files):
        return True
    if cancelled():
        return False
    log("setup: downloading FireRedVAD music/speech detector (~2.3 MB)…")
    for path, url, size, label in files:
        if cancelled():
            return False
        if _file_ok(path, size):
            continue
        try:
            _with_retries("FireRedVAD download",
                          lambda u=url, d=path, lb=label: _download_file(u, d, log, lb, cancel),
                          log, cancel=cancel)
        except Exception as e:
            if not cancelled():
                log(f"setup: FireRedVAD download failed: {_short_err(e)}")
            return False
    ok = music_gate_models_ok()
    log("setup: FireRedVAD music/speech detector ready ✓" if ok else "setup: FireRedVAD detector incomplete")
    return ok


def download_harmochrono_models(log, cancel=None) -> bool:
    """Install the optional harmochrono package and cache sep_base_48k FP16 + INT8 weights (~46 MB)."""
    def cancelled():
        return cancel is not None and cancel.is_set()

    if harmochrono_ready():
        return True
    need_pkg = not harmochrono_package_ok()
    if not need_pkg:
        try:
            import harmochrono  # noqa: F401
        except Exception:
            need_pkg = True
    if need_pkg:
        if cancelled():
            return False
        log("setup: installing HarmoChrono package (~0.06 MB; weights are CC-BY-NC-SA-4.0 non-commercial)…")
        try:
            r = _pip_run(_app_python_exe(), ["install", HARMOCRONO_PACKAGE_SPEC], timeout=600)
        except Exception as e:
            log(f"setup: HarmoChrono package install failed: {_short_err(e)}")
            return False
        if r.returncode != 0:
            tail = ((getattr(r, "stderr", "") or "") + " " + (getattr(r, "stdout", "") or "")).strip().splitlines()[-2:]
            log("setup: HarmoChrono package install failed: " + " ".join(tail)[:240])
            return False
        try:
            import harmochrono  # noqa: F401
        except Exception as e:
            log(f"setup: HarmoChrono package import failed: {_short_err(e)}")
            return False
        log("setup: HarmoChrono package ready ✓")

    missing = [rel for rel in HARMOCRONO_MODEL_FILES if _harmochrono_cached_path(rel) is None]
    if missing:
        if cancelled():
            return False
        log("setup: downloading HarmoChrono sep_base_48k weights (FP16 + INT8, ~46 MB; CC-BY-NC-SA-4.0)…")
        try:
            from huggingface_hub import hf_hub_download
        except Exception as e:
            log(f"setup: HarmoChrono download unavailable: {_short_err(e)}")
            return False
        for rel in missing:
            if cancelled():
                return False
            try:
                _with_retries(
                    f"HarmoChrono {rel} download",
                    lambda r=rel: hf_hub_download(repo_id=HARMOCRONO_REPO_ID, filename=r,
                                                  cache_dir=str(HARMOCRONO_CACHE_DIR)),
                    log, cancel=cancel)
            except Exception as e:
                if not cancelled():
                    log(f"setup: HarmoChrono download failed ({rel}): {_short_err(e)}")
                return False
    ok = harmochrono_ready()
    log("setup: HarmoChrono splitter ready ✓" if ok else "setup: HarmoChrono splitter incomplete")
    return ok


def download_component(key: str, model: str, log, cancel=None, tts_quant=None) -> bool:
    """Download/install one missing Setup / Models component (per-row Download/Install button)."""
    def cancelled():
        return cancel is not None and cancel.is_set()

    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "15")
    os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "15")
    if cancelled():
        return False
    if key == "llama":
        if find_llama_dir() is not None:
            return True
        build = detect_llama_build()
        if IS_WIN:
            import zipfile
            log(f"setup: detected llama.cpp build: {build} — {LLAMA_BUILDS.get(build, '')}")
            zip_path = TMP / f"llama-{LLAMA_RELEASE_TAG}-win-{build}-{ARCH}.zip"
            try:
                _with_retries("llama.cpp download",
                              lambda: _download_file(llama_zip_url(build), zip_path, log, "llama.cpp", cancel),
                              log, cancel=cancel)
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
                if not cancelled():
                    log(f"setup: llama.cpp download failed: {_short_err(e)}")
        else:
            suffix, desc = LLAMA_LINUX_BUILDS.get(build, LLAMA_LINUX_BUILDS["cuda-13.5"])
            log(f"setup: detected llama.cpp build: {build} — {desc}")
            target = ROOT / "llama-cpp-linux"
            for url, sub in llama_linux_urls(build):
                if cancelled():
                    break
                comp = url.rsplit("/", 1)[-1]
                tgz = TMP / comp
                try:
                    _with_retries(f"{comp} download",
                                  lambda u=url, t=tgz, c=comp: _download_file(u, t, log, c, cancel),
                                  log, cancel=cancel)
                    log(f"setup: extracting {comp}…")
                    _extract_tar_strip(tgz, target / sub if sub else target)
                    try:
                        tgz.unlink()
                    except Exception:
                        pass
                except Exception as e:
                    if not cancelled():
                        log(f"setup: {comp} download failed: {_short_err(e)}")
        ok = find_llama_dir() is not None
        log("setup: llama.cpp runtime ready ✓" if ok else "setup: llama.cpp runtime incomplete")
        return ok
    if key == "tts_model":
        return download_tts_model(log, cancel=cancel, key=tts_quant)
    if key == "tts_mmproj":
        return download_tts_mmproj(log, cancel=cancel)
    if key == "voice_ref":
        if resolve_default_ref() is not None:
            return True
        try:
            if DEFAULT_REF_ASSET.is_file():
                shutil.copyfile(DEFAULT_REF_ASSET, DEFAULT_REF)
                log("setup: copied bundled default voice reference → models")
                return True
        except Exception as e:
            log(f"setup: default voice reference copy failed: {_short_err(e)}")
        return False
    if key == "gender":
        if _file_ok(GENDER_MODEL, GENDER_MODEL_SIZE):
            return True
        log("setup: downloading gender voice classifier (~0.64 MB)…")
        try:
            _with_retries("gender classifier download",
                          lambda: _download_file(GENDER_MODEL_URL, GENDER_MODEL, log, "gender classifier", cancel),
                          log, cancel=cancel)
        except Exception as e:
            if not cancelled():
                log(f"setup: gender classifier download failed: {_short_err(e)}")
            return False
        ok = _file_ok(GENDER_MODEL, GENDER_MODEL_SIZE)
        log("setup: gender voice classifier ready ✓" if ok else "setup: gender classifier incomplete")
        return ok
    if key == "diarize":
        if diarize_models_ok():
            return True
        try:
            import polyvoice as _pv
        except Exception:
            log("setup: polyvoice package not installed (needs Python 3.12: pip install polyvoice==1.0.0) — "
                "speaker diarization will be off")
            return False
        log("setup: downloading speaker diarization models (polyvoice, ~8.5 MB)…")
        try:
            _with_retries("diarization models download",
                          lambda: _pv.Pipeline.balanced(models_cache=str(POLYVOICE_DIR)),
                          log, cancel=cancel)
        except Exception as e:
            if not cancelled():
                log(f"setup: diarization models download failed: {_short_err(e)}")
            return False
        ok = diarize_models_ok()
        log("setup: speaker diarization models ready ✓" if ok else "setup: diarization models incomplete")
        return ok
    if key == "background":
        if _file_ok(DEMUCS_MODEL, DEMUCS_MODEL_SIZE):
            return True
        log("setup: downloading background voice remover (demucs vocals, ~158 MB)…")
        try:
            _with_retries("background voice remover download",
                          lambda: _download_file(DEMUCS_MODEL_URL, DEMUCS_MODEL, log, "background voice remover", cancel),
                          log, cancel=cancel)
        except Exception as e:
            if not cancelled():
                log(f"setup: background voice remover download failed: {_short_err(e)}")
            return False
        ok = _file_ok(DEMUCS_MODEL, DEMUCS_MODEL_SIZE)
        log("setup: background voice remover ready ✓" if ok else "setup: background voice remover incomplete")
        return ok
    if key == "music_gate":
        return download_music_gate_models(log, cancel=cancel)
    if key == "harmochrono":
        return download_harmochrono_models(log, cancel=cancel)
    if key == "whisper":
        return download_whisper_model(model, log, cancel)
    return False


def setup_missing(model: str, log, cancel=None, tts_quant=None, include_optional=True,
                  bg_backend: str = "harmochrono") -> bool:
    """Download everything the app needs that is missing (retries each item, resumable).
    Only the selected background backend is auto-installed (HarmoChrono default; Demucs optional)."""
    MODELS_DIR.mkdir(exist_ok=True)
    # HF Hub: keep per-request timeouts short so a blocked/firewalled connection fails fast and retries
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "15")
    os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "15")

    def _cancelled():
        return cancel is not None and cancel.is_set()

    if find_llama_dir() is None and not _cancelled():
        build = detect_llama_build()
        if IS_WIN:
            import zipfile
            log(f"setup: detected llama.cpp build: {build} — {LLAMA_BUILDS.get(build, '')}")
            zip_path = TMP / f"llama-{LLAMA_RELEASE_TAG}-win-{build}-{ARCH}.zip"
            try:
                _with_retries("llama.cpp download",
                              lambda: _download_file(llama_zip_url(build), zip_path, log, "llama.cpp", cancel),
                              log, cancel=cancel)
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
                if not _cancelled():
                    log(f"setup: llama.cpp download failed: {_short_err(e)}")
        else:
            suffix, desc = LLAMA_LINUX_BUILDS.get(build, LLAMA_LINUX_BUILDS["cuda-13.5"])
            log(f"setup: detected llama.cpp build: {build} — {desc}")
            target = ROOT / "llama-cpp-linux"
            for url, sub in llama_linux_urls(build):
                if _cancelled():
                    break
                comp = url.rsplit("/", 1)[-1]
                tgz = TMP / comp
                try:
                    _with_retries(f"{comp} download",
                                  lambda u=url, t=tgz, c=comp: _download_file(u, t, log, c, cancel),
                                  log, cancel=cancel)
                    log(f"setup: extracting {comp}…")
                    _extract_tar_strip(tgz, target / sub if sub else target)
                    try:
                        tgz.unlink()
                    except Exception:
                        pass
                except Exception as e:
                    if not _cancelled():
                        log(f"setup: {comp} download failed: {_short_err(e)}")
    tts_key = tts_quant_key(tts_quant)
    if not _cancelled() and not tts_model_ok(tts_key):
        download_tts_model(log, cancel=cancel, key=tts_key)
    if not _cancelled() and not tts_mmproj_ok():
        download_tts_mmproj(log, cancel=cancel)
    if not _file_ok(DEFAULT_REF) and not _cancelled():
        src = DEFAULT_REF_ASSET
        if src.is_file():
            import shutil
            shutil.copyfile(src, DEFAULT_REF)
            log("setup: copied bundled default voice reference → models")
        else:
            log("setup: default voice reference missing (assets/zen-default-voice-ref.wav)")
    if not whisper_cached(model) and not _cancelled():
        log(f"setup: downloading whisper model '{model}' ({whisper_repo(model)})…")

        def _hf_snap():
            from huggingface_hub import snapshot_download
            return snapshot_download(repo_id=whisper_repo(model))

        try:
            _with_retries("whisper download", _hf_snap, log, cancel=cancel)
        except Exception as e:
            if not _cancelled():
                log(f"setup: whisper download failed: {_short_err(e)}")
    if include_optional and not _file_ok(GENDER_MODEL, GENDER_MODEL_SIZE) and not _cancelled():
        log("setup: downloading gender voice classifier (~0.64 MB)…")
        try:
            _with_retries("gender classifier download",
                          lambda: _download_file(GENDER_MODEL_URL, GENDER_MODEL, log, "gender classifier", cancel),
                          log, cancel=cancel)
        except Exception as e:
            if not _cancelled():
                log(f"setup: gender classifier download failed: {_short_err(e)}")
        if _file_ok(GENDER_MODEL, GENDER_MODEL_SIZE):
            log("setup: gender voice classifier ready ✓")
    if include_optional and not diarize_models_ok() and not _cancelled():
        try:
            import polyvoice as _pv  # noqa: F401
            pv_ok = True
        except Exception:
            pv_ok = False
        if not pv_ok:
            log("setup: polyvoice package not installed (needs Python 3.12: pip install polyvoice==1.0.0) — "
                "speaker diarization will be off")
        else:
            log("setup: downloading speaker diarization models (polyvoice, ~8.5 MB)…")
            try:
                _with_retries("diarization models download",
                              lambda: _pv.Pipeline.balanced(models_cache=str(POLYVOICE_DIR)),
                              log, cancel=cancel)
            except Exception as e:
                if not _cancelled():
                    log(f"setup: diarization models download failed: {_short_err(e)}")
            if diarize_models_ok():
                log("setup: speaker diarization models ready ✓")
    if include_optional and bg_backend == "demucs" and not _file_ok(DEMUCS_MODEL, DEMUCS_MODEL_SIZE) and not _cancelled():
        log("setup: downloading background voice remover (demucs vocals, ~158 MB)…")
        try:
            _with_retries("background voice remover download",
                          lambda: _download_file(DEMUCS_MODEL_URL, DEMUCS_MODEL, log, "background voice remover", cancel),
                          log, cancel=cancel)
        except Exception as e:
            if not _cancelled():
                log(f"setup: background voice remover download failed: {_short_err(e)}")
        if _file_ok(DEMUCS_MODEL, DEMUCS_MODEL_SIZE):
            log("setup: background voice remover ready ✓")
    if include_optional and not music_gate_models_ok() and not _cancelled():
        download_music_gate_models(log, cancel=cancel)
    if include_optional and bg_backend == "harmochrono" and not harmochrono_ready() and not _cancelled():
        download_harmochrono_models(log, cancel=cancel)
    st = components_status(model, tts_key)
    miss = [COMPONENT_NAMES.get(k, k) for k in CORE_COMPONENTS if not st.get(k)]
    opt = ([COMPONENT_NAMES.get(k, k) for k, ok in st.items() if not ok and k not in CORE_COMPONENTS]
           if include_optional else [])
    if _cancelled():
        log("setup: download cancelled — click 'Setup / Models…' to resume (partial files are kept).")
        return False
    if miss:
        log("setup: still missing → " + "; ".join(miss) + " — click 'Setup / Models…' to retry")
        return False
    if opt:
        log("setup: core components ready ✓ (optional not installed: " + "; ".join(opt) + ")")
        return True
    log("setup: all components ready ✓")
    return True


def _close_handle(handle):
    try:
        import ctypes
        ctypes.windll.kernel32.CloseHandle(ctypes.c_void_p(int(handle)))
    except Exception:
        pass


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
            _close_handle(job)
            return None
        if not k32.AssignProcessToJobObject(job, wintypes.HANDLE(int(proc._handle))):
            _close_handle(job)
            return None
        return job
    except Exception:
        return None


_LIBC = None
if IS_LINUX:
    try:
        import ctypes as _ct
        _LIBC = _ct.CDLL("libc.so.6")
    except Exception:
        _LIBC = None


def _linux_pdeathsig():
    """preexec_fn: the child gets SIGTERM when its parent thread dies. PR_SET_PDEATHSIG is
    per-thread on Linux, so _llama_popen spawns through the long-lived spawner thread
    (_linux_spawn_blocking): the signal fires when the whole OpenDub process exits, never when a
    short-lived worker thread returns."""
    if _LIBC is None:
        return None

    def _set():
        try:
            _LIBC.prctl(1, 15)   # PR_SET_PDEATHSIG, SIGTERM
        except Exception:
            pass

    return _set


_LINUX_SPAWN_Q = None


def _linux_spawn_blocking(fn):
    """Run fn() in one dedicated long-lived thread (the Linux server-spawner)."""
    global _LINUX_SPAWN_Q
    if _LINUX_SPAWN_Q is None:
        _LINUX_SPAWN_Q = queue.Queue()

        def loop():
            while True:
                f, box, ev = _LINUX_SPAWN_Q.get()
                try:
                    box.append(f())
                except Exception as e:
                    box.append(e)
                finally:
                    ev.set()

        threading.Thread(target=loop, daemon=True, name="opendub-spawner").start()
    box, ev = [], threading.Event()
    _LINUX_SPAWN_Q.put((fn, box, ev))
    if not ev.wait(30.0):
        raise TimeoutError("process spawn timed out")
    r = box[0] if box else None
    if isinstance(r, Exception):
        raise r
    return r


def _start_err_reader(stream, maxlen: int = 40):
    """Drain a child's stderr in the background, keeping the last lines (deque) for error reports."""
    from collections import deque
    buf = deque(maxlen=maxlen)

    def run():
        try:
            for line in iter(stream.readline, b""):
                s = line.decode("utf-8", "replace").rstrip()
                if s:
                    buf.append(s)
        except Exception:
            pass

    threading.Thread(target=run, daemon=True, name="opendub-logtail").start()
    return buf


def _llama_popen(ldir: Path, args: list, log=print):
    """Start llama-server with platform-specific env/flags. Returns (proc, job).
    stderr is drained into proc._err_tail (last lines) so startup failures can be logged."""
    exe = ldir / LLAMA_BIN
    if IS_WIN:
        proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        proc._err_tail = _start_err_reader(proc.stderr)
        try:
            job = attach_kill_on_close_job(proc)
        except Exception:
            job = None
        return proc, job
    env = os.environ.copy()
    libdirs = [str(ldir)]
    if (ldir / "cudart").is_dir():
        libdirs.append(str(ldir / "cudart"))
    if env.get("LD_LIBRARY_PATH"):
        libdirs.append(env["LD_LIBRARY_PATH"])
    env["LD_LIBRARY_PATH"] = ":".join(libdirs)
    try:
        if not os.access(exe, os.X_OK):
            exe.chmod(0o755)
    except Exception:
        pass

    def _spawn():
        return subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                env=env, preexec_fn=_linux_pdeathsig())

    proc = _linux_spawn_blocking(_spawn)
    proc._err_tail = _start_err_reader(proc.stderr)
    return proc, None


def _kill_llama_server_on_port(port: int, only_pid=None) -> bool:
    """Stop a llama-server listening on `port`. With only_pid set, only that pid may be killed.
    Returns True if one was killed."""
    killed = False
    if IS_WIN:
        try:
            out = subprocess.run(["netstat", "-ano", "-p", "TCP"], capture_output=True, text=True, timeout=5,
                                 creationflags=NO_WINDOW).stdout
            for line in out.splitlines():
                parts = line.split()
                if len(parts) >= 5 and parts[3].upper() == "LISTENING" and parts[1].endswith(f":{port}"):
                    pid = parts[4]
                    if only_pid is not None and str(only_pid) != pid:
                        continue
                    tl = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
                                        capture_output=True, text=True, timeout=5, creationflags=NO_WINDOW).stdout.lower()
                    if "llama-server" in tl:
                        subprocess.run(["taskkill", "/F", "/PID", pid], capture_output=True, timeout=5,
                                       creationflags=NO_WINDOW)
                        killed = True
        except Exception:
            pass
    else:
        try:
            out = subprocess.run(["ss", "-ltnp"], capture_output=True, text=True, timeout=5).stdout
            for line in out.splitlines():
                if f":{port} " not in line:
                    continue
                m = re.search(r"pid=(\d+)", line)
                if not m:
                    continue
                pid = int(m.group(1))
                if only_pid is not None and pid != int(only_pid):
                    continue
                try:
                    cmd = Path(f"/proc/{pid}/cmdline").read_bytes().decode("utf-8", "ignore")
                except Exception:
                    continue
                if "llama-server" in cmd:
                    try:
                        os.kill(pid, 15)
                        killed = True
                    except Exception:
                        pass
        except Exception:
            pass
    return killed


class _LlamaServer:
    """Common lifecycle for a llama-server child (TTS or translator): start on demand, stop what we own."""
    PORT = 0
    LABEL = "starting llama-server…"

    def __init__(self):
        self.proc = None
        self._job = None
        self._owned_pid = None
        self._cancel = threading.Event()

    def HEALTH(self, timeout: float = 1.5) -> bool:
        return False

    def _args(self, ldir: Path) -> list:
        raise NotImplementedError

    def clear_cancel(self):
        """Allow a new startup attempt after a previous explicit stop/cancel."""
        self._cancel.clear()

    def ensure(self, log=print) -> bool:
        if self.HEALTH():
            return True
        if self._cancel.is_set():
            log("startup cancelled")
            return False
        if not (self.proc and self.proc.poll() is None):
            ldir = find_llama_dir()
            if ldir is None:
                log(f"{LLAMA_BIN} not found — use 'Setup / Models…' to download the runtime")
                return False
            if self._cancel.is_set():
                log("startup cancelled")
                return False
            log(self.LABEL)
            self._close_job()
            proc, job = _llama_popen(ldir, self._args(ldir), log)
            self.proc, self._job, self._owned_pid = proc, job, proc.pid
        for _ in range(140):
            if self._cancel.is_set():
                log("startup cancelled — stopping it")
                self._stop_owned_proc()
                return False
            if self.HEALTH():
                return True
            if not self.proc:
                return False
            if self.proc.poll() is not None:
                self._log_tail(log, f"exited during startup (code {self.proc.returncode})")
                self._stop_owned_proc()
                return False
            if self._cancel.wait(0.75):
                log("startup cancelled — stopping it")
                self._stop_owned_proc()
                return False
        self._log_tail(log, "did not become ready in time — stopping it")
        self._stop_owned_proc()
        return False

    def _log_tail(self, log, why: str):
        try:
            tail = list(getattr(self.proc, "_err_tail", None) or [])[-8:]
        except Exception:
            tail = []
        log(f"{LLAMA_BIN} {why}" + (": " + " | ".join(tail) if tail else ""))

    def _close_job(self):
        job, self._job = self._job, None
        if job:
            _close_handle(job)

    def _stop_owned_proc(self):
        """Terminate the server process this instance spawned (never touches other processes)."""
        p, self.proc = self.proc, None
        if p is not None and p.poll() is None:
            try:
                p.terminate()
            except Exception:
                pass
            try:
                p.wait(timeout=3.0)
            except Exception:
                try:
                    p.kill()
                except Exception:
                    pass
        self._close_job()

    def shutdown(self):
        self._stop_owned_proc()

    def stop(self, log=print, own_only: bool = True) -> bool:
        """Stop the server. own_only=True (default: app close, automatic translator release) stops only
        the process this instance spawned. own_only=False (explicit 'Stop TTS Server' button) also stops
        an external llama-server listening on self.PORT."""
        self._cancel.set()
        killed = False
        p = self.proc
        if p is not None and p.poll() is None:
            killed = True
            self._stop_owned_proc()
        else:
            self._close_job()
            self.proc = None
        if not own_only and _kill_llama_server_on_port(self.PORT):
            killed = True
        if killed:
            for _ in range(20):
                if not self.HEALTH(0.5):
                    break
                time.sleep(0.25)
        return killed


class TTSServer(_LlamaServer):
    """Starts llama-server (Qwen3-TTS) on demand; stops only what it started unless asked to stop the port."""
    PORT = TTS_PORT
    LABEL = "starting TTS server (llama-server · Qwen3-TTS 1.7B)…"

    def __init__(self):
        super().__init__()
        self.model_key = DEFAULT_TTS_QUANT
        self.model_path = tts_model_path(DEFAULT_TTS_QUANT)
        self.loaded_key = None

    def HEALTH(self, timeout: float = 1.5) -> bool:
        return tts_healthy(timeout)

    def ensure(self, log=print, model_key=None) -> bool:
        key = tts_quant_key(model_key or self.model_key)
        spec = tts_model_spec(key)
        self.model_key = key
        self.model_path = spec["path"]
        if self.HEALTH():
            if self.loaded_key is None or self.loaded_key == key:
                self.loaded_key = key
                return True
            log(f"TTS model → {spec['label']} — restarting TTS server…")
            self.stop(log, own_only=True)
        if not tts_model_ok(key):
            log(f"Qwen3-TTS {key} model missing ({spec['file']}) — press Start dubbing or use Setup / Models to download it")
            return False
        ok = super().ensure(log)
        if ok:
            self.loaded_key = key
        return ok

    def _args(self, ldir: Path) -> list:
        exe = ldir / LLAMA_BIN
        build = detect_llama_build()
        args = [str(exe), "-m", str(self.model_path), "--mmproj", str(TTS_MMPROJ),
                "-ngl", "99", "-c", "2048" if build == "cpu" else "4096", "-np", "1",
                "--host", TTS_BIND_HOST, "--port", str(TTS_PORT)]
        if build == "cpu":      # CPU-only build: use all cores, smaller context to save RAM
            args += ["-t", str(max(1, os.cpu_count() or 4))]
        if API_KEY:
            args += ["--api-key", API_KEY]
        return args


_MT_UNSET = object()


class MTTServer(_LlamaServer):
    """Starts the selected Hy-MT3 translator llama-server on demand.

    CUDA MoE models keep experts on the CPU and receive an auto-sized GPU expert cache
    from the selected VRAM budget; dense models use normal full-GPU offload.
    """
    PORT = MT_PORT
    LABEL = "starting translator server (llama-server · Hy-MT3)…"

    def __init__(self):
        super().__init__()
        self.model_key = DEFAULT_MT_MODEL
        self.model_path = mt_model_path(DEFAULT_MT_MODEL)
        self.loaded_key = None
        self.total_vram_mb = None
        self.reserve_mb = None
        self.launch_detail = ""
        self.cache_override_mib = None
        self.full_gpu = False
        self.demucs_gpu = False

    def HEALTH(self, timeout: float = 1.5) -> bool:
        return mt_healthy(timeout)

    def ensure(self, log=print, model_key=None, total_vram_mb=None, reserve_mb=None,
               cache_override_mib=_MT_UNSET, full_gpu=None, demucs_gpu=None) -> bool:
        key = mt_model_key(model_key or self.model_key)
        spec = mt_model_spec(key)
        self.model_key = key
        self.model_path = spec["path"]
        if total_vram_mb is not None:
            self.total_vram_mb = total_vram_mb
        if reserve_mb is not None:
            self.reserve_mb = reserve_mb
        if cache_override_mib is not _MT_UNSET:
            self.cache_override_mib = cache_override_mib
        if full_gpu is not None:
            self.full_gpu = bool(full_gpu)
        if demucs_gpu is not None:
            self.demucs_gpu = bool(demucs_gpu)
        self.LABEL = f"starting translator server (llama-server · {spec['label']})…"
        if self.HEALTH():
            if self.loaded_key is None or self.loaded_key == key:
                self.loaded_key = key
                return True
            log(f"translator model → {spec['label']} — restarting translator server…")
            self.stop(log, own_only=True)
        if not mt_model_ok(key):
            log(f"translator model missing ({spec['file']}) — press Start dubbing or use Setup / Models to download it")
            return False
        ok = super().ensure(log)
        if ok:
            self.loaded_key = key
        return ok

    def _args(self, ldir: Path) -> list:
        exe = ldir / LLAMA_BIN
        build = detect_llama_build()
        spec = mt_model_spec(self.model_key)
        total_vram = self.total_vram_mb
        if total_vram is None and str(build).startswith("cuda"):
            try:
                total_vram, _ = detect_hardware()
            except Exception:
                total_vram = None
        reserve = self.reserve_mb
        if reserve is None:
            reserve = live_stack_peak_mib("large-v3", "Q8_0")
        extra = mt_extra_args(self.model_key, build=build, total_vram_mb=total_vram,
                              reserve_mb=reserve, cache_override_mib=self.cache_override_mib,
                              full_gpu=self.full_gpu, demucs_gpu=self.demucs_gpu)
        self.launch_detail = ""
        if spec.get("kind") == "moe" and str(build).startswith("cuda"):
            if self.full_gpu and moe_full_gpu_fits(total_vram, reserve, self.model_key,
                                                   demucs_gpu=self.demucs_gpu):
                self.launch_detail = "Full GPU offload (all experts on GPU)"
            else:
                cache = moe_cache_mib(total_vram, reserve, override_mib=self.cache_override_mib,
                                      demucs_gpu=self.demucs_gpu)
                tag = " (manual)" if normalize_moe_cache_override(self.cache_override_mib) is not None else ""
                if self.demucs_gpu:
                    tag += " + GPU Demucs reserve"
                self.launch_detail = (f"MoE CPU experts + {cache} MiB GPU cache{tag}" if cache
                                      else f"MoE CPU experts, no GPU cache{tag}")
        args = [str(exe), "-m", str(self.model_path)] + extra + [
                "-c", "2048", "-np", "1", "--host", TTS_BIND_HOST, "--port", str(MT_PORT)]
        if build == "cpu":
            args += ["-t", str(max(1, os.cpu_count() or 4))]
        if API_KEY:
            args += ["--api-key", API_KEY]
        return args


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


_GAP = object()      # queue marker: stale chunks were dropped -> worker must not splice pending audio
def _preload_cuda_libs() -> int:
    """Linux: CTranslate2 dlopens libcublas/libcudnn by soname; preload the pip nvidia wheels
    with RTLD_GLOBAL so GPU whisper works without a system CUDA toolkit / LD_LIBRARY_PATH."""
    if IS_WIN:
        return 0
    try:
        import ctypes
        import site
        patterns = [
            "cudnn/lib/libcudnn_ops.so*", "cudnn/lib/libcudnn_cnn.so*", "cudnn/lib/libcudnn_adv.so*",
            "cudnn/lib/libcudnn_graph.so*", "cudnn/lib/libcudnn_engines_runtime_compiled.so*",
            "cudnn/lib/libcudnn_engines_precompiled.so*", "cudnn/lib/libcudnn_heuristic.so*",
            "cudnn/lib/libcudnn.so*", "cublas/lib/libcublasLt.so*", "cublas/lib/libcublas.so*",
            "cuda_nvrtc/lib/libnvrtc-builtins.so*", "cuda_nvrtc/lib/libnvrtc.so*",
        ]
        dirs = []
        for sp in list(site.getsitepackages()) + [site.getusersitepackages()]:
            p = Path(sp) / "nvidia"
            if p.is_dir() and p not in dirs:
                dirs.append(p)
        loaded = 0
        for nb in dirs:
            for pat in patterns:
                for f in sorted(nb.glob(pat)):
                    try:
                        ctypes.CDLL(str(f), mode=ctypes.RTLD_GLOBAL)
                        loaded += 1
                    except Exception:
                        pass
        return loaded
    except Exception:
        return 0


def load_whisper_model(model_name: str, log=None):
    """Load faster-whisper WhisperModel (CUDA float16, CPU int8 fallback).
    Returns (model, device_label, elapsed_seconds)."""
    _preload_cuda_libs()
    from faster_whisper import WhisperModel
    t0 = time.time()
    try:
        wm = WhisperModel(model_name, device="cuda", compute_type="float16")
        dev = "cuda/float16"
    except Exception as e:
        if log:
            log(f"whisper CUDA failed ({e}); CPU fallback")
        wm = WhisperModel(model_name, device="cpu", compute_type="int8",
                          cpu_threads=max(1, os.cpu_count() or 4))
        dev = "cpu/int8"
    return wm, dev, time.time() - t0


def warm_whisper_model(wm):
    """Run one short dummy transcription so the first real chunk skips cold CUDA/ctranslate2 init."""
    try:
        wm.transcribe(np.zeros(8000, dtype=np.float32), task="translate", language=None,
                      condition_on_previous_text=False)
        return True
    except Exception:
        try:
            wm.transcribe(np.zeros(8000, dtype=np.float32))
            return True
        except Exception:
            return False


class DubEngine:
    """capture loopback -> VAD chunks -> whisper translate -> /tts -> playback"""

    def __init__(self, cfg, ref_b64, log, on_rms=None, ref_text="", preloaded_whisper=None, recorder=None):
        self.cfg = cfg
        self.ref_b64 = ref_b64
        self.ref_text = ref_text
        self.log = log
        self.on_rms = on_rms
        self._preloaded_whisper = preloaded_whisper   # (wm, dev, elapsed, model_name)
        self.recorder = recorder
        self.stop_ev = threading.Event()
        self.playing = threading.Event()
        self._retarget_ev = threading.Event()
        self._clear_voices_ev = threading.Event()
        self._ramp_reset_ev = threading.Event()
        self._chunk_cfg_lock = threading.Lock()
        self._chunk_cfg_version = 0
        self._chunk_seen_version = 0
        self._overlap_cfg_lock = threading.Lock()
        self._overlap_cfg_version = 0
        self._overlap_seen_version = 0
        self._target = self._norm_target(cfg.get("capture_mode"), cfg.get("app_pid"), cfg.get("capture"),
                                         cfg.get("mic_device", ""))
        self._win_out = None          # active PortAudio output stream (aborted on stop)
        self._win_cap = None          # active PortAudio loopback capture stream
        self._linux_player_proc = None
        self._linux_cap_proc = None
        self.chunks_q = queue.Queue()
        self.audio_q = queue.Queue()
        self.bed_q = queue.Queue()          # background music/noise bed segments (16 kHz mono) for _bed_player
        self._bg_lock = threading.Lock()
        self._bg_in = np.zeros(0, dtype=np.float32)   # captured 16 kHz mono samples waiting for the bed worker
        self._bg_captured_total = 0                  # total 16 kHz samples tapped into the Demucs stream
        self._bg_stream_base = 0                     # capture sample index where the current BedStreamer starts
        self._win_bed_out = None            # active PortAudio bed output stream (aborted on stop)
        self._linux_bed_proc = None
        self.out_sr = 48000
        self._base_label = cfg.get("voice_label") or DEFAULT_VOICE_LABEL
        self._bank_files = None
        self._b64_cache = {}
        try:
            self.volume = max(0.0, min(1.0, float(cfg.get("volume", 100)) / 100.0))
        except Exception:
            self.volume = 1.0
        try:
            self.bed_volume = max(0.0, min(1.0, float(cfg.get("background_volume", 100)) / 100.0))
        except Exception:
            self.bed_volume = 1.0
        try:
            self.speed = clamp_playback_speed(cfg.get("playback_speed", DEFAULT_SPEED))
        except Exception:
            self.speed = DEFAULT_SPEED
        self._target_lock = threading.Lock()
        self._target_code = resolve_target_code(cfg.get("target_lang"))
        self._target_name = TARGET_NAME_BY_CODE.get(self._target_code, "English")
        self._english_via_mt = bool(cfg.get("english_via_mt", True))
        self._mt_ready = threading.Event()
        self._mt_bypass_ev = threading.Event()   # same-language MT bypass active -> mute Demucs bed
        self._raw_bypass_ev = threading.Event()  # full raw selected-app bypass (App mode; Vol % only)
        if cfg.get("raw_bypass"):
            self._raw_bypass_ev.set()
        self._bg_ready_ev = threading.Event()    # Demucs separator loaded and ready for bed handoff
        self._music_handoff_ev = threading.Event()  # keep original layer while waiting for fresh Demucs bed
        self._music_handoff_deadline = 0.0
        self._music_gate_ev = threading.Event()  # original-music layer active (legacy gate or Stage 3 scene)
        self._music_gate_lock = threading.Lock()
        self._gate_in = np.zeros(0, dtype=np.float32)   # captured 16 kHz mono samples for the gate worker
        self._gate_abs_end = 0                          # absolute 16 kHz sample end of _gate_in
        self._cap_clock = 0                             # shared absolute 16 kHz capture sample clock
        self._gate_state = "off"
        self._gate_last_speech_frac = 0.0
        self._gate_last_singing_frac = 0.0
        self._gate_last_music_frac = 0.0
        self._gate_last_t = 0.0
        self._speech_pending_ev = threading.Event()     # worker is processing a chunk / speech queued
        self._scene_lock = threading.Lock()
        self._scene_state = "speech_only"
        self._scene_decision = {}
        self._scene_t = 0.0
        self._scene_router = MusicSceneRouter()
        self._speech_guide = SpeechGuide()              # FireRed frame speech/singing/music timeline
        self._inc_nochunk = SpeechNoChunkTrigger(8.0, 0.30)
        self._inc_raw_nomusic = SustainedCondition(2.0)
        self._inc_raw_dub = SustainedCondition(0.5)
        self._incidents = None
        if bool(cfg.get("incident_bundles", True)):
            try:
                self._incidents = IncidentRecorder(
                    RECORDINGS_DIR / "incidents", log=self.log,
                    ring_seconds=float(cfg.get("incident_ring_seconds", 60.0) or 60.0),
                    min_interval_s=float(cfg.get("incident_min_interval_s", 180.0) or 180.0),
                    keep=int(cfg.get("incident_keep", 10) or 10),
                    metadata_fn=self._incident_metadata)
            except Exception as e:
                self.log(f"incident recorder unavailable: {_short_err(e)}")
                self._incidents = None
        self._hear_mode_ev = threading.Event()   # What you Hear: capture selected playback device loopback
        self._win_hear_rec = None                # active PortAudio loopback stream for What you Hear
        self._bypass_pass_lock = threading.Lock()
        self._bypass_pass_stop = None
        self._bypass_pass_thread = None
        self._bypass_pass_pid = 0
        self._win_pass_out = None
        if not target_uses_mt(self._target_code, {"english_via_mt": self._english_via_mt}):
            self._mt_ready.set()

    def set_maxseg(self, maxseg) -> float:
        """Apply a new Max chunk value live to the running engine's capture chunkers."""
        v = max(2.0, min(15.0, float(maxseg)))
        with self._chunk_cfg_lock:
            self.cfg["maxseg"] = v
            self._chunk_cfg_version += 1
        return v

    def set_silence(self, silence) -> float:
        """Apply a new Silence gap live to the running engine's capture chunkers."""
        v = max(0.2, min(2.0, round(float(silence), 2)))
        with self._chunk_cfg_lock:
            self.cfg["silence"] = v
            self._chunk_cfg_version += 1
        return v

    def set_ramp_after_music(self, enabled) -> bool:
        """Enable/disable Ramp up restarting after music/no-speech gaps, live for current chunkers."""
        v = bool(enabled)
        with self._chunk_cfg_lock:
            self.cfg["ramp_up_after_music"] = v
            self._chunk_cfg_version += 1
        return v

    def set_threshold(self, threshold) -> float:
        """Apply a new VAD floor live to the running engine's capture chunkers."""
        v = max(0.0005, min(0.1, round(float(threshold), 4)))
        with self._chunk_cfg_lock:
            self.cfg["threshold"] = v
            self._chunk_cfg_version += 1
        return v

    def set_overlap(self, use_overlap, seconds) -> tuple[bool, float]:
        """Apply Overlap checkbox + seconds live; clears any pending overlap tail."""
        on = bool(use_overlap)
        sec = chunk_overlap_seconds({"chunk_overlap": seconds})
        with self._overlap_cfg_lock:
            self.cfg["use_overlap"] = on
            self.cfg["chunk_overlap"] = sec
            self._overlap_cfg_version += 1
        return on, sec

    def _sync_chunker_cfg(self, chunker):
        """Update a capture loop's chunker when Max chunk / Silence gap / VAD floor changed."""
        with self._chunk_cfg_lock:
            ver = self._chunk_cfg_version
            if ver == self._chunk_seen_version:
                return
            maxseg = float(self.cfg.get("maxseg", 9.0) or 9.0)
            silence = float(self.cfg.get("silence", 2.0) or 2.0)
            threshold = float(self.cfg.get("threshold", 0.003) or 0.003)
            ramp_up = bool(self.cfg.get("ramp_up", True))
            after_music = bool(self.cfg.get("ramp_up_after_music", True))
            self._chunk_seen_version = ver
        ramp = chunk_ramp_limits(maxseg, silence) if ramp_up else ()
        idle_reset = CHUNK_RAMP_IDLE_RESET_S if (ramp_up and after_music) else 0.0
        chunker.update_config(maxseg=maxseg, ramp=ramp, silence=silence, threshold=threshold,
                              idle_ramp_reset_s=idle_reset)

    def voice_payload(self, label=None):
        """(ref_b64, ref_text) for a voice label; None / the engine's start-up label -> its payload."""
        if not label or label == self._base_label:
            return self.ref_b64, self.ref_text
        if self._bank_files is None:
            self._bank_files = bank_voice_files()
        p = self._bank_files.get(label)
        if p is None:
            return self.ref_b64, self.ref_text
        if label not in self._b64_cache:
            try:
                self._b64_cache[label] = base64.b64encode(p.read_bytes()).decode("ascii")
            except Exception:
                return self.ref_b64, self.ref_text
        return self._b64_cache[label], ""

    def clear_live_voices(self):
        """Ask the worker to discard live voice profiles and diarization anchors (Realtime clone)."""
        self._clear_voices_ev.set()

    def set_auto_reset(self, enabled, seconds, graceful=None):
        """Enable/disable periodic live-voice resets and set the interval (s); applies live."""
        try:
            secs = int(round(live_auto_reset_seconds({"auto_reset_seconds": seconds})))
        except Exception:
            secs = 240
        self.cfg["auto_reset_voices"] = bool(enabled)
        self.cfg["auto_reset_seconds"] = secs
        if graceful is not None:
            self.cfg["auto_reset_graceful"] = bool(graceful)
        return secs

    def set_volume(self, percent):
        """Live dub playback volume, 0-100 % (applies to the next audio blocks)."""
        try:
            self.volume = max(0.0, min(1.0, float(percent) / 100.0))
        except Exception:
            pass

    def set_bed_volume(self, percent):
        """Live background bed (music/noise layer) playback volume, 0-100 % (next 0.1 s blocks)."""
        try:
            self.bed_volume = max(0.0, min(1.0, float(percent) / 100.0))
        except Exception:
            pass

    def set_speed(self, speed):
        """Live dub playback speed (1.000-2.000x, 0.025 steps), pitch-preserving (next chunk)."""
        try:
            self.speed = clamp_playback_speed(speed)
        except Exception:
            pass

    def current_target_code(self) -> str:
        return getattr(self, "_target_code", "en")

    def current_uses_mt(self) -> bool:
        """True when the running engine's current route transcribes then translates with Hy-MT3."""
        with self._target_lock:
            return target_uses_mt(self._target_code, {"english_via_mt": self._english_via_mt})

    def set_target_lang(self, value) -> bool:
        """Change the target language of the running engine in place — no whisper reload, no capture restart
        (task and target name are per-chunk arguments of wm.transcribe / mt_translate). The worker waits on
        mt_ready() before transcribing chunks that need Hy-MT3."""
        code = resolve_target_code(value)
        with self._target_lock:
            if code == self._target_code:
                return False
            self._target_code = code
            self._target_name = TARGET_NAME_BY_CODE.get(code, "English")
            self.cfg["target_lang"] = code
            if target_uses_mt(code, {"english_via_mt": self._english_via_mt}):
                self._mt_ready.clear()
            else:
                self._mt_ready.set()
        return True

    def set_english_via_mt(self, value) -> bool:
        """Switch English between transcribe→Hy-MT3 (True) and direct translate (False) in place."""
        v = bool(value)
        with self._target_lock:
            changed = (v != self._english_via_mt)
            self._english_via_mt = v
            self.cfg["english_via_mt"] = v
            if self._target_code == "en":
                if v:
                    self._mt_ready.clear()
                else:
                    self._mt_ready.set()
        return changed

    def mt_bypass_active(self) -> bool:
        """True while the live worker is skipping Hy-MT3 because source == target."""
        ev = getattr(self, "_mt_bypass_ev", None)
        return bool(ev is not None and ev.is_set())

    def clear_mt_bypass(self):
        """Clear the same-language bypass (e.g. when the option is toggled off live)."""
        ev = getattr(self, "_mt_bypass_ev", None)
        if ev is not None and ev.is_set():
            ev.clear()
            self._apply_bypass_audio_route(self.audio_bypass_active())

    def music_gate_active(self) -> bool:
        """True while the original-music layer is active (legacy gate or Stage 3 scene)."""
        ev = getattr(self, "_music_gate_ev", None)
        return bool(ev is not None and ev.is_set())

    def _should_reset_ramp_on_skip(self) -> bool:
        """Post Silence (ramp_up_after_music) restarts chunk ramp on no-speech skips."""
        return bool((self.cfg or {}).get("ramp_up_after_music", True))

    def scene_router_enabled(self) -> bool:
        """True when HarmoChrono + StemBus + scene routing can drive App-mode audio."""
        try:
            cfg = self.cfg or {}
            if not bool(cfg.get("harmo_scene_router", False)):
                return False
            if not bool(cfg.get("harmochrono_bed")) or not bool(cfg.get("harmo_stem_bus_v2", False)):
                return False
            if not bool(cfg.get("music_passthrough")):
                return False
            if (self._target or {}).get("mode") != "app":
                return False
            if self.raw_bypass_active() or self.mt_bypass_active():
                return False
            return True
        except Exception:
            return False

    def scene_state(self) -> str:
        lock = getattr(self, "_scene_lock", None)
        if lock is None:
            return str(getattr(self, "_scene_state", "speech_only"))
        with lock:
            return str(getattr(self, "_scene_state", "speech_only"))

    def scene_decision_fresh(self, max_age: float = 1.5) -> bool:
        lock = getattr(self, "_scene_lock", None)
        if lock is None:
            t = float(getattr(self, "_scene_t", 0.0) or 0.0)
        else:
            with lock:
                t = float(getattr(self, "_scene_t", 0.0) or 0.0)
        return bool(t > 0.0 and (time.monotonic() - t) <= float(max_age))

    def scene_music_performance(self) -> bool:
        return bool(self.scene_router_enabled() and self.scene_decision_fresh()
                    and self.scene_state() == "music_performance")

    def scene_speech_over_music(self) -> bool:
        return bool(self.scene_router_enabled() and self.scene_decision_fresh()
                    and self.scene_state() == "speech_over_music")

    def scene_suppresses_tts(self) -> bool:
        """Spoken TTS is suppressed while a music/singing performance scene is active."""
        return self.scene_music_performance()

    def speech_pending_or_playing(self) -> bool:
        """True while speech is playing, queued, or being processed by the dub worker.

        Used for hold-ducking so background beds do not surge between sentences.
        """
        try:
            if self.playing.is_set() or self._speech_pending_ev.is_set():
                return True
            if not self.chunks_q.empty() or not self.audio_q.empty():
                return True
        except Exception:
            pass
        return False

    def _reset_scene_router(self):
        try:
            self._speech_pending_ev.clear()
        except Exception:
            pass
        try:
            self._scene_router.reset()
        except Exception:
            pass
        lock = getattr(self, "_scene_lock", None)
        if lock is not None:
            with lock:
                self._scene_state = "speech_only"
                self._scene_decision = {}
                self._scene_t = 0.0
        else:
            self._scene_state = "speech_only"
            self._scene_decision = {}
            self._scene_t = 0.0

    def _publish_scene_decision(self, decision):
        """Publish a MusicSceneRouter decision and align the original-layer event."""
        try:
            d = dict(decision or {})
            new = str(d.get("scene") or "speech_only")
            old = self.scene_state()
            now = time.monotonic()
            lock = getattr(self, "_scene_lock", None)
            if lock is not None:
                with lock:
                    self._scene_state = new
                    self._scene_decision = d
                    self._scene_t = now
            else:
                self._scene_state = new
                self._scene_decision = d
                self._scene_t = now
            layer_on = bool(new in ("music_performance", "speech_over_music")
                            and (self.cfg or {}).get("music_passthrough"))
            ev = getattr(self, "_music_gate_ev", None)
            if ev is not None:
                if layer_on:
                    ev.set()
                else:
                    ev.clear()
            if new != old:
                m = d.get("metrics") or {}
                sp = float(m.get("speech_frac", 0.0) or 0.0) * 100.0
                si = float(m.get("singing_frac", 0.0) or 0.0) * 100.0
                mu = float(m.get("music_frac", 0.0) or 0.0) * 100.0
                self.log(
                    f"music scene: {old} -> {new} | speech {sp:.0f}% / singing {si:.0f}% / "
                    f"music {mu:.0f}% | stem vocal {float(m.get('vocal_db', -120.0)):.1f} dB / "
                    f"accompaniment {float(m.get('accompaniment_db', -120.0)):.1f} dB | "
                    f"{d.get('reason', '')}")
                self._incident_event(
                    "music_scene_transition", old=old, new=new,
                    reason=d.get("reason"), speech=round(sp / 100.0, 3),
                    singing=round(si / 100.0, 3), music=round(mu / 100.0, 3),
                    vocal_db=m.get("vocal_db"), accompaniment_db=m.get("accompaniment_db"),
                    dwell_s=d.get("dwell_s"))
        except Exception:
            pass

    def raw_bypass_active(self) -> bool:
        """True while the raw selected-app bypass is on (App mode; original audio at Vol %, no effects)."""
        ev = getattr(self, "_raw_bypass_ev", None)
        return bool(ev is not None and ev.is_set())

    def set_raw_bypass(self, enabled: bool):
        """Live-toggle raw bypass: mute/drop dub output, pass selected-app original audio at Vol %."""
        v = bool(enabled)
        self.cfg["raw_bypass"] = v
        ev = getattr(self, "_raw_bypass_ev", None)
        if v:
            if ev is not None:
                ev.set()
            mte = getattr(self, "_mt_bypass_ev", None)
            if mte is not None:
                mte.clear()
            hev = getattr(self, "_music_handoff_ev", None)
            if hev is not None:
                hev.clear()
            self._reset_scene_router()
            gev = getattr(self, "_music_gate_ev", None)
            if gev is not None:
                gev.clear()
        elif ev is not None:
            ev.clear()
        self._apply_bypass_audio_route(self.audio_bypass_active())

    def harmochrono_bed_active(self) -> bool:
        """True when the experimental HarmoChrono accompaniment bed is selected."""
        try:
            return bool((self.cfg or {}).get("harmochrono_bed"))
        except Exception:
            return False

    def set_harmochrono_bed(self, enabled: bool):
        """Live-toggle the harmochrono accompaniment bed (App mode)."""
        v = bool(enabled)
        self.cfg["harmochrono_bed"] = v
        try:
            if v:
                from harmochrono_live import prepare_ort_gpu_overlay
                prepare_ort_gpu_overlay(self.log)
            if IS_WIN and (self._target or {}).get("mode") == "app" and getattr(self, "_pa", None) is not None:
                if v or self.cfg.get("music_passthrough") or self.raw_bypass_active() or self.audio_bypass_active():
                    self._start_bypass_passthrough()
                elif not self.audio_bypass_active():
                    self._stop_bypass_passthrough()
        except Exception as e:
            self.log(f"harmochrono routing error: {_short_err(e)}")

    def audio_bypass_active(self) -> bool:
        """True when original audio should replace TTS (raw bypass, same-language bypass, or music gate)."""
        return self.raw_bypass_active() or self.mt_bypass_active() or self.music_gate_active()

    def music_handoff_active(self) -> bool:
        """True while the original layer is held until fresh Demucs bed audio is ready (max 7.5 s)."""
        ev = getattr(self, "_music_handoff_ev", None)
        if ev is None or not ev.is_set():
            return False
        if time.monotonic() >= float(getattr(self, "_music_handoff_deadline", 0.0) or 0.0):
            ev.clear()
            return False
        return True

    def music_layer_active(self) -> bool:
        """Original-audio layer is active for raw/same-language/music gate or a pending bed handoff."""
        return self.audio_bypass_active() or self.music_handoff_active()

    def _begin_music_handoff(self) -> bool:
        """Hold the original layer until the next fresh Demucs segment so the exit can crossfade."""
        if self.raw_bypass_active() or self.mt_bypass_active():
            return False
        if self.harmochrono_bed_active():
            return False       # HarmoChrono bed is continuous/aligned; no Demucs handoff wait
        if not self.cfg.get("music_passthrough"):
            return False
        if not (bool(self.cfg.get("keep_background")) and (self._target or {}).get("mode") == "app"):
            return False
        ready = getattr(self, "_bg_ready_ev", None)
        ev = getattr(self, "_music_handoff_ev", None)
        if ready is None or ev is None or not ready.is_set():
            return False
        self._music_handoff_deadline = time.monotonic() + 7.5
        ev.set()
        return True

    def _finish_music_handoff(self, reason: str = ""):
        ev = getattr(self, "_music_handoff_ev", None)
        if ev is not None and ev.is_set():
            ev.clear()
            if reason:
                self.log(f"music gate handoff: {reason}")

    def set_music_passthrough(self, enabled: bool):
        """Live-enable/disable the opt-in music pre-gate; disabling clears passthrough immediately."""
        self.cfg["music_passthrough"] = bool(enabled)
        with self._music_gate_lock:
            self._gate_in = np.zeros(0, dtype=np.float32)
        if not enabled:
            self._set_music_gate_state("off", quiet=True)
            self._reset_scene_router()
            if IS_WIN and not self.audio_bypass_active() and not self.cfg.get("harmochrono_bed"):
                self._stop_bypass_passthrough()
        else:
            if getattr(self, "_gate_state", "off") == "off":
                self._gate_state = "normal"
            if IS_WIN and (self._target or {}).get("mode") == "app":
                self._start_bypass_passthrough()   # pre-warm selected-app capture/output

    def _set_music_gate_state(self, new_state: str, detail=None, quiet: bool = False):
        old = getattr(self, "_gate_state", "off")
        if new_state == old:
            return
        self._gate_state = new_state
        self._incident_event("music_gate_transition", old=old, new=new_state, detail=detail)
        ev = getattr(self, "_music_gate_ev", None)
        was_bypass = old == "bypass"
        now_bypass = new_state == "bypass"
        if ev is not None:
            if now_bypass:
                ev.set()
            else:
                ev.clear()
        if now_bypass:
            self._finish_music_handoff()       # gate re-entered: keep the continuous layer, cancel handoff
        elif was_bypass:
            self._begin_music_handoff()        # hold original layer until fresh Demucs bed is ready
        if was_bypass != now_bypass:
            try:
                self._apply_bypass_audio_route(self.audio_bypass_active())
            except Exception as e:
                self.log(f"music gate routing error: {_short_err(e)}")
        if quiet:
            return
        if now_bypass:
            d = detail or {}
            self.log(
                f"music gate: music detected (speech {d.get('speech_frac', 0) * 100:.0f}% / "
                f"singing {d.get('singing_frac', 0) * 100:.0f}% / music {d.get('music_frac', 0) * 100:.0f}%) — "
                "adding original app music under continuous dub; Demucs bed muted")
        elif was_bypass:
            if new_state == "dub":
                self.log("music gate: speech detected — resuming dubbing")
            else:
                self.log("music gate: music ended — resuming normal dubbing")

    def _incident_metadata(self):
        cfg = getattr(self, "cfg", None) or {}
        meta = {
            "app_version": app_version(),
            "model": cfg.get("model"),
            "target_lang": cfg.get("target_lang"),
            "capture_mode": cfg.get("capture_mode"),
            "background_backend": "harmochrono" if cfg.get("harmochrono_bed") else "demucs",
            "music_passthrough": bool(cfg.get("music_passthrough")),
            "keep_background": bool(cfg.get("keep_background")),
            "speech_guided_vad": bool(cfg.get("speech_guided_vad", True)),
            "threshold": cfg.get("threshold"),
            "silence": cfg.get("silence"),
            "maxseg": cfg.get("maxseg"),
        }
        try:
            b = ROOT / ".opendub-build.json"
            if b.is_file():
                info = json.loads(b.read_text(encoding="utf-8"))
                for k in ("commit", "branch", "synced_at"):
                    if info.get(k):
                        meta[f"build_{k}"] = info[k]
        except Exception:
            pass
        return meta

    def _incident_event(self, kind, **fields):
        inc = getattr(self, "_incidents", None)
        if inc is None:
            return
        try:
            inc.record_event(kind, **fields)
        except Exception:
            pass

    def _incident_flush(self, reason):
        inc = getattr(self, "_incidents", None)
        if inc is None:
            return None
        try:
            return inc.flush(reason)
        except Exception as e:
            try:
                self.log(f"incident bundle error: {_short_err(e)}")
            except Exception:
                pass
            return None

    def _recent_gate_speech(self) -> bool:
        """True when FireRedVAD recently reported significant speech (fallback label veto)."""
        try:
            return (time.monotonic() - float(getattr(self, "_gate_last_t", 0.0)) <= 2.0
                    and float(getattr(self, "_gate_last_speech_frac", 0.0)) >= 0.30)
        except Exception:
            return False

    def _segment_has_speech(self, seg_meta=None, speech_frac=None) -> bool:
        """B8 label speech-veto from the exact segment interval's FireRed speech overlap.

        Uses the guide speech fraction over the segment range when available; otherwise
        falls back to the segment metadata's own fraction, then the legacy recent-window check.
        """
        try:
            if speech_frac is not None:
                return float(speech_frac) >= 0.30
            if seg_meta and seg_meta.get("speech_frac") is not None:
                return float(seg_meta.get("speech_frac")) >= 0.30
        except Exception:
            pass
        return self._recent_gate_speech()

    def _music_gate_feed(self, x16, abs_end=None):
        """Capture tap for FireRedVAD (music gate + speech-guided VAD; bounded ~4 s buffer)."""
        try:
            cfg = self.cfg
            if not (cfg.get("music_passthrough") or cfg.get("speech_guided_vad", True)):
                return
            if (self._target or {}).get("mode") != "app":
                return
            x = np.asarray(x16, dtype=np.float32)
            with self._music_gate_lock:
                self._gate_in = np.concatenate([self._gate_in, x]) if len(self._gate_in) else x.copy()
                cap = 4 * 16000
                if len(self._gate_in) > cap:
                    self._gate_in = self._gate_in[-cap:]
                if abs_end is not None:
                    self._gate_abs_end = int(abs_end)
                else:
                    self._gate_abs_end = int(getattr(self, "_gate_abs_end", 0)) + len(x)
        except Exception:
            pass

    def _capture_push(self, chunker, x16):
        """Advance the shared 16 kHz capture clock, feed incident/gate taps, then push VAD."""
        x = np.asarray(x16, dtype=np.float32).reshape(-1)
        if len(x) == 0:
            return
        self._cap_clock = int(getattr(self, "_cap_clock", 0)) + len(x)
        if (self._target or {}).get("mode") == "app":
            inc = getattr(self, "_incidents", None)
            if inc is not None:
                try:
                    inc.push_mono16k(x)
                except Exception:
                    pass
            self._music_gate_feed(x, abs_end=self._cap_clock)
        chunker.push(x, abs_end=self._cap_clock)
        self._chunker_in_speech = bool(getattr(chunker, "in_speech", False))

    def _music_gate_worker(self):
        """CPU FireRedVAD window gate: music passthrough + speech-guided VAD frame timeline."""
        gate = None
        stream = None
        speech_stream = None
        model_logged = False
        warn_logged = False
        guide_was_enabled = False
        music_stream_active = False
        while not self.stop_ev.is_set():
            mode = (self._target or {}).get("mode")
            bypass = self.raw_bypass_active()
            music_enabled = (bool(self.cfg.get("music_passthrough")) and mode == "app" and not bypass)
            guide_enabled = (bool(self.cfg.get("speech_guided_vad", True)) and mode == "app" and not bypass)
            enabled = music_enabled or guide_enabled
            if not enabled:
                self._finish_music_handoff()
                with self._music_gate_lock:
                    self._gate_in = np.zeros(0, dtype=np.float32)
                if stream is not None and music_stream_active:
                    stream.reset()
                music_stream_active = False
                if speech_stream is not None:
                    speech_stream.reset()
                if guide_was_enabled:
                    try:
                        self._speech_guide.reset()
                    except Exception:
                        pass
                    guide_was_enabled = False
                if getattr(self, "_gate_state", "off") != "off" or self.music_gate_active():
                    self._set_music_gate_state("off", quiet=True)
                self._reset_scene_router()
                self.stop_ev.wait(0.08)
                continue
            guide_was_enabled = guide_enabled
            if gate is None:
                try:
                    gate = WindowMusicGate(MUSIC_GATE_MODEL, MUSIC_GATE_CMVN, threads=1)
                    stream = MusicGateStream(gate, window_s=MUSIC_GATE_WINDOW_S, hop_s=MUSIC_GATE_HOP_S)
                    speech_stream = MusicGateStream(gate, window_s=SPEECH_GUIDE_WINDOW_S,
                                                    hop_s=SPEECH_GUIDE_HOP_S, analyze_decision=False)
                    if not model_logged:
                        self.log("music gate: FireRedVAD ready (CPU; 1.5 s music window / 0.25 s hop; "
                                 "0.6 s speech-guided VAD window / 0.1 s hop; App mode)")
                        model_logged = True
                except Exception as e:
                    if not warn_logged:
                        self.log(f"music gate unavailable: {_short_err(e)}")
                        warn_logged = True
                    self.stop_ev.wait(0.8)
                    continue
            if music_enabled and not music_stream_active:
                stream.reset()
                music_stream_active = True
                if getattr(self, "_gate_state", "off") == "off":
                    self._gate_state = "normal"
            elif not music_enabled and music_stream_active:
                stream.reset()
                music_stream_active = False
            with self._music_gate_lock:
                chunk = self._gate_in
                abs_end = int(getattr(self, "_gate_abs_end", 0) or 0)
                self._gate_in = np.zeros(0, dtype=np.float32)
            if len(chunk) == 0:
                self.stop_ev.wait(0.02)
                continue
            gate.decision.early_speech_exit = bool(self.cfg.get("music_gate_early_speech_exit", False))
            gate.decision.speech_exit_windows = int(max(1, min(40, int(self.cfg.get("music_gate_speech_exit_windows", 10)))))

            def _on_frames(abs0, probs):
                if guide_enabled and abs0 is not None:
                    try:
                        self._speech_guide.publish(abs0, probs)
                    except Exception:
                        pass

            try:
                speech_results = []
                if guide_enabled and speech_stream is not None:
                    speech_results = speech_stream.feed(chunk, frame_cb=_on_frames,
                                                        abs_end=abs_end if abs_end > 0 else None)
                if music_enabled:
                    results = stream.feed(chunk, abs_end=abs_end if abs_end > 0 else None)
                else:
                    results = speech_results
            except Exception as e:
                self.log(f"music gate error: {_short_err(e)}")
                if stream is not None:
                    stream.reset()
                if speech_stream is not None:
                    speech_stream.reset()
                try:
                    self._speech_guide.reset()
                except Exception:
                    pass
                self._set_music_gate_state("off", quiet=True)
                self.stop_ev.wait(0.3)
                continue
            for res in results:
                now_m = time.monotonic()
                speech_frac = float(res.get("speech_frac", 0.0) or 0.0)
                self._gate_last_speech_frac = speech_frac
                self._gate_last_singing_frac = float(res.get("singing_frac", 0.0) or 0.0)
                self._gate_last_music_frac = float(res.get("music_frac", 0.0) or 0.0)
                self._gate_last_t = now_m
                self._incident_event(
                    "gate_window", state=res.get("state"),
                    speech=round(speech_frac, 3),
                    singing=round(float(res.get("singing_frac", 0.0) or 0.0), 3),
                    music=round(float(res.get("music_frac", 0.0) or 0.0), 3),
                    dub=bool(self.playing.is_set()))
                if guide_enabled:
                    trig = getattr(self, "_inc_nochunk", None)
                    if (trig is not None and trig.on_window(now_m, speech_frac)
                            and not bool(getattr(self, "_chunker_in_speech", False))):
                        self._incident_flush("speech_high_no_chunks")
                try:
                    cond = bool(self.music_layer_active() and not self.raw_bypass_active()
                                and not self.mt_bypass_active()
                                and float(res.get("music_frac", 0.0) or 0.0) < 0.50
                                and getattr(self, "_gate_state", "off") == "bypass")
                    trig2 = getattr(self, "_inc_raw_nomusic", None)
                    if cond and trig2 is not None and trig2.update(cond, now_m):
                        self._incident_flush("raw_layer_on_no_music")
                    elif not cond and trig2 is not None:
                        trig2.update(False, now_m)
                except Exception:
                    pass
                if music_enabled or bool(self.cfg.get("verbose_log")):
                    self.log(
                        f"music gate window: speech {speech_frac * 100:.0f}% / "
                        f"singing {res.get('singing_frac', 0) * 100:.0f}% / "
                        f"music {res.get('music_frac', 0) * 100:.0f}% -> {res.get('state')}"
                        f" | dub {'playing' if self.playing.is_set() else 'idle'}")
                if self.scene_router_enabled():
                    # Stage 3 owns scene transitions; FireRed still feeds speech-guided VAD
                    # and its latest speech/singing/music fractions to the scene router.
                    continue
                if not music_enabled:
                    if getattr(self, "_gate_state", "off") != "off":
                        self._set_music_gate_state("off", quiet=True)
                    continue
                new = res.get("state")
                old = getattr(self, "_gate_state", "off")
                if new == old:
                    continue
                if new == "bypass" or old == "bypass":
                    self._set_music_gate_state(new, detail=res, quiet=False)
                else:
                    self._set_music_gate_state(new, detail=res, quiet=True)

    def _apply_bypass_audio_route(self, active: bool):
        """Bypass active on Windows: keep the silent sink (all other audio muted) and play the
        selected app's 48 kHz stereo captured audio to the output device; TTS/Demucs stay muted.
        Bypass inactive: stop the passthrough and resume normal dubbing."""
        try:
            mode = (self._target or {}).get("mode")
            if mode != "app":
                return                         # loopback original is already audible; mic has no passthrough
            if IS_WIN:
                if not getattr(self, "_sink_switched", False):
                    self._switch_default_to_sink()
                if active:
                    if getattr(self, "_sink_switched", False):
                        self._start_bypass_passthrough()
                elif not (mode == "app" and (bool((getattr(self, "cfg", None) or {}).get("music_passthrough"))
                                              or bool((getattr(self, "cfg", None) or {}).get("harmochrono_bed")))):
                    # Music passthrough / HarmoChrono pre-warm this thread in App mode.
                    self._stop_bypass_passthrough()
            else:
                if active:
                    if getattr(self, "_app_sink_state", None):
                        self._linux_restore_app_sink()
                else:
                    self._linux_prepare_app_sink(int((self._target or {}).get("pid") or 0))
        except Exception as e:
            self.log(f"bypass audio routing error: {_short_err(e)}")

    def _start_bypass_passthrough(self):
        """Start (or restart for a new PID) the selected-app 48 kHz stereo passthrough."""
        if not IS_WIN:
            return
        tgt = self._target or {}
        if tgt.get("mode") != "app":
            return
        pid = int(tgt.get("pid") or 0)
        if pid <= 0 or getattr(self, "_pa", None) is None:
            return
        old_ev = old_t = None
        with self._bypass_pass_lock:
            t = getattr(self, "_bypass_pass_thread", None)
            if t is not None and t.is_alive() and getattr(self, "_bypass_pass_pid", 0) == pid:
                return
            old_ev = getattr(self, "_bypass_pass_stop", None)
            old_t = t
            self._bypass_pass_stop = None
            self._bypass_pass_thread = None
            self._bypass_pass_pid = 0
        if old_ev is not None:
            old_ev.set()
        if old_t is not None and old_t is not threading.current_thread():
            old_t.join(timeout=0.8)
        ev = threading.Event()
        t = threading.Thread(target=self._bypass_passthrough_worker, args=(pid, ev), daemon=True,
                             name="opendub-bypass-passthrough")
        with self._bypass_pass_lock:
            self._bypass_pass_stop = ev
            self._bypass_pass_thread = t
            self._bypass_pass_pid = pid
        t.start()

    def _stop_bypass_passthrough(self, join: bool = True, timeout: float = 1.2):
        with self._bypass_pass_lock:
            ev = getattr(self, "_bypass_pass_stop", None)
            t = getattr(self, "_bypass_pass_thread", None)
            self._bypass_pass_stop = None
            self._bypass_pass_thread = None
            self._bypass_pass_pid = 0
        if ev is not None:
            ev.set()
        if join and t is not None and t is not threading.current_thread():
            t.join(timeout=timeout)

    def set_record_mode(self, mode):
        """Update recording mode live: 'off' | 'output' | 'hear' (What you Hear)."""
        m = record_mode_value(mode)
        self.cfg["record_mode"] = m
        self.cfg["record_output"] = m != "off"
        if m == "hear":
            self._hear_mode_ev.set()
        else:
            self._hear_mode_ev.clear()

    @staticmethod
    def _find_output_loopback(p, out_dev):
        """Find the WASAPI loopback endpoint matching the selected playback device."""
        want = str((out_dev or {}).get("name") or "").strip()
        exact = f"{want} [Loopback]"
        best = None
        try:
            for d in p.get_loopback_device_info_generator():
                n = str(d.get("name") or "")
                if n == exact or n == want:
                    return d
                if want and want.lower() in n.lower() and "loopback" in n.lower():
                    best = best or d
        except Exception:
            pass
        return best

    def _hear_capture_worker(self):
        """What you Hear: feed WASAPI loopback of the playback device into OutputRecorder."""
        if not IS_WIN:
            while not self.stop_ev.is_set():
                if self._hear_mode_ev.is_set() and self.cfg.get("record_mode") == "hear":
                    self.log("what you hear: full-output recording is Windows-only — use Record output")
                    self._hear_mode_ev.clear()
                self.stop_ev.wait(0.2)
            return
        stream = None
        sr = ch = 0
        warned = ""

        def close_stream():
            nonlocal stream
            if stream is not None:
                cur = stream
                stream = None
                try:
                    cur.stop_stream()
                except Exception:
                    pass
                try:
                    cur.close()
                except Exception:
                    pass
                if getattr(self, "_win_hear_rec", None) is cur:
                    self._win_hear_rec = None

        while not self.stop_ev.is_set():
            if not self._hear_mode_ev.is_set() or self.cfg.get("record_mode") != "hear":
                close_stream()
                sr = ch = 0
                warned = ""
                self.stop_ev.wait(0.08)
                continue
            if stream is None:
                try:
                    p = getattr(self, "_pa", None)
                    if p is None:
                        raise RuntimeError("audio system not initialized")
                    dev = self._output_device_info(p, self.cfg.get("output"))
                    if dev is None:
                        raise RuntimeError("no output device found")
                    lb = self._find_output_loopback(p, dev)
                    if lb is None:
                        raise RuntimeError(f"no loopback for output device '{dev.get('name')}'")
                    sr = int(lb["defaultSampleRate"])
                    ch = max(1, int(lb.get("maxInputChannels") or 2))
                    stream = p.open(format=pa.paFloat32, channels=ch, rate=sr, input=True,
                                    input_device_index=lb["index"], frames_per_buffer=1024)
                    self._win_hear_rec = stream
                    self.log(f"what you hear: capturing output loopback ({lb['name']}, {sr} Hz x{ch})")
                except Exception as e:
                    msg = _short_err(e)
                    if msg != warned:
                        self.log(f"what you hear unavailable: {msg}")
                        warned = msg
                    close_stream()
                    self.stop_ev.wait(0.8)
                    continue
            try:
                raw = stream.read(1024, exception_on_overflow=False)
                x = np.frombuffer(raw, dtype=np.float32).reshape(-1, ch).mean(axis=1)
                rec = self.recorder
                if rec is not None and self.cfg.get("record_mode") == "hear":
                    rec.feed(x, sr)
            except Exception as e:
                if not self.stop_ev.is_set():
                    self.log(f"what you hear capture error: {_short_err(e)}")
                close_stream()
                self.stop_ev.wait(0.3)
        close_stream()

    def _passthrough_gain(self) -> float:
        """Background-volume gain for the layered original-music passthrough layer.

        Applies live while the FireRed music gate is active; same-language bypass (full original
        programme with no TTS) and other bypass uses stay at unity gain.
        """
        try:
            if self.raw_bypass_active():
                return max(0.0, min(1.0, float(getattr(self, "volume", 1.0))))
            if (self.music_gate_active() or self.music_handoff_active()) and not self.mt_bypass_active():
                return max(0.0, min(1.0, float(getattr(self, "bed_volume", 1.0))))
        except Exception:
            pass
        return 1.0

    def _bypass_passthrough_worker(self, pid, ev):
        if not IS_WIN:
            return
        if bool(self.cfg.get("harmo_stem_bus_v2", False)):
            return self._bypass_passthrough_worker_v2(pid, ev)
        cap = None
        out = None
        hc_sep = None
        hc_stream = None
        hc_label = ""
        hc_prev_on = False
        hc_was_running = False
        hc_retry_t = 0.0
        hc_bed_on = False
        hc_mix = ExponentialGainRamp(0.5)   # 0.5 s crossfade between original layer and HC bed
        hc_mix.set_immediate(0.0)
        hc_mix_target = 0.0
        hc_duck = DuckGain()
        hc_win_t = time.monotonic()
        hc_win_n = 0
        hc_win_acc_energy = 0.0
        hc_win_voc_energy = 0.0
        try:
            from procloop import ProcessLoopback
            cap = ProcessLoopback(pid, include_tree=True, rate=48000, channels=2, preserve_channels=True)
            p = getattr(self, "_pa", None)
            if p is None:
                return
            dev = self._output_device_info(p, self.cfg.get("output"))
            if dev is None:
                raise RuntimeError("no output device found")
            sr = int(dev["defaultSampleRate"])
            ch = max(1, min(2, int(dev.get("maxOutputChannels") or 2)))
            out = p.open(format=pa.paFloat32, channels=ch, rate=sr, output=True,
                         output_device_index=dev["index"], frames_per_buffer=AUDIO_OUTPUT_BUFFER_FRAMES)
            self._win_pass_out = out
            self.log(f"audio bypass: selected-app passthrough ready (pid {pid}, 48 kHz stereo → {dev['name']} {sr} Hz)")
            layer_gain = RampedLayerGain(1.5, 0.08, 1.0)   # 1.5 s fades/crossfades
            duck_gain = DuckGain()
            duck_prev = False
            while not ev.is_set() and not self.stop_ev.is_set():
                keepalive = (bool(self.cfg.get("music_passthrough")) or bool(self.cfg.get("harmochrono_bed"))) \
                            and (self._target or {}).get("mode") == "app"
                if not keepalive and not self.audio_bypass_active():
                    break
                tgt = self._target or {}
                if tgt.get("mode") != "app" or int(tgt.get("pid") or 0) != pid:
                    break
                # Drain continuously: when idle this keeps the loopback stream live (no device
                # startup pause). Layer transitions use a 0.5 s exponential fade; with Ramp up
                # music enabled on the music layer: 80 ms fade-in -> hold at start % -> curved
                # ramp to live Bg, then track Bg live. In HarmoChrono mode the same worker also
                # separates every incoming 48 kHz stereo block and plays the accompaniment stem
                # as the normal background bed under the continuous dub (ducked while TTS plays).
                a = cap.read()
                if len(a) == 0:
                    time.sleep(0.005)
                    continue
                raw = np.asarray(a, dtype=np.float32)
                if raw.ndim == 1:
                    raw = np.repeat(raw[:, None], 2, axis=1)
                if raw.shape[1] == 1:
                    raw = np.repeat(raw, 2, axis=1)
                raw = raw[:, :2]
                inc = getattr(self, "_incidents", None)
                if inc is not None:
                    try:
                        inc.push_stereo(raw)
                    except Exception:
                        pass

                hc_on = bool(self.cfg.get("harmochrono_bed"))
                active = self.music_layer_active()
                hard_bypass = bool(self.raw_bypass_active() or self.mt_bypass_active())
                keep_bg = bool(self.cfg.get("keep_background"))
                app_mode = (self._target or {}).get("mode") == "app"
                base_allowed = False
                try:
                    from harmochrono_live import should_process_harmochrono
                    base_allowed = should_process_harmochrono(hc_on, keep_bg, app_mode, False, True)
                except Exception:
                    base_allowed = False
                hc_normal_ok = bool(base_allowed and not hard_bypass)

                if hc_on != hc_prev_on:
                    if hc_stream is not None:
                        try:
                            hc_stream.reset()
                        except Exception:
                            pass
                    hc_prev_on = hc_on
                    hc_was_running = False
                    hc_bed_on = False
                    hc_mix_target = 0.0
                    hc_mix.set_immediate(0.0)
                    hc_duck.reset()

                if hard_bypass:
                    hc_bed_target = 0.0
                else:
                    hc_bed_target = 1.0 if (hc_normal_ok and not active
                                            and not self.music_handoff_active()) else 0.0
                if hc_bed_target != hc_mix_target:
                    hc_mix_target = hc_bed_target
                    if hard_bypass:
                        hc_mix.set_immediate(0.0)
                    else:
                        hc_mix.ramp_to(hc_mix_target, sr)
                hc_mix_active = bool(hc_bed_target > 0.0 or hc_mix.current > 1e-5
                                     or hc_mix.remain > 0)
                hc_wanted = bool(hc_normal_ok and hc_mix_active)
                if not hc_wanted and hc_was_running:
                    # Original layer / bypass is active and crossfade ended: stop HC until needed.
                    if hc_stream is not None:
                        try:
                            hc_stream.reset()
                        except Exception:
                            pass
                    hc_was_running = False

                hc_acc = None
                hc_voc = None
                if hc_wanted:
                    if hc_sep is None and time.monotonic() >= hc_retry_t:
                        try:
                            from harmochrono_live import (prepare_ort_gpu_overlay, load_harmochrono_separator,
                                                          HarmoChronoStream)
                            prepare_ort_gpu_overlay(self.log)
                            hc_sep, hc_label = load_harmochrono_separator(
                                MODELS_DIR / ".cache" / "harmochrono-hf", log=self.log)
                            hc_stream = HarmoChronoStream(hc_sep)
                            hc_retry_t = 0.0
                            self.log(f"harmochrono: live splitter ready (sep_base_48k, {hc_label}; "
                                     "10 ms hops, ~53 ms delay) — accompaniment bed under dub, 25% duck while speaking")
                        except Exception as e:
                            hc_retry_t = time.monotonic() + 5.0
                            self.log(f"harmochrono unavailable: {_short_err(e)} — using original layer/Demucs fallback")
                    if hc_sep is not None and hc_stream is not None:
                        try:
                            hc_acc, hc_voc = hc_stream.process(raw)
                            hc_was_running = True
                        except Exception as e:
                            self.log(f"harmochrono processing error: {_short_err(e)}")
                            try:
                                hc_stream.reset()
                            except Exception:
                                pass

                layer_out = None
                duck_active = False
                # HarmoChrono mode uses a short 0.5 s layer fade to match the HC bed crossfade.
                layer_gain.fade_out_s = 0.5 if hc_on else 1.5
                if active or layer_gain.stage != "idle":
                    try:
                        ramp_enabled = (bool(self.cfg.get("music_passthrough"))
                                        and bool(self.cfg.get("music_ramp_enabled"))
                                        and not hc_on
                                        and self.music_gate_active() and not self.mt_bypass_active()
                                        and not self.raw_bypass_active())
                        start_pct = max(0.0, min(100.0, float(self.cfg.get("music_ramp_start_percent", 10))))
                        hold_s = max(0.0, min(120.0, float(self.cfg.get("music_ramp_hold_seconds", 15.0))))
                        ramp_s = max(0.1, min(8.0, float(self.cfg.get("music_ramp_seconds", 2.0))))
                    except Exception:
                        ramp_enabled, start_pct, hold_s, ramp_s = False, 10.0, 15.0, 2.0
                    layer_gain.ramp_up_s = ramp_s
                    gain_target = self._passthrough_gain() if active else 0.0
                    # Start % is a fraction of the live Bg target, not absolute output:
                    # Bg 40% + Start 10% -> hold at 4%, then ramp to 100% of Bg (40%).
                    start_gain = relative_start_gain(gain_target, start_pct) if ramp_enabled else gain_target
                    a_out = raw
                    if sr != 48000:
                        a_out = resample_poly(a_out, sr, 48000, axis=0).astype(np.float32)
                    if ch == 1:
                        a_out = a_out.mean(axis=1, keepdims=True)
                    elif ch >= 2:
                        a_out = a_out[:, :2]
                    layer_out = layer_gain.process(a_out, sr, active, gain_target, ramp_enabled, start_gain, hold_s)
                    duck_active = bool(active and (self.music_gate_active() or self.music_handoff_active())
                                       and not self.mt_bypass_active()
                                       and not self.raw_bypass_active() and self.playing.is_set())
                    if duck_active != duck_prev:
                        duck_prev = duck_active
                        self.log(f"music gate duck: {'on' if duck_active else 'off'} — dubbing overlaps music; "
                                 f"pass-through layer at {int(round(MUSIC_DUCK_GAIN * 100))}% of its ramp/Bg gain")
                if layer_out is not None:
                    layer_out = duck_gain.process(layer_out, sr, duck_active)
                elif layer_gain.stage == "idle" and not active:
                    duck_gain.reset()
                    duck_prev = False

                hc_bed_out = None
                if (hc_on and hc_normal_ok and hc_mix_active and hc_acc is not None
                        and len(hc_acc) > 0):
                    bed = hc_acc
                    if sr != 48000:
                        bed = resample_poly(bed, sr, 48000, axis=0).astype(np.float32)
                    if ch == 1:
                        bed = bed.mean(axis=1, keepdims=True)
                    elif ch >= 2:
                        bed = bed[:, :2]
                    bed = hc_mix.apply(bed)
                    if bed is not None:
                        bed = bed * np.float32(self.bed_volume)
                        bed_duck_active = bool(self.playing.is_set() and not self.raw_bypass_active()
                                               and not self.mt_bypass_active())
                        bed = hc_duck.process(bed, sr, bed_duck_active)
                        hc_bed_out = bed
                hc_bed_on = hc_bed_out is not None

                if layer_out is not None or hc_bed_out is not None:
                    if layer_out is not None and hc_bed_out is not None:
                        n = min(len(layer_out), len(hc_bed_out))
                        mixed = np.clip(layer_out[:n] + hc_bed_out[:n], -1.0, 1.0).astype(np.float32)
                    elif layer_out is not None:
                        mixed = layer_out.astype(np.float32)
                    else:
                        mixed = hc_bed_out.astype(np.float32)
                    out.write(mixed.tobytes())

                if inc is not None:
                    try:
                        now_mon = time.monotonic()
                        # Unexpected overlap only for now: under the current rough music gate the
                        # raw layer deliberately sits under dub (Stage 3 makes them exclusive).
                        cond = bool(self.music_layer_active() and self.playing.is_set()
                                    and not (self.music_gate_active() or self.music_handoff_active())
                                    and not self.raw_bypass_active() and not self.mt_bypass_active())
                        trig = getattr(self, "_inc_raw_dub", None)
                        if trig is not None:
                            if cond and trig.update(True, now_mon):
                                self._incident_flush("raw_layer_during_dub")
                            elif not cond:
                                trig.update(False, now_mon)
                    except Exception:
                        pass

                if hc_on and hc_acc is not None and len(hc_acc):
                    try:
                        a64 = hc_acc.astype(np.float64)
                        hc_win_acc_energy += float(np.sum(a64 * a64))
                        if hc_voc is not None and len(hc_voc):
                            v64 = hc_voc.astype(np.float64)
                            hc_win_voc_energy += float(np.sum(v64 * v64))
                        hc_win_n += int(hc_acc.shape[0])
                        now = time.monotonic()
                        if now - hc_win_t >= 2.0 and hc_win_n > 0:
                            def _db(en):
                                return round(20.0 * math.log10(max(math.sqrt(en / max(1, hc_win_n)), 1e-6)), 1)
                            voc_db = _db(hc_win_voc_energy)
                            acc_db = _db(hc_win_acc_energy)
                            self.log(
                                f"harmochrono window: vocal {voc_db} dB / "
                                f"accompaniment {acc_db} dB | "
                                f"layer {'on' if self.music_layer_active() else 'off'} | "
                                f"bed {'on' if hc_bed_on else 'off'} | "
                                f"dub {'playing' if self.playing.is_set() else 'idle'}")
                            self._incident_event(
                                "harmochrono_window", vocal_db=voc_db, accompaniment_db=acc_db,
                                layer=bool(self.music_layer_active()), bed=bool(hc_bed_on),
                                dub=bool(self.playing.is_set()))
                            hc_win_t = now
                            hc_win_n = 0
                            hc_win_acc_energy = 0.0
                            hc_win_voc_energy = 0.0
                    except Exception:
                        pass
        except Exception as e:
            if not ev.is_set() and not self.stop_ev.is_set():
                self.log(f"audio bypass: passthrough unavailable: {_short_err(e)}")
        finally:
            if cap is not None:
                try:
                    cap.stop()
                except Exception:
                    pass
            if out is not None:
                try:
                    out.stop_stream()
                except Exception:
                    pass
                try:
                    out.close()
                except Exception:
                    pass
            if getattr(self, "_win_pass_out", None) is out:
                self._win_pass_out = None

    def _bypass_passthrough_worker_v2(self, pid, ev):
        """Stage 2 aligned StemBus path behind internal `harmo_stem_bus_v2`.

        Continuous 48 kHz HarmoChrono separation runs on the StemBus worker thread; this
        output thread only reads precomputed aligned rings (no separator calls) and applies
        the same layer/bed fades and duck envelopes. Scene state changes never stop/reset the
        separator. Capture playback starts after calibration + prefill; if HarmoChrono is not
        in use (Demucs backend / keep-background off / unavailable) the direct raw layer path
        remains identical in intent to the legacy worker.
        """
        if not IS_WIN:
            return
        sr = ch = 0
        cap = out = None
        hc_sep = None
        hc_label = ""
        hc_retry_t = 0.0
        bus = None
        mixer = None
        bus_ready = False
        bus_play = False
        calib_blocks = []
        calib_frames = 0
        capture_pos = 0
        delay_frames = STEM_BUS_NOMINAL_DELAY_FRAMES
        prefill_frames = max(480, int(round(STEM_BUS_PREFILL_SECONDS * STEM_BUS_SR)))
        calib_need = max(4800, int(round(STEM_BUS_CALIBRATION_SECONDS * STEM_BUS_SR)))
        ring_frames = max(STEM_BUS_SR * 2, int(round(STEM_BUS_RING_SECONDS * STEM_BUS_SR)))

        layer_gain_raw = RampedLayerGain(1.5, 0.08, 1.0)
        duck_gain_raw = DuckGain()
        duck_prev_raw = False

        layer_gain_env = RampedLayerGain(1.5, 0.08, 1.0)
        duck_gain_env = DuckGain()
        duck_prev_env = False
        scene_duck_env = DuckGain(duck_gain=SPEECH_MUSIC_DUCK_GAIN,
                                  attack_s=SPEECH_MUSIC_DUCK_ATTACK_S,
                                  release_s=SPEECH_MUSIC_DUCK_RELEASE_S)
        scene_duck_prev = False
        hc_mix = ExponentialGainRamp(0.5)
        hc_mix.set_immediate(0.0)
        hc_mix_target = 0.0
        hc_duck = DuckGain()
        hc_bed_on = False
        hc_win_t = time.monotonic()
        hc_win_n = 0
        hc_win_acc_energy = 0.0
        hc_win_voc_energy = 0.0
        scene_win_t = time.monotonic()
        scene_win_n = 0
        scene_acc_energy = 0.0
        scene_voc_energy = 0.0
        scene_router = getattr(self, "_scene_router", None)
        last_bus_stats = None

        def _write_raw_layer(raw, hc_on, active, sr_out, ch_out):
            nonlocal duck_prev_raw
            layer_gain_raw.fade_out_s = 0.5 if hc_on else 1.5
            layer_out = None
            duck_active = False
            if active or layer_gain_raw.stage != "idle":
                try:
                    ramp_enabled = (bool(self.cfg.get("music_passthrough"))
                                    and bool(self.cfg.get("music_ramp_enabled"))
                                    and not hc_on
                                    and self.music_gate_active() and not self.mt_bypass_active()
                                    and not self.raw_bypass_active())
                    start_pct = max(0.0, min(100.0, float(self.cfg.get("music_ramp_start_percent", 10))))
                    hold_s = max(0.0, min(120.0, float(self.cfg.get("music_ramp_hold_seconds", 15.0))))
                    ramp_s = max(0.1, min(8.0, float(self.cfg.get("music_ramp_seconds", 2.0))))
                except Exception:
                    ramp_enabled, start_pct, hold_s, ramp_s = False, 10.0, 15.0, 2.0
                layer_gain_raw.ramp_up_s = ramp_s
                gain_target = self._passthrough_gain() if active else 0.0
                start_gain = relative_start_gain(gain_target, start_pct) if ramp_enabled else gain_target
                a_out = raw
                if sr_out != 48000:
                    a_out = resample_poly(a_out, sr_out, 48000, axis=0).astype(np.float32)
                if ch_out == 1:
                    a_out = a_out.mean(axis=1, keepdims=True)
                elif ch_out >= 2:
                    a_out = a_out[:, :2]
                layer_out = layer_gain_raw.process(a_out, sr_out, active, gain_target,
                                                   ramp_enabled, start_gain, hold_s)
                duck_active = bool(active and (self.music_gate_active() or self.music_handoff_active())
                                   and not self.mt_bypass_active()
                                   and not self.raw_bypass_active() and self.playing.is_set())
                if duck_active != duck_prev_raw:
                    duck_prev_raw = duck_active
                    self.log(f"music gate duck: {'on' if duck_active else 'off'} — dubbing overlaps music; "
                             f"pass-through layer at {int(round(MUSIC_DUCK_GAIN * 100))}% of its ramp/Bg gain")
            if layer_out is not None:
                layer_out = duck_gain_raw.process(layer_out, sr_out, duck_active)
                try:
                    expected = len(a_out)
                    if len(layer_out) < expected:
                        pad = np.zeros((expected - len(layer_out), layer_out.shape[1]), dtype=np.float32)
                        layer_out = np.concatenate([layer_out, pad], axis=0)
                except Exception:
                    pass
            elif layer_gain_raw.stage == "idle" and not active:
                duck_gain_raw.reset()
                duck_prev_raw = False
            if layer_out is not None and out is not None:
                out.write(np.asarray(layer_out, dtype=np.float32).tobytes())

        try:
            from procloop import ProcessLoopback
            cap = ProcessLoopback(pid, include_tree=True, rate=48000, channels=2, preserve_channels=True)
            p = getattr(self, "_pa", None)
            if p is None:
                return
            dev = self._output_device_info(p, self.cfg.get("output"))
            if dev is None:
                raise RuntimeError("no output device found")
            sr = int(dev["defaultSampleRate"])
            ch = max(1, min(2, int(dev.get("maxOutputChannels") or 2)))
            out = p.open(format=pa.paFloat32, channels=ch, rate=sr, output=True,
                         output_device_index=dev["index"], frames_per_buffer=AUDIO_OUTPUT_BUFFER_FRAMES)
            self._win_pass_out = out
            self.log(f"audio bypass: selected-app passthrough ready (pid {pid}, 48 kHz stereo → {dev['name']} {sr} Hz; "
                     "Stem Bus v2)")
            while not ev.is_set() and not self.stop_ev.is_set():
                keepalive = (bool(self.cfg.get("music_passthrough")) or bool(self.cfg.get("harmochrono_bed"))) \
                            and (self._target or {}).get("mode") == "app"
                if not keepalive and not self.audio_bypass_active():
                    break
                tgt = self._target or {}
                if tgt.get("mode") != "app" or int(tgt.get("pid") or 0) != pid:
                    break
                a = cap.read()
                if len(a) == 0:
                    time.sleep(0.005)
                    continue
                raw = np.asarray(a, dtype=np.float32)
                if raw.ndim == 1:
                    raw = np.repeat(raw[:, None], 2, axis=1)
                if raw.shape[1] == 1:
                    raw = np.repeat(raw, 2, axis=1)
                raw = raw[:, :2]
                inc = getattr(self, "_incidents", None)
                if inc is not None:
                    try:
                        inc.push_stereo(raw)
                    except Exception:
                        pass

                hc_on = bool(self.cfg.get("harmochrono_bed"))
                active = self.music_layer_active()
                hard_bypass = bool(self.raw_bypass_active() or self.mt_bypass_active())
                keep_bg = bool(self.cfg.get("keep_background"))
                app_mode = (self._target or {}).get("mode") == "app"
                try:
                    from harmochrono_live import should_process_harmochrono
                    base_allowed = should_process_harmochrono(hc_on, keep_bg, app_mode, False, True)
                except Exception:
                    base_allowed = False
                hc_runtime_on = bool(base_allowed)
                hc_normal_ok = bool(base_allowed and not hard_bypass)

                if not hc_runtime_on:
                    if bus is not None:
                        try:
                            bus.stop(timeout=0.8)
                        except Exception:
                            pass
                        bus = None
                        mixer = None
                        bus_ready = False
                        bus_play = False
                        calib_blocks = []
                        calib_frames = 0
                        capture_pos = 0
                    hc_mix_target = 0.0
                    hc_mix.set_immediate(0.0)
                    hc_duck.reset()
                    hc_bed_on = False
                    _write_raw_layer(raw, hc_on, active, sr, ch)
                else:
                    if hc_sep is None:
                        now = time.monotonic()
                        if now >= hc_retry_t:
                            try:
                                from harmochrono_live import (prepare_ort_gpu_overlay,
                                                              load_harmochrono_separator)
                                prepare_ort_gpu_overlay(self.log)
                                hc_sep, hc_label = load_harmochrono_separator(
                                    MODELS_DIR / ".cache" / "harmochrono-hf", log=self.log)
                                hc_retry_t = 0.0
                                nom = getattr(hc_sep, "algorithmic_delay_samples", None)
                                if nom is not None:
                                    delay_frames = int(nom)
                                self.log(f"harmochrono: live splitter ready (sep_base_48k, {hc_label}; "
                                         "Stem Bus v2 continuous aligned stems)")
                            except Exception as e:
                                hc_retry_t = time.monotonic() + STEM_BUS_RETRY_SECONDS
                                self.log(f"harmochrono unavailable: {_short_err(e)} — using original layer/Demucs fallback")
                    if hc_sep is None:
                        hc_mix_target = 0.0
                        hc_mix.set_immediate(0.0)
                        hc_bed_on = False
                        _write_raw_layer(raw, hc_on, active, sr, ch)
                    elif not bus_ready:
                        calib_blocks.append(raw.copy())
                        calib_frames += len(raw)
                        if calib_frames < calib_need:
                            continue
                        samples = np.concatenate(calib_blocks, axis=0)[:calib_need]
                        calib_blocks = []
                        calib_frames = 0
                        try:
                            from stem_bus import start_live_stem_bus
                            bus, mixer, info = start_live_stem_bus(
                                hc_sep, samples, fallback_delay_frames=delay_frames,
                                capacity_frames=ring_frames,
                                max_lag_frames=int(0.20 * STEM_BUS_SR))
                            delay_frames = int(info["delay_frames"])
                            bus_ready = True
                            bus_play = False
                            capture_pos = 0
                            self.log(
                                f"harmochrono: Stem Bus v2 ready — delay {info['delay_frames']} frames "
                                f"({info['delay_ms']:.2f} ms; measured {info['measured_lag_samples']} "
                                f"score {info['score']:.3f}, "
                                f"{'calibrated' if info['used_calibration'] else 'nominal fallback'}); "
                                f"prefill {int(round(STEM_BUS_PREFILL_SECONDS * 1000))} ms")
                        except Exception as e:
                            self.log(f"harmochrono Stem Bus v2 setup error: {_short_err(e)}")
                            bus = None
                            mixer = None
                            bus_ready = False
                            bus_play = False
                            hc_sep = None
                            hc_retry_t = time.monotonic() + STEM_BUS_RETRY_SECONDS
                            continue

                    if bus_ready:
                        if hard_bypass:
                            hc_bed_target = 0.0
                        else:
                            hc_bed_target = 1.0 if (hc_normal_ok and not active
                                                    and not self.music_handoff_active()) else 0.0
                        if hc_bed_target != hc_mix_target:
                            hc_mix_target = hc_bed_target
                            if hard_bypass:
                                hc_mix.set_immediate(0.0)
                            else:
                                hc_mix.ramp_to(hc_mix_target, STEM_BUS_SR)
                        hc_mix_active = bool(hc_bed_target > 0.0 or hc_mix.current > 1e-5
                                             or hc_mix.remain > 0)

                        bus.feed_capture(capture_pos, raw)
                        capture_pos += len(raw)
                        if not bus_play:
                            ready = bus.ready_end(("original", "vocals", "accompaniment"))
                            if capture_pos >= prefill_frames and ready >= capture_pos - prefill_frames:
                                mixer.cursor = max(0, capture_pos - prefill_frames)
                                bus_play = True
                            else:
                                continue

                        n = len(raw)
                        ones = np.ones((n, 2), dtype=np.float32)
                        try:
                            ramp_enabled = (bool(self.cfg.get("music_passthrough"))
                                            and bool(self.cfg.get("music_ramp_enabled"))
                                            and not hc_on
                                            and self.music_gate_active() and not self.mt_bypass_active()
                                            and not self.raw_bypass_active())
                            start_pct = max(0.0, min(100.0, float(self.cfg.get("music_ramp_start_percent", 10))))
                            hold_s = max(0.0, min(120.0, float(self.cfg.get("music_ramp_hold_seconds", 15.0))))
                            ramp_s = max(0.1, min(8.0, float(self.cfg.get("music_ramp_seconds", 2.0))))
                        except Exception:
                            ramp_enabled, start_pct, hold_s, ramp_s = False, 10.0, 15.0, 2.0
                        layer_gain_env.fade_out_s = 0.5
                        layer_gain_env.ramp_up_s = ramp_s
                        scene_on = bool(self.scene_router_enabled() and self.scene_decision_fresh())
                        scene_perf = bool(scene_on and self.scene_state() == "music_performance")
                        scene_som = bool(scene_on and self.scene_state() == "speech_over_music")
                        gain_target = (float(self.bed_volume) if scene_on
                                       else (self._passthrough_gain() if active else 0.0)) if active else 0.0
                        start_gain = relative_start_gain(gain_target, start_pct) if ramp_enabled else gain_target
                        speech_hold = self.speech_pending_or_playing() if scene_on else bool(self.playing.is_set())
                        layer_env = None
                        if active or layer_gain_env.stage != "idle":
                            layer_env = layer_gain_env.process(ones, STEM_BUS_SR, active, gain_target,
                                                               ramp_enabled, start_gain, hold_s)
                            if layer_env is not None and len(layer_env) < n:
                                pad = np.zeros((n - len(layer_env), 2), dtype=np.float32)
                                layer_env = np.concatenate([layer_env, pad], axis=0)
                            if layer_env is not None:
                                if scene_on:
                                    if scene_som:
                                        duck_active = bool(active and speech_hold
                                                           and not self.raw_bypass_active()
                                                           and not self.mt_bypass_active())
                                        layer_env = scene_duck_env.process(layer_env, STEM_BUS_SR, duck_active)
                                        if duck_active != scene_duck_prev:
                                            scene_duck_prev = duck_active
                                            self.log(
                                                f"speech-over-music duck: {'on' if duck_active else 'off'} — "
                                                f"original bed held at "
                                                f"{int(round(SPEECH_MUSIC_DUCK_GAIN * 100))}% of Bg while speech "
                                                "plays/queues")
                                    else:
                                        # music_performance (no spoken TTS) or speech_only layer fade-out:
                                        # release any prior hold-duck; no overlap restriction needed.
                                        layer_env = scene_duck_env.process(layer_env, STEM_BUS_SR, False)
                                        if scene_duck_prev:
                                            scene_duck_prev = False
                                            self.log("speech-over-music duck: off — music performance scene")
                                else:
                                    duck_active = bool(active
                                                       and (self.music_gate_active() or self.music_handoff_active())
                                                       and not self.mt_bypass_active()
                                                       and not self.raw_bypass_active() and speech_hold)
                                    layer_env = duck_gain_env.process(layer_env, STEM_BUS_SR, duck_active)
                                    if duck_active != duck_prev_env:
                                        duck_prev_env = duck_active
                                        self.log(f"music gate duck: {'on' if duck_active else 'off'} — dubbing overlaps music; "
                                                 f"pass-through layer at {int(round(MUSIC_DUCK_GAIN * 100))}% of its ramp/Bg gain")
                            elif layer_gain_env.stage == "idle" and not active:
                                duck_gain_env.reset()
                                duck_prev_env = False
                                scene_duck_env.reset()
                                scene_duck_prev = False
                        layer_gain_scalar = layer_env if layer_env is not None else 0.0

                        hc_bed_env = None
                        if hc_on and hc_normal_ok and hc_mix_active:
                            env = hc_mix.apply(ones)
                            if env is not None:
                                env = env * np.float32(self.bed_volume)
                                bed_duck_active = bool(speech_hold and not self.raw_bypass_active()
                                                       and not self.mt_bypass_active())
                                hc_bed_env = hc_duck.process(env, STEM_BUS_SR, bed_duck_active)
                        hc_bed_on = hc_bed_env is not None
                        bed_gain = hc_bed_env if hc_bed_env is not None else 0.0

                        cursor0 = mixer.cursor
                        mixed = mixer.render(n, original_gain=layer_gain_scalar,
                                             accompaniment_gain=bed_gain)
                        if sr != STEM_BUS_SR:
                            mixed = resample_poly(mixed, sr, STEM_BUS_SR, axis=0).astype(np.float32)
                        if ch == 1:
                            mixed = mixed.mean(axis=1, keepdims=True)
                        elif ch >= 2:
                            mixed = mixed[:, :2]
                        if len(mixed):
                            out.write(mixed.astype(np.float32).tobytes())

                        try:
                            acc_d, acc_v = bus.accompaniment.read(cursor0, n)
                            voc_d, voc_v = bus.vocals.read(cursor0, n)
                            a64 = acc_d.astype(np.float64) if bool(acc_v.all()) else None
                            v64 = voc_d.astype(np.float64) if bool(voc_v.all()) else None
                            if a64 is not None:
                                ae = float(np.sum(a64 * a64))
                                hc_win_acc_energy += ae
                                scene_acc_energy += ae
                            if v64 is not None:
                                ve = float(np.sum(v64 * v64))
                                hc_win_voc_energy += ve
                                scene_voc_energy += ve
                            if a64 is not None and v64 is not None:
                                scene_win_n += n
                            hc_win_n += n
                            now = time.monotonic()
                            # Stage 3 scene router: ~0.25 s stem-energy windows + latest FireRed metrics.
                            if now - scene_win_t >= 0.25:
                                if (scene_win_n > 0 and scene_router is not None
                                        and self.scene_router_enabled()):
                                    try:
                                        vdb = 20.0 * math.log10(max(
                                            math.sqrt(scene_voc_energy / max(1, scene_win_n)), 1e-6))
                                        adb = 20.0 * math.log10(max(
                                            math.sqrt(scene_acc_energy / max(1, scene_win_n)), 1e-6))
                                        fire_fresh = (now - float(getattr(self, "_gate_last_t", 0.0) or 0.0)) <= 1.5
                                        sp = float(getattr(self, "_gate_last_speech_frac", 0.0) or 0.0) if fire_fresh else 0.0
                                        si = float(getattr(self, "_gate_last_singing_frac", 0.0) or 0.0) if fire_fresh else 0.0
                                        mu = float(getattr(self, "_gate_last_music_frac", 0.0) or 0.0) if fire_fresh else 0.0
                                        dec = scene_router.update(now, vdb, adb, sp, si, mu)
                                        self._publish_scene_decision(
                                            dec.as_dict() if hasattr(dec, "as_dict") else dec)
                                    except Exception:
                                        pass
                                scene_win_t = now
                                scene_win_n = 0
                                scene_acc_energy = 0.0
                                scene_voc_energy = 0.0
                            if now - hc_win_t >= 2.0 and hc_win_n > 0:
                                def _db(en):
                                    return round(20.0 * math.log10(
                                        max(math.sqrt(en / max(1, hc_win_n)), 1e-6)), 1)
                                voc_db = _db(hc_win_voc_energy)
                                acc_db = _db(hc_win_acc_energy)
                                self.log(
                                    f"harmochrono window: vocal {voc_db} dB / "
                                    f"accompaniment {acc_db} dB | "
                                    f"layer {'on' if self.music_layer_active() else 'off'} | "
                                    f"bed {'on' if hc_bed_on else 'off'} | "
                                    f"dub {'playing' if self.playing.is_set() else 'idle'}")
                                try:
                                    bst = bus.stats
                                except Exception:
                                    bst = {}
                                self._incident_event(
                                    "harmochrono_window", vocal_db=voc_db, accompaniment_db=acc_db,
                                    layer=bool(self.music_layer_active()), bed=bool(hc_bed_on),
                                    dub=bool(self.playing.is_set()), scene=self.scene_state(),
                                    underruns=int(mixer.underruns),
                                    dropped_blocks=int(bst.get("dropped_blocks", 0) or 0),
                                    discontinuities=int(bst.get("discontinuities", 0) or 0),
                                    hop_ms_p95=bst.get("hop_ms_p95"))
                                hc_win_t = now
                                hc_win_n = 0
                                hc_win_acc_energy = 0.0
                                hc_win_voc_energy = 0.0
                            try:
                                bst = bus.stats
                                triple = (int(mixer.underruns), int(bst.get("dropped_blocks", 0) or 0),
                                          int(bst.get("discontinuities", 0) or 0))
                                if triple != last_bus_stats:
                                    last_bus_stats = triple
                                    if any(triple):
                                        self.log(
                                            "harmochrono Stem Bus v2 warning: "
                                            f"underruns={triple[0]} dropped={triple[1]} "
                                            f"discontinuities={triple[2]} hops={bst.get('hops', 0)}")
                                        self._incident_event(
                                            "stem_bus_stats", underruns=triple[0],
                                            dropped_blocks=triple[1], discontinuities=triple[2],
                                            hops=bst.get("hops", 0), hop_ms_p95=bst.get("hop_ms_p95"))
                            except Exception:
                                pass
                        except Exception:
                            pass

                if inc is not None:
                    try:
                        now_mon = time.monotonic()
                        cond = bool(self.music_layer_active() and self.playing.is_set()
                                    and not (self.music_gate_active() or self.music_handoff_active())
                                    and not self.raw_bypass_active() and not self.mt_bypass_active())
                        trig = getattr(self, "_inc_raw_dub", None)
                        if trig is not None:
                            if cond and trig.update(True, now_mon):
                                self._incident_flush("raw_layer_during_dub")
                            elif not cond:
                                trig.update(False, now_mon)
                    except Exception:
                        pass
        except Exception as e:
            if not ev.is_set() and not self.stop_ev.is_set():
                self.log(f"audio bypass: passthrough unavailable: {_short_err(e)}")
        finally:
            if bus is not None:
                try:
                    bus.stop(timeout=1.0)
                except Exception:
                    pass
            if cap is not None:
                try:
                    cap.stop()
                except Exception:
                    pass
            if out is not None:
                try:
                    out.stop_stream()
                except Exception:
                    pass
                try:
                    out.close()
                except Exception:
                    pass
            if getattr(self, "_win_pass_out", None) is out:
                self._win_pass_out = None

    def mt_ready(self):
        """Called by the app when the translator server is up (or its start attempt finished)."""
        self._mt_ready.set()

    def start(self):
        if self.recorder is not None:
            # What you Hear may already be recording from the Start-button click (pre-dub source);
            # keep that recording/timeline alive across engine startup instead of resetting it.
            keep_hear = False
            if self.cfg.get("record_mode") == "hear":
                try:
                    keep_hear = bool(self.recorder.is_active() or self.recorder.is_pending())
                except Exception:
                    keep_hear = False
            if not keep_hear:
                try:
                    self.recorder.reset()
                except Exception:
                    pass
        self._app_sink_state = None
        if IS_WIN:
            self._pa = pa.PyAudio()
            if self._target.get("mode") == "app":
                self._switch_default_to_sink()
        elif self._target.get("mode") == "app":
            self._linux_prepare_app_sink(self._target.get("pid"))
        if self.cfg.get("record_mode") == "hear":
            self._hear_mode_ev.set()
        else:
            self._hear_mode_ev.clear()
        if self.cfg.get("harmochrono_bed"):
            try:
                from harmochrono_live import prepare_ort_gpu_overlay
                prepare_ort_gpu_overlay(self.log)
            except Exception:
                pass
        self._threads = []
        for fn in (self._worker, self._player, self._capture, self._bed_worker, self._bed_player,
                   self._music_gate_worker, self._hear_capture_worker):
            t = threading.Thread(target=fn, daemon=True)
            t.start()
            self._threads.append(t)
        if (IS_WIN and self._target.get("mode") == "app"
                and (self.cfg.get("music_passthrough") or self.cfg.get("harmochrono_bed")
                     or self.raw_bypass_active())):
            self._start_bypass_passthrough()       # pre-warm original-audio layer / raw bypass / HarmoChrono capture

    def stop(self, join_timeout: float = 4.0):
        if self.recorder is not None:
            try:
                self.recorder.stop("dubbing stopped")
            except Exception:
                pass
        pass_thread = getattr(self, "_bypass_pass_thread", None)
        self._music_gate_ev.clear()
        self._reset_scene_router()
        self._stop_bypass_passthrough(join=False)
        self.stop_ev.set()
        self._retarget_ev.set()      # wake the capture thread if it is waiting between targets
        self.chunks_q.put(None)
        self.audio_q.put(None)
        self.bed_q.put(None)
        self._abort_io()             # unblock player/capture I/O: audio stops now, threads exit promptly
        if pass_thread is not None and pass_thread is not threading.current_thread():
            pass_thread.join(timeout=1.0)
        deadline = time.time() + join_timeout
        for t in getattr(self, "_threads", []):
            t.join(timeout=max(0.05, deadline - time.time()))
        st = getattr(self, "_sink_thread", None)
        if st is not None:
            st.join(timeout=1.0)
        for q in (self.audio_q, self.bed_q):
            try:                     # discard audio that was queued but never played
                while True:
                    q.get_nowait()
            except Exception:
                pass
        if IS_WIN:
            self._restore_default_device()
            threads = getattr(self, "_threads", [])
            busy = any(t.is_alive() for t in threads[1:3])       # player / capture still inside PortAudio
            if getattr(self, "_pa", None) is not None and not busy:
                try:
                    self._pa.terminate()
                except Exception:
                    pass
                self._pa = None
            elif busy and getattr(self, "_pa", None) is not None:
                # never terminate PortAudio under running threads (segfault risk): let them finish first
                pa_obj, self._pa = self._pa, None

                def _later():
                    for t in threads[1:3]:
                        t.join(timeout=10.0)
                    try:
                        pa_obj.terminate()
                    except Exception:
                        pass

                threading.Thread(target=_later, daemon=True, name="opendub-pa-cleanup").start()
        else:
            self._linux_restore_app_sink()

    def _abort_io(self):
        """Abort PortAudio streams / terminate pacat pipes so blocked player/capture threads return now."""
        for attr in ("_win_out", "_win_cap", "_win_mic", "_win_bed_out", "_win_pass_out", "_win_hear_rec"):
            s = getattr(self, attr, None)
            if s is not None:
                try:
                    s.abort_stream()
                except Exception:
                    pass
        for attr in ("_linux_player_proc", "_linux_cap_proc", "_linux_bed_proc"):
            p = getattr(self, attr, None)
            if p is not None:
                try:
                    p.terminate()
                except Exception:
                    pass

    # ---- live capture re-targeting (system loopback <-> app / other app or device, no dub restart) ----
    @staticmethod
    def _norm_target(mode, pid=0, capture="", mic_device=""):
        m = (mode or "loopback").strip().lower()
        if m == "app":
            return {"mode": "app", "pid": int(pid or 0), "capture": "", "mic": ""}
        if m == "mic":
            return {"mode": "mic", "pid": 0, "capture": "", "mic": (mic_device or "").strip()}
        return {"mode": "loopback", "pid": 0, "capture": (capture or "").strip(), "mic": ""}

    def target(self):
        """Current normalized capture target: {'mode', 'pid', 'capture', 'mic'}."""
        return dict(getattr(self, "_target", {}) or {})

    def retarget(self, mode, pid=0, capture="", mic_device=""):
        """Switch capture live (loopback <-> app <-> mic, other app/device) without restarting the dub."""
        new = self._norm_target(mode, pid, capture, mic_device)
        if new == getattr(self, "_target", None):
            return False
        self._target = new
        self.cfg["capture_mode"] = new["mode"]
        self.cfg["app_pid"] = new["pid"]
        if new["mode"] == "loopback":
            self.cfg["capture"] = new["capture"]
        elif new["mode"] == "mic":
            self.cfg["mic_device"] = new["mic"]
        with self._music_gate_lock:
            self._gate_in = np.zeros(0, dtype=np.float32)
        self._set_music_gate_state("off", quiet=True)
        self._reset_scene_router()
        self._retarget_ev.set()
        if new["mode"] == "app":
            if self.audio_bypass_active():
                if IS_WIN:
                    if not getattr(self, "_sink_switched", False):
                        self._switch_default_to_sink()
                    self._start_bypass_passthrough()
                self.log(f"capture: switching live to app mode (pid {new['pid']}) — original-audio passthrough "
                         "active (only this PID audible)")
            else:
                if IS_WIN and (self.cfg.get("music_passthrough") or self.cfg.get("harmochrono_bed")):
                    self._start_bypass_passthrough()   # pre-warm for the new app PID
                self.log(f"capture: switching live to app mode (pid {new['pid']}) — muting original audio, "
                         "dubbing continues")
        elif new["mode"] == "mic":
            if IS_WIN:
                self._stop_bypass_passthrough()
            self.log(f"capture: switching live to microphone '{new['mic'] or 'default'}' — dubbing continues")
        else:
            if IS_WIN:
                self._stop_bypass_passthrough()
            self.log("capture: switching live to system loopback — original audio restored, dubbing continues")
        return True

    def _switch_default_to_sink(self):
        if getattr(self, "_sink_switched", False) and getattr(self, "_sink_id", None):
            return                                   # already switched (e.g. live re-target kept app mode)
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
            sink = find_silent_sink()
            if sink is None:
                self._prev_default_ids = prev
                self.log("app mode: no silent sink found (need 'Voicemeeter Input' or 'CABLE Input') — default device not switched")
                return
            # remember the last real output device; if an earlier session left the default on the
            # silent sink, restore from that remembered device instead of "restoring" to the sink
            real = next((did for did in prev.values() if did and did != sink.id), "")
            if real:
                self._remember_real_default(real)
                for r, did in list(prev.items()):
                    if did == sink.id:
                        prev[r] = real
            self._prev_default_ids = prev
            AudioUtilities.SetDefaultDevice(sink.id, roles=roles)
            self._sink_switched = True
            self._sink_id = sink.id
            old_ev = getattr(self, "_sink_stop_ev", None)
            if old_ev is not None:
                old_ev.set()                         # retire any previous watchdog
            ev = threading.Event()
            self._sink_stop_ev = ev
            self._sink_thread = threading.Thread(target=self._sink_watchdog, args=(ev, sink.id), daemon=True)
            self._sink_thread.start()
            self.log(f"app mode: default output switched to silent sink ({sink.FriendlyName}) — you hear only the dub")
        except Exception as e:
            self.log(f"could not switch default device: {e}")

    def _remember_real_default(self, dev_id):
        """Persist the last non-silent default output device id in the config file (locked, atomic)."""
        try:
            with _CFG_LOCK:
                data = {}
                if CONFIG_FILE.exists():
                    data = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
                if data.get("last_out_id") != dev_id:
                    data["last_out_id"] = dev_id
                    _atomic_write_text(CONFIG_FILE, json.dumps(data, indent=2))
                try:
                    self.cfg["last_out_id"] = dev_id
                except Exception:
                    pass
        except Exception:
            pass

    def _sink_watchdog(self, ev=None, sink_id=None):
        # keep the default output on the silent sink while app mode is active
        ev = ev or getattr(self, "_sink_stop_ev", None) or threading.Event()
        sink_id = sink_id or getattr(self, "_sink_id", None)
        try:
            import comtypes
            try:
                comtypes.CoInitialize()
            except Exception:
                pass
            from pycaw.pycaw import AudioUtilities
            while not self.stop_ev.is_set() and not ev.is_set():
                try:
                    if AudioUtilities.GetSpeakers().id != sink_id:
                        AudioUtilities.SetDefaultDevice(sink_id)
                        self.log("app mode: default output re-switched to silent sink")
                except Exception:
                    pass
                ev.wait(1.5)
        except Exception:
            pass

    def _restore_default_device(self):
        ev = getattr(self, "_sink_stop_ev", None)
        if ev is not None:
            ev.set()                                 # stop the watchdog before restoring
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
            pre = self._preloaded_whisper
            self._preloaded_whisper = None
            if pre is not None and pre[0] is not None and pre[3] == cfg.get("model"):
                wm, dev, elapsed = pre[0], pre[1], pre[2]
                self.log(f"whisper {cfg['model']} preloaded + warmed on {dev} in {elapsed:.1f}s "
                         "(while servers started)")
            else:
                wm, dev, elapsed = load_whisper_model(cfg["model"], log=self.log)
                self.log(f"whisper {cfg['model']} loaded on {dev} in {elapsed:.1f}s")
        except Exception as e:
            hint = " (not enough RAM — close other apps or pick a smaller model)" if "alloc" in str(e).lower() else ""
            self.log(f"whisper load failed: {e}{hint}")
            self.stop_ev.set()
            return
        # Always generate candidate-language diagnostics: they are stored in the session buffer and
        # log file; the UI log only displays them when Verbose is enabled (can be toggled later).
        lang_state = LanguageState(cfg.get("lang") or "ar", verbose=True)  # shared locked/unlocked Auto logic
        pending = None      # held short fragment waiting for merge
        pending_meta = None # merged exact-range/FireRed metadata for held fragments
        pending_t = 0.0
        MERGE_MIN = 2.2     # fragments shorter than this (s of audio) are held and merged with the next chunk
        IDLE_FLUSH = 0.9    # ... flushed after this much quiet
        HOLD_CAP = 9.0
        whisper_policy = get_whisper_policy()
        text_guards = TextGuardState(
            whisper_policy, overlap_samples=int(round(effective_overlap_seconds(cfg) * 16000)),
            collapse_enabled=bool(self.cfg.get("collapse_repeats", True)))
        with self._overlap_cfg_lock:
            overlap_cfg_version = self._overlap_cfg_version

        # ---- optional CPU voice assistants (session-local state; off unless the Voice checkboxes are on) ----
        g_state = {"clf": None, "failed": False, "last": None, "voice": None}   # speaker gender -> voice
        d_state = {"tracker": None, "failed": False, "voices": {}}             # session speaker id -> voice label
        live_clone = (self._base_label in REALTIME_CLONE_LABELS)              # Realtime clone (either mode)

        def _live_lock_log(key, sec):
            who = (f"speaker {key[1] + 1}" if isinstance(key, tuple) and key[0] == "spk"
                   else "live voice")
            self.log(f"realtime clone: {who} locked ({sec:.1f}s captured speech)")

        live_book = LiveVoiceBook(on_lock=_live_lock_log)
        last_live_ref = None
        last_live_sid = None
        auto_reset_pending = False

        def _ensure_gender():
            if g_state["clf"] is not None or g_state["failed"]:
                return g_state["clf"]
            try:
                if not _file_ok(GENDER_MODEL, GENDER_MODEL_SIZE):
                    if not g_state.get("missing_logged"):
                        self.log("gender classifier model missing — download it to use gender matching")
                        g_state["missing_logged"] = True
                    return None
                import speaker_gender
                clf = speaker_gender.GenderClassifier(str(GENDER_MODEL))
                if not clf.available():
                    raise RuntimeError("onnxruntime unavailable")
                clf.classify(np.zeros(16000, dtype=np.float32))      # warm up (loads onnxruntime/scipy once)
                g_state["clf"] = clf
            except Exception as e:
                g_state["failed"] = True
                self.log(f"gender classifier unavailable: {_short_err(e)}")
            return g_state["clf"]

        def _ensure_tracker():
            if d_state["tracker"] is not None or d_state["failed"]:
                return d_state["tracker"]
            try:
                if not diarize_models_ok():
                    if not d_state.get("missing_logged"):
                        self.log("speaker diarization models missing — download them to use voice per speaker")
                        d_state["missing_logged"] = True
                    return None
                import speaker_diarize
                tr = speaker_diarize.SpeakerTracker(models_cache=str(POLYVOICE_DIR))
                if not tr.available():
                    raise RuntimeError("polyvoice unavailable (needs Python 3.12)")
                d_state["tracker"] = tr
                self.log("speaker diarization ready (polyvoice)")
            except Exception as e:
                d_state["failed"] = True
                self.log(f"speaker diarization unavailable: {_short_err(e)}")
            return d_state["tracker"]

        def _gender_voice(g):
            """Gender mode: keep the chosen bank voice if its gender matches, else first matching bank clip."""
            files = bank_voice_files()
            base = self._base_label
            if g and base in files and files[base].stem.lower().startswith(g):
                return base
            pool = bank_voice_labels(g) or bank_voice_labels(None)
            return pool[0] if pool else None

        def _new_speaker_voice(g):
            """Speaker mode: an unused bank voice of the detected gender (fallback: any unused bank voice)."""
            pool = bank_voice_labels(g) if g else []
            pool = pool or bank_voice_labels(None)
            if not pool:
                return None
            used = set(d_state["voices"].values())
            for v in pool:
                if v not in used:
                    return v
            return pool[len(d_state["voices"]) % len(pool)]

        if not live_clone and (self.cfg.get("gender_match") or self.cfg.get("speaker_voices")):
            _ensure_gender()
        if self.cfg.get("speaker_voices"):
            _ensure_tracker()
        def _reset_live_voices(note=""):
            nonlocal last_live_ref, last_live_sid
            live_book.profiles.clear()
            last_live_ref = None
            last_live_sid = None
            d_state["voices"].clear()
            tr = d_state.get("tracker")
            if tr is not None:
                try:
                    tr.reset()
                except Exception:
                    pass
            try:
                self._ramp_reset_ev.set()
            except Exception:
                pass
            if note:
                self.log(f"realtime clone: voices reset{note} — rebuilding live profiles")
            else:
                self.log("realtime clone: voices cleared — rebuilding live profiles")

        if live_clone:
            self.log("realtime clone: live voice from captured speech"
                     + (" per speaker (diarization)" if self.cfg.get("speaker_voices") else ""))
        t_last_clear = time.monotonic()
        prev_scene_perf = False
        while not self.stop_ev.is_set():
            try:
                self._speech_pending_ev.clear()
                if pending is not None:
                    self._speech_pending_ev.set()
            except Exception:
                pass
            try:
                if self.scene_router_enabled():
                    perf_now = self.scene_music_performance()
                    if prev_scene_perf and not perf_now:
                        text_guards.clear_gap()
                        self.log("music scene left performance — speech overlap guard reset")
                    prev_scene_perf = perf_now
                else:
                    prev_scene_perf = False
            except Exception:
                prev_scene_perf = False
            do_clear = False
            clear_note = ""
            if self._clear_voices_ev.is_set():
                self._clear_voices_ev.clear()
                do_clear = True
                auto_reset_pending = False
                t_last_clear = time.monotonic()
            if self._base_label in REALTIME_CLONE_SINGLE_LABELS and self.cfg.get("auto_reset_voices"):
                auto_secs = live_auto_reset_seconds(self.cfg)
                graceful = bool(self.cfg.get("auto_reset_graceful", True)) and bool(self.cfg.get("speaker_voices"))
                if auto_reset_pending and not graceful:
                    do_clear = True
                    clear_note = f" (auto-reset every {auto_secs:g}s)"
                    auto_reset_pending = False
                    t_last_clear = time.monotonic()
                elif not auto_reset_pending and live_auto_reset_due(self.cfg, t_last_clear, time.monotonic()):
                    if graceful:
                        auto_reset_pending = True
                        t_last_clear = time.monotonic()
                        self.log("realtime clone: auto-reset pending — waiting for a speaker change")
                    else:
                        do_clear = True
                        clear_note = f" (auto-reset every {auto_secs:g}s)"
                        t_last_clear = time.monotonic()
            else:
                auto_reset_pending = False
                t_last_clear = time.monotonic()      # clock starts when enabled/live
            if do_clear and live_clone:
                _reset_live_voices(clear_note)
            try:
                item = self.chunks_q.get(timeout=0.25)
                is_idle = False
            except queue.Empty:
                item = None
                is_idle = True
            if is_idle and pending is None:
                continue
            if (not is_idle) and item is None:
                break
            if item is _GAP:
                pending = None           # stale chunks were dropped: never splice non-contiguous audio
                pending_meta = None
                text_guards.clear_gap()  # clears overlap + recent emitted (B7 duplicate memory kept)
                continue
            seg_is_max_cut = False
            seg_meta = None
            if isinstance(item, tuple) and len(item) >= 2:
                seg = item[0]
                seg_is_max_cut = item[1]
                if len(item) >= 3 and isinstance(item[2], dict):
                    seg_meta = item[2]
            else:
                seg = item
            if not is_idle:
                try:
                    live_maxseg = float(self.cfg.get("maxseg", 9.0) or 9.0)
                    seg_is_max_cut = bool(seg_is_max_cut) or (len(seg) / 16000.0) >= (live_maxseg - 0.001)
                except Exception:
                    seg_is_max_cut = False
            now = time.time()
            if not is_idle:
                pending = seg if pending is None else np.concatenate([pending, seg])
                pending_meta = merge_segment_meta(pending_meta, seg_meta)
                pending_t = now
            dur = len(pending) / 16000.0
            flush = (((not is_idle) and dur >= MERGE_MIN) or dur >= HOLD_CAP
                     or (is_idle and (now - pending_t) >= IDLE_FLUSH))
            if not flush:
                continue
            try:
                self._speech_pending_ev.set()
            except Exception:
                pass
            audio = pending
            pending = None
            seg_meta = pending_meta
            pending_meta = None
            base_audio = audio
            with self._overlap_cfg_lock:
                ov_ver = self._overlap_cfg_version
                if ov_ver != overlap_cfg_version:
                    overlap_cfg_version = ov_ver
                    text_guards.resize_overlap(int(round(effective_overlap_seconds(self.cfg) * 16000)))
            overlap_s = 0.0
            overlap_tail, overlap_prev_text = text_guards.take_overlap()
            if overlap_tail is not None and len(overlap_tail):
                audio = np.concatenate([overlap_tail, audio])
                overlap_s = len(overlap_tail) / 16000.0
            dur = len(audio) / 16000.0
            # Exact-segment FireRed speech overlap for the B8 source-label speech veto:
            # prefer the guide timeline over [segment start, end] (including overlap tail),
            # else the merged chunk metadata fraction, else legacy recent-window fallback.
            seg_speech_frac = None
            try:
                if seg_meta and seg_meta.get("start_sample") is not None and seg_meta.get("end_sample") is not None:
                    s0 = int(seg_meta["start_sample"]) - (len(overlap_tail) if overlap_tail is not None else 0)
                    s1 = int(seg_meta["end_sample"])
                    guide = getattr(self, "_speech_guide", None)
                    if guide is not None:
                        st = guide.stats(s0, s1)
                        if int(st.get("frames") or 0) > 0:
                            seg_speech_frac = float(st.get("speech_frac") or 0.0)
                            seg_meta = dict(seg_meta)
                            seg_meta.update(st)
                    if seg_speech_frac is None and seg_meta.get("speech_frac") is not None:
                        seg_speech_frac = float(seg_meta.get("speech_frac"))
            except Exception:
                seg_speech_frac = None
            t1 = time.time()
            with self._target_lock:                 # target/route may be switched live -> read per chunk
                target_code = self._target_code
                target_name = self._target_name
                mt_ready = self._mt_ready
                use_mt = target_uses_mt(target_code, {"english_via_mt": self._english_via_mt})
            whisper_task = "transcribe" if use_mt else "translate"
            if use_mt and not mt_ready.is_set():
                self.log("waiting for the translator server…")
                if not mt_ready.wait(45.0) or self.stop_ev.is_set():
                    if not self.stop_ev.is_set():
                        self.log("translator server not ready — chunk skipped")
                    continue
            use_language, _lock_now = lang_state.prepare_chunk(
                wm, audio, dur,
                lang_lock_cfg=bool(self.cfg.get("lang_lock", True)) and not same_lang_bypass_enabled(self.cfg),
                log=self.log,
                bypass=bool(self._mt_bypass_ev.is_set() and self.cfg.get("mt_same_lang_bypass")))
            offer_info = lang_state.callback(log=self.log)
            try:
                tr = transcribe_with_policy(
                    wm, audio, task=whisper_task, language=use_language,
                    model_name=cfg.get("model"), policy=whisper_policy,
                    log=self.log, on_first_info=offer_info, base_audio=base_audio)
                text = tr.text
            except Exception as e:
                self.log(f"whisper error: {e}")
                continue
            t2 = time.time()
            # Same-language bypass is evaluated only after language detection/transcription (so it
            # switches when the active source language changes) and stays latched until it changes.
            # Compare against the live engine event (not a worker-local flag) so an off/on toggle
            # between chunks re-arms the passthrough immediately on the next chunk.
            bypass_now = bool(should_bypass_mt(lang_state.lang_arg, target_code, self.cfg))
            bypass_was = bool(self._mt_bypass_ev.is_set())
            if bypass_now != bypass_was:
                text_guards.clear_gap()          # stale overlap from the other language is not reused
                if bypass_now:
                    self._mt_bypass_ev.set()
                    self._apply_bypass_audio_route(self.audio_bypass_active())
                    self.log(f"same-language bypass: source {str(lang_state.lang_arg or '').upper()} "
                             f"matches target {target_code.upper()} — streaming selected app audio only; "
                             "TTS and Demucs muted")
                else:
                    self._mt_bypass_ev.clear()
                    self._apply_bypass_audio_route(self.audio_bypass_active())
                    if use_mt:
                        self.log(f"translator active: source {str(lang_state.lang_arg or '').upper()} → "
                                 f"target {target_code.upper()} ({target_name}) — original muted")
                    else:
                        self.log("translator bypass ended: direct Whisper translate route")
            # A credit/music/CTA label during detected speech can be a Whisper hallucination over a
            # speech+music chunk (e.g. credit while gate speech ~100%). Veto the whole-chunk label
            # skip by retrying without VAD in case the speech was clipped out by VAD filtering.
            if text and source_label_kind(text) and self._segment_has_speech(seg_meta, seg_speech_frac):
                try:
                    from dataclasses import replace as _dc_replace
                    alt_policy = _dc_replace(whisper_policy, vad_filter=False, retry_vad_filter=False,
                                             min_speech_s=0.0, source_label_guard=False,
                                             retry_enabled=False, emit_guard_logs=False)
                    alt = transcribe_with_policy(
                        wm, audio, task=whisper_task, language=use_language,
                        model_name=cfg.get("model"), policy=alt_policy, log=None,
                        on_first_info=None, base_audio=base_audio)
                    alt_text = (alt.text or "").strip()
                    if alt_text and not source_label_kind(alt_text):
                        self.log("source label during detected speech — no-VAD retry recovered speech | "
                                 f"{alt_text[:80]}")
                        text = alt_text
                    else:
                        self.log("source label during detected speech — no-VAD retry gave no alternative speech")
                except Exception as e:
                    self.log(f"source-label speech retry failed: {_short_err(e)}")
            # Shared TextGuardState (same code path as offline sequence replay). Guards run on
            # source text (Arabic when transcribe -> Hy-MT3 is active). Only max-cut chunks that
            # survive guards seed overlap; emitted history updates after TTS output is queued.
            text_guards.collapse_enabled = bool(self.cfg.get("collapse_repeats", True))
            gd = text_guards.evaluate(text, combined_audio=audio, seg_is_max_cut=seg_is_max_cut,
                                      now=time.time(), dur_s=dur)
            for line in gd.logs:
                self.log(line)
            if gd.status != "accepted":
                self._incident_event("chunk_skip", status=str(gd.status), dur_s=round(dur, 2),
                                     speech_frac=round(seg_speech_frac, 3) if seg_speech_frac is not None else None)
                if (self._should_reset_ramp_on_skip()
                        and (tr.skipped_low_speech or gd.status in ("empty", "non_speech_label"))):
                    try:
                        self._ramp_reset_ev.set()   # Post Silence: restart short-chunk ramp after no-speech skip
                    except Exception:
                        pass
                continue
            text = gd.text
            norm = gd.norm
            if bypass_now:
                # Whisper already transcribes for language detection; show it while bypassed
                # (no TTS/voice clone, no MT).
                self.log(f"bypass transcript | {text}")
                continue
            if self.scene_suppresses_tts():
                self.log(f"music performance — spoken dub suppressed | {text[:80]}")
                self._incident_event("tts_suppressed_scene", reason="music_performance",
                                     dur_s=round(dur, 2))
                text_guards.clear_gap()
                continue
            spoken = text
            mt_t = 0.0
            if use_mt and not bypass_now:
                # source transcript (all targets by default incl. English) -> Hy-MT3 translates it
                t_mt = time.time()
                try:
                    spoken = mt_translate(text, target_name)
                except Exception as e:
                    if not self.stop_ev.is_set():      # stopping/restarted engine: translator server may already be gone
                        self.log(f"translator error: {e}")
                    continue
                if not spoken:
                    continue
                mt_t = time.time() - t_mt
            if self.scene_suppresses_tts():
                self.log(f"music performance — spoken dub suppressed | {spoken[:80]}")
                self._incident_event("tts_suppressed_scene", reason="music_performance_mt",
                                     dur_s=round(dur, 2))
                text_guards.clear_gap()
                continue
            # ---- optional voice choice: speaker diarization (per speaker) / gender matching / realtime clone ----
            use_diar = bool(self.cfg.get("speaker_voices"))
            use_gender = bool(self.cfg.get("gender_match"))
            voice_label = None            # None -> the engine's start-up voice payload
            spk_part = ""
            live_ref = None
            if live_clone:
                use_gender = False        # the live clone already follows the actual speaker
                update_live = True
                live_key = ("spk", 0) if use_diar else ("one", 0)
                seg_for_ref = audio
                spk_part = " → live voice"
                try:
                    if use_diar:
                        tr = _ensure_tracker()
                        res = tr.assign(audio) if tr is not None else None
                        if res is not None and res.get("known"):
                            trigger, _sid0 = live_graceful_reset_trigger(
                                auto_reset_pending, res, last_live_sid)
                            if trigger:
                                _reset_live_voices(" (auto-reset graceful, speaker change)")
                                auto_reset_pending = False
                                t_last_clear = time.monotonic()
                                res = tr.assign(audio) if tr is not None else None
                            if res is not None and res.get("known"):
                                sid = int(res.get("speaker", 0))
                                last_live_sid = sid
                                live_key = ("spk", sid)
                                parts = []
                                for turn in (res.get("turns") or []):
                                    try:
                                        if int(turn.get("speaker", -1)) != sid:
                                            continue
                                        a0 = max(0, int(float(turn["start"]) * 16000))
                                        a1 = min(audio.size, int(float(turn["end"]) * 16000))
                                        if a1 > a0:
                                            parts.append(audio[a0:a1])
                                    except Exception:
                                        pass
                                if parts:
                                    seg_for_ref = np.concatenate(parts)
                                spk_part = f" → live spk {sid + 1}"
                            else:
                                update_live = False
                                spk_part = (" → live (last voice)" if last_live_ref is not None
                                            else " → live voice")
                        else:
                            # uncertain/unavailable diarization: never feed a speaker profile
                            update_live = False
                            spk_part = (" → live (last voice)" if last_live_ref is not None
                                        else " → live voice")
                except Exception as e:
                    # a bad chunk in the optional voice assistants must never kill the dubbing worker
                    update_live = False
                    spk_part = " → live (last voice)" if last_live_ref is not None else ""
                    self.log(f"realtime clone error (using the last voice for this chunk): {_short_err(e)}")
                if update_live:
                    if self._base_label == REALTIME_CLONE_LABEL:
                        b64, sec = live_book.one_shot(seg_for_ref)   # unlimited: fresh clone every chunk
                    else:
                        b64 = live_book.add(live_key, seg_for_ref)   # 1 live speaker: locked ~8 s profile(s)
                        sec = live_book.seconds(live_key)
                    if b64:
                        live_ref = (b64, "")
                        last_live_ref = live_ref
                        spk_part = (f" → live spk {live_key[1] + 1} ({sec:.1f}s)"
                                    if live_key[0] == "spk" else f" → live voice ({sec:.1f}s)")
                if live_ref is None and last_live_ref is not None:
                    live_ref = last_live_ref
                    spk_part = " → live (last voice)"
            elif use_diar or use_gender:
                try:
                    res = None
                    if use_diar:
                        tr = _ensure_tracker()
                        if tr is not None:
                            res = tr.assign(audio)
                    if res is not None and res.get("known"):
                        sid = res["speaker"]
                        voices = d_state["voices"]
                        if sid in voices:
                            voice_label = voices[sid]
                            spk_part = f" → spk {sid + 1}"
                        else:
                            g = None
                            clf = _ensure_gender()
                            if clf is not None:
                                g_c, p_f = clf.classify(res.get("anchor") if res.get("anchor") is not None else audio)
                                if g_c is not None and (p_f >= 0.65 or p_f <= 0.35):
                                    g = g_c
                            v = _new_speaker_voice(g)
                            if v:
                                voices[sid] = v
                                voice_label = v
                                spk_part = f" → spk {sid + 1}"
                                self.log(f"speaker {sid + 1} detected" + (f" ({g})" if g else "") +
                                         f" → voice {v}")
                    elif use_gender and (not use_diar or res is None):
                        clf = _ensure_gender()
                        if clf is not None:
                            g_c, p_f = clf.classify(audio)
                            if g_c is not None and (p_f >= 0.65 or p_f <= 0.35):
                                g = g_c
                                if g != g_state["last"]:
                                    g_state["last"] = g
                                    v = _gender_voice(g)
                                    if v and v != g_state["voice"]:
                                        g_state["voice"] = v
                                        self.log(f"speaker gender: {g} (p_female {p_f:.2f}) → voice {v}")
                            if g_state["voice"]:
                                voice_label = g_state["voice"]
                except Exception as e:
                    # a bad chunk in the optional voice assistants must never kill the dubbing worker
                    voice_label = None
                    spk_part = ""
                    self.log(f"voice mode error (using the default voice for this chunk): {_short_err(e)}")
            if live_ref is not None:
                ref_b64, ref_text = live_ref
            else:
                ref_b64, ref_text = self.voice_payload(voice_label)
            t2b = time.time()
            body = {"input": spoken, "lang": target_code}
            if ref_b64:
                body["speaker_ref_b64"] = ref_b64
                if ref_text:
                    body["speaker_ref_text"] = ref_text
            r = None
            for attempt in range(2):
                try:
                    r = _http().post(TTS_URL + "/tts", json=body, timeout=180, headers=AUTH_HEADERS)
                    break
                except Exception as e:
                    if attempt == 0 and not self.stop_ev.is_set():
                        # the app watchdog restarts the TTS server; wait for it, then retry once
                        self.log(f"TTS error: {e} — waiting for the TTS server to come back…")
                        deadline = time.time() + 30.0
                        while time.time() < deadline and not self.stop_ev.is_set() and not tts_healthy(1.0):
                            time.sleep(0.5)
                        if self.stop_ev.is_set():
                            break
                    else:
                        if not self.stop_ev.is_set():
                            self.log(f"TTS error: {e}")
                        r = None
                        break
            if r is None or self.stop_ev.is_set():
                continue
            if r.status_code != 200:
                self.log(f"TTS HTTP {r.status_code}: {r.text[:160]}")
                continue
            t3 = time.time()
            try:
                au = wav_bytes_to_float(r.content, self.out_sr)
            except Exception as e:
                self.log(f"TTS decode error: {e}")
                continue
            level_note = ""
            gain_db = 0.0
            src_db = None
            tts_db = None
            try:
                from audio_level import active_rms, tts_level_gain
                if bool(cfg.get("tts_level_match", True)):
                    gain, src_r, tts_r = tts_level_gain(au, audio, self.out_sr, 16000)
                    peak = float(np.max(np.abs(au))) if au.size else 0.0
                    if peak > 0.0 and peak * gain > 0.98:
                        gain = 0.98 / peak
                    if abs(gain - 1.0) > 0.02:
                        au = (au * np.float32(gain)).astype(np.float32)
                    gain_db = 20.0 * math.log10(max(gain, 1e-6))
                    src_db = 20.0 * math.log10(max(src_r, 1e-6))
                tts_r_after = active_rms(au, self.out_sr) if au.size else 0.0
                tts_db = 20.0 * math.log10(max(tts_r_after, 1e-6))
                parts = [f"level {gain_db:+.1f} dB"]
                if src_db is not None:
                    parts.append(f"src {src_db:.0f} dBFS")
                parts.append(f"tts {tts_db:.0f} dBFS")
                level_note = " · " + ", ".join(parts)
            except Exception:
                level_note = ""
            if self.stop_ev.is_set():
                break                    # stopped while TTS was generating: never enqueue after Stop
            if self.scene_suppresses_tts():
                self.log(f"music performance — spoken dub suppressed | {spoken[:80]}")
                self._incident_event("tts_suppressed_scene", reason="music_performance_tts",
                                     dur_s=round(dur, 2))
                text_guards.clear_gap()
                continue
            cue_meta = {
                "scene": self.scene_state() if self.scene_router_enabled() else "",
                "performance": bool(self.scene_suppresses_tts()),
                "enqueued_mono": time.monotonic(),
            }
            self.audio_q.put((au, spoken, cue_meta))
            text_guards.note_emitted(norm)
            self._incident_event("tts_queued", dur_s=round(dur, 2), gain_db=round(gain_db, 1),
                                 src_dbfs=round(src_db, 1) if src_db is not None else None,
                                 tts_dbfs=round(tts_db, 1) if tts_db is not None else None)
            mt_part = f" → mt {mt_t:.1f}s" if use_mt else ""
            self.log(f"in {dur:.1f}s → text {t2 - t1:.1f}s{mt_part}{spk_part} → tts {t3 - t2b:.1f}s{level_note} | {spoken}")

    # ---- background layer: keep the music/noise bed (voices removed) under the dub (App mode) ----
    def _bed_active(self) -> bool:
        """Background bed playback is on only with the checkbox on, App (mute) mode, and no
        same-language translator bypass or music-gate passthrough. Demucs keeps processing during
        bypass so it can resume immediately; the bed player mutes/ignores segments while bypass is active."""
        try:
            if self.audio_bypass_active() or self.harmochrono_bed_active():
                return False
            return bool(self.cfg.get("keep_background")) and (self._target or {}).get("mode") == "app"
        except Exception:
            return False

    def _bg_feed(self, x16):
        """Capture tap: feed continuous 16 kHz mono samples to the background worker (no-op when inactive)."""
        try:
            if not self.cfg.get("keep_background"):
                return
            if (self._target or {}).get("mode") != "app":
                return
            x = np.asarray(x16, dtype=np.float32)
            with self._bg_lock:
                self._bg_in = np.concatenate([self._bg_in, x]) if len(self._bg_in) else x.copy()
                self._bg_captured_total += len(x)
                cap = 4 * 124800             # at most ~31 s backlog (4 × 7.8 s windows)
                if len(self._bg_in) > cap:
                    self._bg_in = self._bg_in[-cap:]
        except Exception:
            pass

    def _drain_bed_q(self):
        try:
            while True:
                item = self.bed_q.get_nowait()
                if item is None:
                    self.bed_q.put(None)
                    break
        except Exception:
            pass

    def _bed_worker(self):
        """Demucs (vocals specialist, ONNX CPU) on the continuous capture stream -> bed segments in bed_q.

        Streaming OLA (7.8 s windows, 5.85 s hop): first bed segment after 7.8 s of captured audio + one
        model run (~1.4 s), then one 5.85 s segment per 5.85 s of audio. Live-switchable via cfg.
        """
        sep = None
        sep_want = None
        streamer = None
        active_prev = False
        warned_mode = False
        logged_missing = False
        emit_idx = 0
        try:
            from background_sep import HOP_16K as _BED_HOP
        except Exception:
            _BED_HOP = 93600
        while not self.stop_ev.is_set():
            bg_on = bool(self.cfg.get("keep_background")) and not bool(self.cfg.get("harmochrono_bed"))
            in_app = (self._target or {}).get("mode") == "app"
            active = bg_on and in_app
            if not active:
                self._bg_ready_ev.clear()
                if active_prev:
                    active_prev = False
                    self._drain_bed_q()
                with self._bg_lock:
                    if len(self._bg_in):
                        self._bg_in = np.zeros(0, dtype=np.float32)
                if streamer is not None:
                    streamer.reset()
                if bg_on and not in_app:
                    if not warned_mode:
                        self.log("background layer: needs App (Mute and Dub Over) mode — inactive in system loopback")
                        warned_mode = True
                else:
                    warned_mode = False
                self.stop_ev.wait(0.1)
                continue
            warned_mode = False
            want_dev = normalize_background_device(self.cfg.get("keep_background_device"))
            if sep is not None and sep_want is not None and want_dev != sep_want:
                # Device toggled live (Setup / Models): rebuild separator on the requested device.
                self.log(f"background separator: switching device to {want_dev} — reloading (bed restarts after ~9–15 s)")
                self._bg_ready_ev.clear()
                self._drain_bed_q()
                sep = None
                sep_want = None
                streamer = None
                logged_missing = False
            if sep is None:
                self._bg_ready_ev.clear()
                if not _file_ok(DEMUCS_MODEL, DEMUCS_MODEL_SIZE):
                    if not logged_missing:
                        self.log("background separator model missing — click 'Setup / Models…' (background layer off)")
                        logged_missing = True
                    self.stop_ev.wait(0.5)
                    continue
                try:
                    import background_sep
                    t0 = time.time()
                    sep = background_sep.BackgroundSeparator(str(DEMUCS_MODEL), threads=8, device=want_dev)
                    sep_want = want_dev
                    streamer = background_sep.BedStreamer(sep)
                    emit_idx = 0
                    with self._bg_lock:
                        self._bg_in = np.zeros(0, dtype=np.float32)
                        self._bg_stream_base = self._bg_captured_total
                    logged_missing = False
                    self._bg_ready_ev.set()
                    self.log(f"background separator ready (demucs vocals, {sep.device}) in {time.time() - t0:.1f}s")
                except Exception as e:
                    self._bg_ready_ev.clear()
                    self.log(f"background separator unavailable: {_short_err(e)}")
                    sep = None
                    sep_want = None
                    self.stop_ev.wait(3.0)
                    continue
            if not active_prev:
                active_prev = True
                streamer.reset()
                emit_idx = 0
                with self._bg_lock:
                    self._bg_in = np.zeros(0, dtype=np.float32)
                    self._bg_stream_base = self._bg_captured_total
            with self._bg_lock:
                new = self._bg_in
                if len(new):
                    self._bg_in = np.zeros(0, dtype=np.float32)
            if len(new) == 0:
                self.stop_ev.wait(0.03)
                continue
            try:
                segs = streamer.feed(new)
            except Exception as e:
                if not self.stop_ev.is_set():
                    self.log(f"background separator error: {_short_err(e)}")
                streamer.reset()
                emit_idx = 0
                with self._bg_lock:
                    self._bg_stream_base = max(0, self._bg_captured_total - len(self._bg_in))
                self.stop_ev.wait(0.2)
                continue
            dropped = 0
            base = self._bg_stream_base
            for s in segs:
                try:
                    while self.bed_q.qsize() > 2:
                        self.bed_q.get_nowait()
                        dropped += 1
                except Exception:
                    pass
                src_start = base + emit_idx * _BED_HOP
                src_end = src_start + _BED_HOP
                emit_idx += 1
                # tuple: (bed samples at 16 kHz, source start sample, source end sample)
                self.bed_q.put((s, src_start, src_end))
            if dropped:
                self.log(f"background layer slower than realtime: dropped {dropped} stale bed segment(s)")

    @staticmethod
    def _bed_segment_fresh(item, fresh_after):
        """Return bed samples from a queue item, trimmed to fresh_after (16 kHz capture samples).

        fresh_after marks the capture position when bypass/music mode ended. Segments whose
        source range ends before it are stale (delayed Demucs audio from before the handoff) and
        return None; a segment crossing the mark is trimmed to start exactly at fresh_after.
        """
        if isinstance(item, tuple) and len(item) == 3:
            bed, src_start, src_end = item
        else:
            bed, src_start, src_end = item, None, None
        if fresh_after is None or src_start is None:
            return bed
        if src_end <= fresh_after:
            return None
        if src_start < fresh_after:
            skip = int(fresh_after - src_start)
            if skip >= len(bed):
                return None
            return bed[skip:]
        return bed

    def _bed_player(self):
        if not IS_WIN:
            self._bed_player_linux()
            return
        p = self._pa
        out = None
        sr, ch = 48000, 1
        prev_err, last_err_t = None, 0.0
        active_prev = False
        fresh_after = None
        bed_fade = None
        try:
            while not self.stop_ev.is_set():
                try:
                    item = self.bed_q.get(timeout=0.2)
                except queue.Empty:
                    if not self._bed_active():
                        active_prev = False
                        fresh_after = None
                        bed_fade = None
                    continue
                if item is None:
                    break
                if not self._bed_active():
                    active_prev = False
                    fresh_after = None
                    bed_fade = None
                    continue
                if not active_prev:
                    active_prev = True
                    with self._bg_lock:
                        fresh_after = int(self._bg_captured_total)
                    bed_fade = None
                bed = self._bed_segment_fresh(item, fresh_after)
                if bed is None:
                    continue
                fresh_after = None
                if self.music_handoff_active():
                    self._finish_music_handoff("fresh Demucs bed ready — crossfading 1.5 s from original layer")
                try:
                    if out is None:
                        dev = self._output_device_info(p, self.cfg.get("output"))
                        if dev is None:
                            raise RuntimeError("no output device found")
                        sr = int(dev["defaultSampleRate"])
                        ch = max(1, min(2, int(dev.get("maxOutputChannels") or 2)))
                        out = p.open(format=pa.paFloat32, channels=ch, rate=sr, output=True,
                                     output_device_index=dev["index"], frames_per_buffer=AUDIO_OUTPUT_BUFFER_FRAMES)
                        self._win_bed_out = out
                    if bed_fade is None:
                        bed_fade = ExponentialGainRamp(1.5)
                        bed_fade.ramp_to(1.0, sr)
                    try:
                        y = resample_poly(bed.astype(np.float32), sr, 16000).astype(np.float32)
                    except Exception:
                        y = np.asarray(bed, dtype=np.float32)
                    st = np.repeat(y[:, None], ch, axis=1).astype(np.float32)
                    step = max(1, int(sr * 0.1))          # 0.1 s blocks -> live toggle-off reacts quickly
                    pos = 0
                    while pos < len(st) and not self.stop_ev.is_set() and self._bed_active():
                        blk = st[pos:pos + step]
                        if bed_fade is not None:
                            fb = bed_fade.apply(blk)
                            blk = fb if fb is not None else np.zeros_like(blk)
                        bvol = self.bed_volume
                        if bvol < 0.999:
                            blk = blk * bvol
                        out.write(blk.tobytes())
                        pos += step
                    if not self._bed_active():
                        active_prev = False
                        fresh_after = None
                        bed_fade = None
                except Exception as e:
                    # a failed open / write must not kill the bed thread for the whole session
                    if self.stop_ev.is_set():
                        break
                    now = time.time()
                    if str(e) != prev_err or now - last_err_t > 5.0:
                        self.log(f"background playback error: {e} — retrying")
                        prev_err, last_err_t = str(e), now
                    if out is not None:
                        try:
                            out.abort_stream()
                        except Exception:
                            pass
                        try:
                            out.close()
                        except Exception:
                            pass
                    out = None
                    self._win_bed_out = None
                    self.stop_ev.wait(1.0)
        finally:
            self._win_bed_out = None
            if out is not None:
                try:
                    out.stop_stream()
                except Exception:
                    pass
                try:
                    out.close()
                except Exception:
                    pass

    def _bed_player_linux(self):
        import pulse
        proc = None
        prev_err, last_err_t = None, 0.0
        active_prev = False
        fresh_after = None
        try:
            sr = 48000
            while not self.stop_ev.is_set():
                try:
                    item = self.bed_q.get(timeout=0.2)
                except queue.Empty:
                    if not self._bed_active():
                        active_prev = False
                        fresh_after = None
                    continue
                if item is None:
                    break
                if not self._bed_active():
                    active_prev = False
                    fresh_after = None
                    continue
                if not active_prev:
                    active_prev = True
                    with self._bg_lock:
                        fresh_after = int(self._bg_captured_total)
                bed = self._bed_segment_fresh(item, fresh_after)
                if bed is None:
                    continue
                fresh_after = None
                if self.music_handoff_active():
                    self._finish_music_handoff("fresh Demucs bed ready — crossfading to bed")
                try:
                    if proc is None:
                        sinks = pulse.list_sinks()
                        want = (self.cfg.get("output") or "").strip()
                        s = next((x for x in sinks if want in (x["description"], x["name"])), None) if want else None
                        if s is None:
                            ds = pulse.default_sink()
                            s = next((x for x in sinks if x["name"] == ds), sinks[0] if sinks else None)
                        if s is None:
                            raise RuntimeError("no output device found")
                        proc = pulse.start_playback(s["name"], sr, 1, name="OpenDub background")
                        self._linux_bed_proc = proc
                    try:
                        y = resample_poly(bed.astype(np.float32), sr, 16000).astype(np.float32)
                    except Exception:
                        y = np.asarray(bed, dtype=np.float32)
                    step = sr // 10
                    t_next = time.time()
                    for k in range(0, len(y), step):
                        if self.stop_ev.is_set() or not self._bed_active():
                            break
                        blk = y[k:k + step]
                        pcm = (np.clip(blk * self.bed_volume, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
                        proc.stdin.write(pcm)
                        proc.stdin.flush()
                        t_next += len(blk) / float(sr)
                        delay = t_next - time.time()
                        if delay > 0:
                            time.sleep(min(delay, 0.25))
                        elif delay < -0.5:
                            t_next = time.time()
                except Exception as e:
                    # broken pacat pipe / sink hiccup: restart the bed player on the next segment
                    if self.stop_ev.is_set():
                        break
                    now = time.time()
                    if str(e) != prev_err or now - last_err_t > 5.0:
                        self.log(f"background playback error: {e} — retrying")
                        prev_err, last_err_t = str(e), now
                    if proc is not None:
                        try:
                            proc.stdin.close()
                        except Exception:
                            pass
                        try:
                            proc.terminate()
                        except Exception:
                            pass
                    proc = None
                    self._linux_bed_proc = None
                    self.stop_ev.wait(1.0)
        finally:
            self._linux_bed_proc = None
            if proc is not None:
                try:
                    proc.stdin.close()
                except Exception:
                    pass
                try:
                    proc.terminate()
                except Exception:
                    pass

    # ---- playback ----
    def _output_device_info(self, p, want):
        """Pick a WASAPI render device by friendly name (fallback: any device with 'Speakers').
        Accepts mono outputs too (>= 1 channel)."""
        wasapi = p.get_host_api_info_by_type(pa.paWASAPI)["index"]
        want = (want or "").strip()
        if want:
            for i in range(p.get_device_count()):
                d = p.get_device_info_by_index(i)
                if (d.get("hostApi") == wasapi and d.get("maxOutputChannels", 0) >= 1
                        and not d.get("isLoopbackDevice", False) and d["name"] == want):
                    return d
        for i in range(p.get_device_count()):
            d = p.get_device_info_by_index(i)
            if (d.get("hostApi") == wasapi and d.get("maxOutputChannels", 0) >= 1
                    and not d.get("isLoopbackDevice", False) and "Speakers" in d["name"]):
                return d
        return None

    def _player(self):
        if not IS_WIN:
            self._player_linux()
            return
        p = self._pa
        out = None
        try:
            dev = self._output_device_info(p, self.cfg.get("output"))
            if dev is None:
                raise RuntimeError("no output device found")
            self.out_sr = int(dev["defaultSampleRate"])
            self._out_ch = max(1, min(2, int(dev.get("maxOutputChannels") or 2)))
            self.log(f"playback: {dev['name']} ({self.out_sr} Hz)")
            out = p.open(format=pa.paFloat32, channels=self._out_ch, rate=self.out_sr, output=True,
                         output_device_index=dev["index"], frames_per_buffer=AUDIO_OUTPUT_BUFFER_FRAMES)
            self._win_out = out
            while not self.stop_ev.is_set():
                found, item, dropped, max_age = take_live_cue(
                    self.audio_q, max_age_s=float(self.cfg.get("tts_live_catchup_max_age_s", 20.0)),
                    enabled=bool(self.cfg.get("tts_live_catchup", True)), timeout=0.04)
                if dropped:
                    self.log(f"dropped {dropped} stale TTS cue(s) — catching up to live (oldest {max_age:.1f}s old)")
                    self._incident_event("tts_catchup_drop", dropped=int(dropped), max_age_s=round(max_age, 1))
                if not found:
                    if self.recorder is not None and self.cfg.get("record_mode") != "hear":
                        self.recorder.tick()
                    continue
                if item is None:
                    break
                # Bypass mutes the dub in place (keeps cue position/timeline). If Bypass is turned
                # off before the cue ends, playback resumes exactly where it would have been.
                cue_meta = {}
                if isinstance(item, tuple) and len(item) >= 2:
                    au, text = item[0], item[1]
                    if len(item) >= 3 and isinstance(item[2], dict):
                        cue_meta = item[2]
                else:
                    au, text = item, ""
                if self.scene_suppresses_tts() or bool(cue_meta.get("performance")):
                    self.log(f"music performance — queued TTS skipped | {str(text)[:60]}")
                    continue
                sp = float(getattr(self, "speed", 1.0))
                if abs(sp - 1.0) > 1e-6:
                    try:
                        au = pitch_preserve_speed(au, sp, int(self.out_sr))
                    except Exception as e:
                        self.log(f"playback speed error: {_short_err(e)}")
                self.playing.set()
                if self.recorder is not None:
                    self.recorder.cue_begin(text)
                try:
                    st = np.repeat(au[:, None], self._out_ch, axis=1).astype(np.float32)
                    pos = 0
                    faded_perf = False
                    while pos < len(st) and not self.stop_ev.is_set():
                        if not faded_perf and self.scene_suppresses_tts():
                            remaining = st[pos:]
                            fade_n = min(len(remaining), max(1, int(round(0.22 * self.out_sr))))
                            ramp = np.linspace(1.0, 0.0, fade_n, dtype=np.float32)[:, None]
                            st = np.concatenate(
                                [st[:pos], (remaining[:fade_n] * ramp).astype(np.float32)], axis=0)
                            faded_perf = True
                            self.log(f"music performance — fading current TTS out | {str(text)[:60]}")
                        blk = st[pos:pos + 2048]
                        if self.raw_bypass_active() or self.mt_bypass_active():
                            blk = np.zeros_like(blk)     # muted, still paced through the device
                        else:
                            vol = self.volume
                            if vol < 0.999:
                                blk = blk * vol
                            if self.recorder is not None and self.cfg.get("record_mode") != "hear":
                                self.recorder.feed(blk[:, 0], self.out_sr)
                        out.write(blk.tobytes())
                        pos += 2048
                    if self.recorder is not None:
                        self.recorder.cue_end()
                    if not self.stop_ev.is_set():
                        # keep the loopback self-capture guard on until PortAudio's buffer has drained
                        try:
                            lat = float(out.get_output_latency())
                        except Exception:
                            lat = 0.0
                        t_end = time.time() + min(1.5, max(0.08, lat + 0.15))
                        while time.time() < t_end and not self.stop_ev.is_set():
                            if self.recorder is not None and self.cfg.get("record_mode") != "hear":
                                self.recorder.tick()
                            time.sleep(0.02)
                finally:
                    if self.recorder is not None:
                        self.recorder.cue_end()
                    self.playing.clear()
        except Exception as e:
            if not self.stop_ev.is_set():
                self.log(f"playback error: {e}")
        finally:
            self._win_out = None
            if out is not None:
                try:
                    out.stop_stream()
                except Exception:
                    pass
                try:
                    out.close()
                except Exception:
                    pass

    def _player_linux(self):
        import pulse
        proc = None
        try:
            self.out_sr = 48000
            sinks = pulse.list_sinks()
            want = (self.cfg.get("output") or "").strip()
            s = None
            if want:
                s = next((x for x in sinks if want in (x["description"], x["name"])), None)
            if s is None:
                ds = pulse.default_sink()
                s = next((x for x in sinks if x["name"] == ds), sinks[0] if sinks else None)
            if s is None:
                raise RuntimeError("no output device found")
            self.out_sink = s["name"]
            self.log(f"playback: {s['description']} ({self.out_sr} Hz)")
            proc = pulse.start_playback(s["name"], self.out_sr, 1, name="OpenDub dub")
            self._linux_player_proc = proc
            while not self.stop_ev.is_set():
                found, item, dropped, max_age = take_live_cue(
                    self.audio_q, max_age_s=float(self.cfg.get("tts_live_catchup_max_age_s", 20.0)),
                    enabled=bool(self.cfg.get("tts_live_catchup", True)), timeout=0.04)
                if dropped:
                    self.log(f"dropped {dropped} stale TTS cue(s) — catching up to live (oldest {max_age:.1f}s old)")
                    self._incident_event("tts_catchup_drop", dropped=int(dropped), max_age_s=round(max_age, 1))
                if not found:
                    if self.recorder is not None and self.cfg.get("record_mode") != "hear":
                        self.recorder.tick()
                    continue
                if item is None:
                    break
                # Bypass mutes the dub in place; the cue keeps its position and resumes when off.
                cue_meta = {}
                if isinstance(item, tuple) and len(item) >= 2:
                    au, text = item[0], item[1]
                    if len(item) >= 3 and isinstance(item[2], dict):
                        cue_meta = item[2]
                else:
                    au, text = item, ""
                if self.scene_suppresses_tts() or bool(cue_meta.get("performance")):
                    self.log(f"music performance — queued TTS skipped | {str(text)[:60]}")
                    continue
                sp = float(getattr(self, "speed", 1.0))
                if abs(sp - 1.0) > 1e-6:
                    try:
                        au = pitch_preserve_speed(au, sp, int(self.out_sr))
                    except Exception as e:
                        self.log(f"playback speed error: {_short_err(e)}")
                self.playing.set()
                if self.recorder is not None:
                    self.recorder.cue_begin(text)
                try:
                    step = max(1, self.out_sr // 5)          # 0.2 s blocks -> live volume changes apply mid-utterance
                    t_next = time.time()
                    faded_perf = False
                    for k in range(0, len(au), step):
                        if self.stop_ev.is_set() or k >= len(au):
                            break
                        if not faded_perf and self.scene_suppresses_tts():
                            fade_n = min(len(au) - k, max(1, int(round(0.22 * self.out_sr))))
                            if fade_n > 0:
                                ramp = np.linspace(1.0, 0.0, fade_n, dtype=np.float32)
                                au = np.concatenate([au[:k], (au[k:k + fade_n] * ramp).astype(np.float32)])
                            step = max(1, self.out_sr // 5)
                            faded_perf = True
                            self.log(f"music performance — fading current TTS out | {str(text)[:60]}")
                        blk = au[k:k + step]
                        if self.raw_bypass_active() or self.mt_bypass_active():
                            blk = np.zeros_like(blk)         # muted, timeline continues
                        else:
                            vol = self.volume
                            if vol < 0.999:
                                blk = blk * vol
                            if self.recorder is not None and self.cfg.get("record_mode") != "hear":
                                self.recorder.feed(blk, self.out_sr)
                        pcm = (np.clip(blk, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
                        proc.stdin.write(pcm)                # blocks only while pacat's pipe is full
                        proc.stdin.flush()
                        t_next += len(blk) / float(self.out_sr)
                        delay = t_next - time.time()
                        while delay > 0 and not self.stop_ev.is_set():
                            if self.recorder is not None and self.cfg.get("record_mode") != "hear":
                                self.recorder.tick()
                            time.sleep(min(delay, 0.05))
                            delay = t_next - time.time()
                        if delay < -0.5:
                            t_next = time.time()             # stalled (server hiccup): resync, don't burst
                    if self.recorder is not None:
                        self.recorder.cue_end()
                except Exception as e:
                    if not self.stop_ev.is_set():
                        self.log(f"playback error: {e}")
                    break
                finally:
                    if self.recorder is not None:
                        self.recorder.cue_end()
                    self.playing.clear()
        except Exception as e:
            if not self.stop_ev.is_set():
                self.log(f"playback error: {e}")
        finally:
            self._linux_player_proc = None
            if proc is not None:
                try:
                    proc.stdin.close()
                except Exception:
                    pass
                try:
                    proc.terminate()
                except Exception:
                    pass

    # ---- capture + VAD ----
    def _capture(self):
        """Capture supervisor: runs the current target and re-targets live when retarget() is called
        (system loopback <-> app mode, other app/device). Whisper/TTS/player threads keep running."""
        while not self.stop_ev.is_set():
            self._retarget_ev.clear()
            tgt = dict(self._target)
            mode = tgt.get("mode") or "loopback"
            # route audio for the target: app mode mutes the original via the silent sink, loopback restores it
            try:
                if IS_WIN:
                    if mode == "app":
                        if not getattr(self, "_sink_switched", False):
                            self._switch_default_to_sink()
                    elif getattr(self, "_sink_switched", False):
                        self._restore_default_device()
                else:
                    if mode == "app":
                        if self.audio_bypass_active():
                            if getattr(self, "_app_sink_state", None):
                                self._linux_restore_app_sink()
                        else:
                            self._linux_prepare_app_sink(tgt.get("pid") or 0)
                    elif getattr(self, "_app_sink_state", None):
                        self._linux_restore_app_sink()
            except Exception as e:
                self.log(f"capture routing error: {e}")
            try:
                if IS_WIN:
                    if mode == "app":
                        self._capture_app(tgt)
                    elif mode == "mic":
                        self._capture_mic(tgt)
                    else:
                        self._capture_loopback(tgt)
                else:
                    if mode == "app":
                        self._capture_pulse_app(tgt)
                    elif mode == "mic":
                        self._capture_pulse_mic(tgt)
                    else:
                        self._capture_pulse_loopback(tgt)
            except Exception as e:
                self.log(f"capture error: {e}")
            if not self.stop_ev.is_set() and not self._retarget_ev.is_set():
                self._retarget_ev.wait(1.0)      # target ended by itself (error / no app): wait, then retry

    def _chunker(self):
        cfg = self.cfg
        ramp = (chunk_ramp_limits(cfg["maxseg"], cfg.get("silence", 2.0))
                if cfg.get("ramp_up", True) else ())
        after_music = bool(cfg.get("ramp_up_after_music", True))
        idle_reset = (CHUNK_RAMP_IDLE_RESET_S
                      if (cfg.get("ramp_up", True) and after_music) else 0.0)
        guide = (getattr(self, "_speech_guide", None)
                 if bool(cfg.get("speech_guided_vad", True)) else None)
        ch = _VadChunker(float(cfg["threshold"]), float(cfg["silence"]), float(cfg["maxseg"]),
                         float(cfg.get("minseg", 0.8)), self.on_rms,
                         emit=self._enqueue_chunk, log=self.log, ramp=ramp,
                         ramp_reset_ev=self._ramp_reset_ev, idle_ramp_reset_s=idle_reset,
                         speech_guide=guide)
        with self._chunk_cfg_lock:
            self._chunk_seen_version = self._chunk_cfg_version
        return ch

    def _enqueue_chunk(self, seg, max_cut=False, meta=None):
        # Bounded queue: when whisper/TTS are slower than realtime (CPU-only, heavy load), drop the
        # oldest waiting chunks so the dub keeps following the live audio instead of lagging minutes behind.
        try:
            dropped = 0
            while self.chunks_q.qsize() > 2:
                self.chunks_q.get_nowait()
                dropped += 1
            if dropped:
                self.log(f"processing slower than realtime: dropped {dropped} stale waiting chunk(s)")
                self.chunks_q.put(_GAP)      # worker resets its held fragment at this point
        except Exception:
            pass
        try:
            self.chunks_q.put((seg, bool(max_cut), meta or {}))
        except Exception:
            pass
        try:
            trig = getattr(self, "_inc_nochunk", None)
            if trig is not None:
                trig.on_chunk()
        except Exception:
            pass
        try:
            summary = {k: meta.get(k) for k in (
                "start_sample", "end_sample", "dur_s", "rms_dbfs", "active_rms_dbfs",
                "speech_frac", "speech_mean", "singing_frac", "music_frac", "guided")
                if meta and meta.get(k) is not None}
            self._incident_event("chunk_emit", max_cut=bool(max_cut), **summary)
        except Exception:
            pass

    def _capture_loopback(self, tgt=None):
        p = self._pa
        want = ((tgt or {}).get("capture") if tgt is not None else (self.cfg.get("capture") or "")) or ""
        want = want.strip()
        stream = None
        try:
            lb = None
            if want:
                for d in p.get_loopback_device_info_generator():
                    if d["name"] == want:
                        lb = d
                        break
            if lb is None:
                lb = p.get_default_wasapi_loopback()
            in_sr, in_ch = int(lb["defaultSampleRate"]), int(lb["maxInputChannels"])
            self.log(f"capturing: {lb['name']} ({in_sr} Hz x{in_ch})")
            stream = p.open(format=pa.paFloat32, channels=in_ch, rate=in_sr, input=True,
                            input_device_index=lb["index"], frames_per_buffer=960)
            self._win_cap = stream
            block = int(in_sr * 0.02)
            chunker = self._chunker()
            while not self.stop_ev.is_set() and not self._retarget_ev.is_set():
                raw = stream.read(block, exception_on_overflow=False)
                x = np.frombuffer(raw, dtype=np.float32).reshape(-1, in_ch).mean(axis=1)
                x16 = resample_poly(x, 16000, in_sr).astype(np.float32) if in_sr != 16000 else x
                if self.playing.is_set():
                    chunker.reset()      # don't capture our own dub (system-loopback mode)
                    continue
                self._bg_feed(x16)
                self._sync_chunker_cfg(chunker)
                self._capture_push(chunker, x16)
        except Exception as e:
            if not self.stop_ev.is_set():
                self.log(f"capture error: {e}")
        finally:
            if getattr(self, "_win_cap", None) is stream:
                self._win_cap = None
            if stream is not None:
                try:
                    stream.stop_stream()
                except Exception:
                    pass
                try:
                    stream.close()
                except Exception:
                    pass

    def _capture_mic(self, tgt=None):
        """Windows microphone/input capture -> 16 kHz mono VAD blocks."""
        p = self._pa
        want = (((tgt or {}).get("mic") if tgt is not None else self.cfg.get("mic_device")) or "").strip()
        stream = None
        try:
            if p is None:
                self.log("mic mode: audio system not initialized")
                return
            info = None
            if want:
                wasapi = p.get_host_api_info_by_type(pa.paWASAPI)["index"]
                for i in range(p.get_device_count()):
                    d = p.get_device_info_by_index(i)
                    if (d.get("hostApi") == wasapi and d.get("maxInputChannels", 0) >= 1
                            and not d.get("isLoopbackDevice", False) and d.get("name") == want):
                        info = d
                        break
                if info is None:
                    self.log(f"mic mode: input device not found ({want})")
                    return
            else:
                info = p.get_default_input_device_info()
            in_sr = int(info.get("defaultSampleRate", 48000))
            in_ch = max(1, int(info.get("maxInputChannels", 1)))
            self.log(f"capturing: microphone '{info['name']}' ({in_sr} Hz x{in_ch})")
            block = max(1, int(round(in_sr * 0.02)))
            stream = p.open(format=pa.paFloat32, channels=in_ch, rate=in_sr, input=True,
                            input_device_index=info["index"], frames_per_buffer=max(256, block))
            self._win_mic = stream
            pending = np.zeros(0, dtype=np.float32)
            chunker = self._chunker()
            while not self.stop_ev.is_set() and not self._retarget_ev.is_set():
                raw = stream.read(block, exception_on_overflow=False)
                x = np.frombuffer(raw, dtype=np.float32).reshape(-1, in_ch).mean(axis=1)
                x16 = (resample_poly(x, 16000, in_sr).astype(np.float32)
                       if in_sr != 16000 else x.astype(np.float32))
                pending = np.concatenate([pending, x16]) if len(pending) else x16
                n = (len(pending) // 320) * 320
                if n == 0:
                    continue
                blocks = pending[:n]
                pending = pending[n:]
                for i in range(0, n, 320):
                    if self.playing.is_set() and bool(self.cfg.get("mic_bleed_guard", False)):
                        chunker.reset()
                        continue
                    self._sync_chunker_cfg(chunker)
                    self._capture_push(chunker, blocks[i:i + 320])
        except Exception as e:
            if not self.stop_ev.is_set():
                self.log(f"microphone capture error: {e}")
        finally:
            if getattr(self, "_win_mic", None) is stream:
                self._win_mic = None
            if stream is not None:
                try:
                    stream.stop_stream()
                except Exception:
                    pass
                try:
                    stream.close()
                except Exception:
                    pass

    def _capture_app(self, tgt=None):
        pid = int((tgt.get("pid") if tgt is not None else self.cfg.get("app_pid")) or 0)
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
            chunker = self._chunker()
            pending = np.zeros(0, dtype=np.float32)
            while not self.stop_ev.is_set() and not self._retarget_ev.is_set():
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
                    self._sync_chunker_cfg(chunker)
                    blk = blocks[i:i + 320]
                    self._bg_feed(blk)
                    self._capture_push(chunker, blk)
            cap.stop()
        except Exception as e:
            if not self.stop_ev.is_set():
                self.log(f"app capture error: {e}")
            try:
                cap.stop()
            except Exception:
                pass

    # ---- Linux (PulseAudio / PipeWire-pulse): capture from monitor sources via parec ----
    def _pulse_read_loop(self, device, label, ignore_playback=False, bleed_guard=False):
        import pulse
        proc = pulse.start_capture(device, 16000, 1, name="OpenDub capture")
        self._linux_cap_proc = proc
        self.log(f"capturing: {label} ({device}, 16 kHz mono)")
        chunker = self._chunker()
        pending = b""
        fd = proc.stdout.fileno() if proc.stdout else -1
        try:
            while not self.stop_ev.is_set() and not self._retarget_ev.is_set():
                try:
                    data = os.read(fd, 2560)      # up to 80 ms of s16le mono @ 16 kHz
                except Exception:
                    break
                if not data:
                    break
                pending += data
                n = (len(pending) // 640) * 640   # 640 bytes = 20 ms block (320 samples)
                if n == 0:
                    continue
                blocks = pending[:n]
                pending = pending[n:]
                x = np.frombuffer(blocks, dtype=np.int16).astype(np.float32) / 32768.0
                for i in range(0, len(x), 320):
                    if self.playing.is_set() and (ignore_playback or (bleed_guard and bool(self.cfg.get("mic_bleed_guard", False)))):
                        chunker.reset()      # skip our own dub (system loopback) or speaker bleed (mic guard)
                        continue
                    self._sync_chunker_cfg(chunker)
                    blk = x[i:i + 320]
                    self._bg_feed(blk)
                    self._capture_push(chunker, blk)
        except Exception as e:
            if not self.stop_ev.is_set():
                self.log(f"capture error: {e}")
        finally:
            if getattr(self, "_linux_cap_proc", None) is proc:
                self._linux_cap_proc = None
            try:
                proc.terminate()
            except Exception:
                pass

    def _capture_pulse_loopback(self, tgt=None):
        import pulse
        try:
            want = (((tgt or {}).get("capture") if tgt is not None else self.cfg.get("capture")) or "").strip()
            sinks = pulse.list_sinks()
            device = label = ""
            if want:
                for s in sinks:
                    if want in (f"{s['description']} [Monitor]", s["monitor"], s["description"]):
                        device, label = s["monitor"], f"{s['description']} [Monitor]"
                        break
            if not device:
                ds = pulse.default_sink()
                s = next((x for x in sinks if x["name"] == ds), sinks[0] if sinks else None)
                if s is None:
                    self.log("capture error: no PulseAudio output device found")
                    return
                device, label = s["monitor"], f"{s['description']} [Monitor]"
            self._pulse_read_loop(device, label, ignore_playback=True)
        except Exception as e:
            self.log(f"capture error: {e}")

    def _capture_pulse_app(self, tgt=None):
        # App mode: the tracking thread moves the app's streams into the silent null sink;
        # capture that sink's monitor (the muted original mix).
        import pulse
        try:
            sink = (self._app_sink_state or {}).get("sink") or pulse.APP_SINK
            self._pulse_read_loop(sink + ".monitor", f"muted app mix ({sink})")
        except Exception as e:
            self.log(f"capture error: {e}")

    def _capture_pulse_mic(self, tgt=None):
        # Microphone mode: capture a PulseAudio/PipeWire input source (never a .monitor source).
        import pulse
        try:
            want = (((tgt or {}).get("mic") if tgt is not None else self.cfg.get("mic_device")) or "").strip()
            sources = pulse.list_sources()
            src = None
            if want:
                src = next((s for s in sources if want in (s["description"], s["name"])), None)
                if src is None:
                    self.log(f"mic mode: input source not found ({want})")
                    return
            else:
                ds = pulse.default_source()
                src = next((s for s in sources if s["name"] == ds), sources[0] if sources else None)
                if src is None:
                    self.log("mic mode: no PulseAudio input source found")
                    return
            self._pulse_read_loop(src["name"], f"microphone: {src['description']}", bleed_guard=True)
        except Exception as e:
            self.log(f"mic capture error: {e}")

    # ---- Linux app mode: move the target app's audio streams to a silent null sink ----
    def _linux_prepare_app_sink(self, pid=None):
        import pulse
        pid = int(pid if pid is not None else (self.cfg.get("app_pid") or 0))
        cur = getattr(self, "_app_sink_state", None)
        if cur is not None:
            th = cur.get("thread")
            if cur.get("pid") == pid and th is not None and th.is_alive():
                return cur                       # already prepared for this app
            self._linux_restore_app_sink()       # app changed: restore the previous app first
        state = {"sink": pulse.APP_SINK, "module": None, "moved": {}, "pid": pid,
                 "stop": threading.Event(), "thread": None}
        self._app_sink_state = state
        try:
            if not pulse.available():
                self.log("app mode: PulseAudio tools (pactl/pacat/parec) not found")
                return state
            sinks = pulse.list_sinks()
            if not any(s["name"] == pulse.APP_SINK for s in sinks):
                try:
                    state["module"] = pulse.load_null_sink(pulse.APP_SINK)
                except Exception as e:
                    self.log(f"app mode: could not create silent sink: {e}")
            self.log(f"app mode: silent sink '{pulse.APP_SINK}' ready for pid {pid}")
            t = threading.Thread(target=self._linux_sink_tracker, args=(state,), daemon=True)
            state["thread"] = t
            self._sink_thread = t
            t.start()
        except Exception as e:
            self.log(f"app mode setup failed: {e}")
        return state

    def _linux_sink_tracker(self, state=None):
        """Keep the target pid's sink-inputs on the silent sink (also latches streams that start later)."""
        import pulse
        state = state if state is not None else (getattr(self, "_app_sink_state", None) or {})
        pid = state.get("pid") or 0
        stop = state.get("stop") or threading.Event()
        while not self.stop_ev.is_set() and not stop.is_set():
            try:
                ins = pulse.list_sink_inputs()
                sinks = pulse.list_sinks()
                live = {i["index"] for i in ins}
                for idx in list(state["moved"]):
                    if idx not in live:
                        state["moved"].pop(idx, None)
                app_sink_index = next((s["index"] for s in sinks if s["name"] == pulse.APP_SINK), None)
                if app_sink_index is None:
                    try:
                        state["module"] = pulse.load_null_sink(pulse.APP_SINK)
                    except Exception:
                        pass
                for i in ins:
                    idx = i["index"]
                    if i["pid"] != pid or idx in state["moved"]:
                        continue
                    if i["sink"] == app_sink_index:
                        state["moved"][idx] = None
                        continue
                    orig = next((s["name"] for s in sinks if s["index"] == i["sink"]), None)
                    if pulse.move_sink_input(idx, pulse.APP_SINK):
                        state["moved"][idx] = orig
                        self.log(f"app mode: muted '{i['name']}' (pid {pid}) → silent sink '{pulse.APP_SINK}'")
            except Exception:
                pass
            stop.wait(0.4)

    def _linux_restore_app_sink(self):
        state = getattr(self, "_app_sink_state", None)
        if not state:
            return
        self._app_sink_state = None
        st = state.get("stop")
        if st is not None:
            st.set()
        th = state.get("thread")
        if th is not None and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=1.0)
        try:
            import pulse
            if not pulse.available():
                return
            restored = 0
            for idx, orig in list(state.get("moved", {}).items()):
                if orig and pulse.move_sink_input(idx, orig):
                    restored += 1
            if state.get("module"):
                pulse.unload_module(state["module"])
            if restored:
                self.log(f"app mode: original audio restored for {restored} stream(s)")
        except Exception:
            pass


# ============================== GUI ==============================

try:
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
except Exception as _tke:   # e.g. Linux without python3-tk — headless engine use still works
    tk = ttk = filedialog = messagebox = None
    _TK_ERR = _tke
else:
    _TK_ERR = None

UI_FAMILY = "Segoe UI" if IS_WIN else "DejaVu Sans"
MONO_FAMILY = "Consolas" if IS_WIN else "DejaVu Sans Mono"
INFO_WRAP = 320          # px wordwrap width for the click-only info cards


def _info_body_blocks(body: str) -> list[tuple[str, str]]:
    """Parse simple info-card markup: blank line=gap, '## '=section heading, '- '=bullet."""
    blocks = []
    for raw in str(body or "").splitlines():
        line = raw.rstrip()
        if not line.strip():
            blocks.append(("gap", ""))
        elif line.startswith("## "):
            blocks.append(("heading", line[3:].strip()))
        elif line.startswith("- "):
            blocks.append(("bullet", line[2:].strip()))
        elif line.startswith("• "):
            blocks.append(("bullet", line[2:].strip()))
        else:
            blocks.append(("text", line))
    return blocks

# Click-only (i) info-card text lives in scripts/ui_i18n.py (INFO_TIPS); English strings are i18n keys.


if tk is None:
    class _TkStub:      # allows importing/using the engine headlessly (no tkinter installed)
        pass
else:
    _TkStub = tk.Tk


class OpenDubApp(_TkStub):
    def __init__(self):
        super().__init__()
        self.withdraw()
        self._had_config = CONFIG_FILE.exists()
        self.hw = detect_hardware()
        self.gpu_cc = detect_gpu_compute_cap()
        self.cfg = self._load_cfg()
        self._ui_lang = set_ui_lang(self.cfg.get("ui_lang", "auto"))
        self.title("OpenDub — " + _t("Realtime Local Translation & Dubbing"))
        self._restore_geom()
        self._native_theme = ttk.Style(self).theme_use()
        self.v_dark = tk.BooleanVar(value=bool(self.cfg.get("dark", True)))
        self.server = TTSServer()
        self.mt_server = MTTServer()
        self.engine = None
        self.engine_busy = False
        self._server_starting = False
        self._server_restarting = False
        self._tts_manual_stop = False   # explicit Stop/cancel inhibits watchdog auto-restart until Start/auto-start
        self._server_lock = threading.Lock()
        self._mt_lock = threading.Lock()
        self._mt_restarting = False
        self._mt_starting = False       # a live target switch is bringing Hy-MT3 up (watchdog must not call it dead)
        self._restart_after_mt = False
        self._mt_release_lock = threading.Lock()
        self._mt_release_gen = 0
        self._preview_abort = None
        self._preview_stream = None
        self._auto_enabled = bool(self.cfg.get("auto_server", True))
        self._t0 = time.time()
        self._setup_thread = None
        self._setup_cancel = None
        self._bg_gpu_install_state = "idle"
        self._bg_ort_probe_info = None
        self._bg_ort_probe_started = False
        self._bg_ort_probe_gen = 0
        self.ui_q = queue.Queue()
        self._tts_setup_downloading = None
        self._output_recorder = OutputRecorder(RECORDINGS_DIR, preroll_seconds=15.0, log=self._ui_log)
        self._session_log = []
        self._log_fh = None
        self._log_path = ""
        self._log_lock = threading.RLock()
        self.cap_map = {}
        self.out_map = {}
        self.app_map = {}
        self.mic_map = {}
        self._fresh_recommendation = None
        self._cpu_auto_small = False
        if not self._had_config:
            rec = recommend_models(self.hw[0], self.hw[1], self.gpu_cc)
            self._fresh_recommendation = rec
            self.cfg["model"] = rec["whisper"]
            self.cfg["tts_quant"] = rec["tts_quant"]
            self.cfg["mt_model"] = rec["mt_model"]
            self._cpu_auto_small = self.hw[0] is None and rec["whisper"] == "small"
        elif self.hw and self.hw[0] is None and self.cfg.get("model") == "large-v3" and not whisper_cached("large-v3"):
            # CPU-only / VM: large-v3 is too heavy -> start with whisper small automatically
            self.cfg["model"] = "small"
            self._cpu_auto_small = True
        self._update_busy = False
        self._update_available = False
        self._update_applied = False
        self._update_notes_url = ""
        self._info_map = {}
        self._info_btns = set()
        self._tip_win = None
        self._info_anchor = None
        self.bind("<ButtonPress-1>", self._info_root_click, add="+")
        self.bind("<Escape>", lambda _e: self._info_hide(), add="+")
        self.bind("<Configure>", self._info_root_configure, add="+")
        self._build_ui()
        if self._fresh_recommendation:
            rec = self._fresh_recommendation
            hwdesc = self._hardware_summary()
            self._ui_log(f"first-run recommendation ({hwdesc}): {describe_recommendation(rec)}")
            for note in rec.get("notes") or []:
                self._ui_log(note)
        elif self._cpu_auto_small:
            self._ui_log("no NVIDIA GPU detected — whisper auto-selected: small (CPU-friendly)")
        self._apply_theme()
        self._make_frameless()
        self._show_splash()
        self.after(3000, self._auto_update_tick)
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(80, self._pump)
        self.after(120, self._refresh_devices)
        self.after(220, self._apps_tick)
        # first-run check + auto-start are triggered after the splash closes (root window visible)
        self.after(900, self._autostart_server)
        threading.Thread(target=self._server_poll, daemon=True).start()
        threading.Thread(target=self._tts_watchdog, daemon=True).start()
        self._ensure_bg_ort_probe()      # prewarm ONNX Runtime probe off the UI thread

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
                     accent="#2f6fed", accent_act="#4a84ff", accent_press="#1e54c4",
                     info_head="#8aa4c2", info_body="#e8e8ea")
        else:
            P = dict(bg="#f0f0f0", fg="#000000", field="#ffffff", btn="#e4e4e4", btn_act="#d0d0d0",
                     bord="#b8b8b8", trough="#d9d9d9", sel="#cce0ff", sel_fg="#000000",
                     txt_bg="#ffffff", txt_fg="#000000", head="#0a4f8f", dim="#555555", prog="#2f7fe0",
                     accent="#0b57d0", accent_act="#2f6fed", accent_press="#0842a0",
                     info_head="#2f4055", info_body="#3f4855")
        st.configure(".", background=P["bg"], foreground=P["fg"], fieldbackground=P["field"],
                     bordercolor=P["bord"], lightcolor=P["bg"], darkcolor=P["bg"],
                     troughcolor=P["trough"], selectbackground=P["sel"], selectforeground=P["sel_fg"],
                     insertcolor=P["fg"], font=(UI_FAMILY, 9))
        st.configure("TFrame", background=P["bg"])
        st.configure("TLabelframe", background=P["bg"], bordercolor=P["bord"])
        st.configure("TLabelframe.Label", background=P["bg"], foreground=P["head"], font=(UI_FAMILY, 9, "bold"))
        st.configure("TLabel", background=P["bg"], foreground=P["fg"])
        st.configure("Title.TLabel", background=P["bg"], foreground=P["head"], font=(UI_FAMILY, 18, "bold"))
        st.configure("Sub.TLabel", background=P["bg"], foreground=P["dim"], font=(UI_FAMILY, 10))
        st.configure("Hint.TLabel", background=P["bg"], foreground=P["dim"], font=(UI_FAMILY, 8))
        st.configure("TRadiobutton", background=P["bg"], foreground=P["fg"])
        st.configure("TCheckbutton", background=P["bg"], foreground=P["fg"])
        st.map("TRadiobutton", background=[("active", P["bg"])])
        st.map("TCheckbutton", background=[("active", P["bg"])])
        st.configure("TButton", background=P["btn"], foreground=P["fg"], bordercolor=P["bord"], padding=(8, 4))
        st.map("TButton", background=[("active", P["btn_act"]), ("pressed", P["trough"])])
        st.configure("Accent.TButton", background=P["accent"], foreground="#ffffff", bordercolor=P["accent"],
                     padding=(14, 7), font=(UI_FAMILY, 10, "bold"))
        st.map("Accent.TButton", background=[("active", P["accent_act"]), ("pressed", P["accent_press"])],
               foreground=[("active", "#ffffff"), ("pressed", "#ffffff")])
        st.configure("TBar.TFrame", background=P["bg"])
        st.configure("TBar.TButton", background=P["bg"], foreground=P["fg"], bordercolor=P["bg"],
                     padding=(5, 3), font=(UI_FAMILY, 10))
        st.map("TBar.TButton", background=[("active", P["btn_act"])])
        st.configure("Info.TButton", background=P["bg"], foreground=P["dim"], bordercolor=P["bg"],
                     lightcolor=P["bg"], darkcolor=P["bg"], padding=(0, 0), borderwidth=0,
                     font=(UI_FAMILY, 8, "bold"))
        st.map("Info.TButton", background=[("active", P["btn_act"]), ("pressed", P["trough"])],
               foreground=[("active", P["head"])])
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
        self._info_hide()

    # ---------- themed click-only info cards ----------
    def _info_forget(self, btn):
        try:
            self._info_map.pop(btn, None)
            self._info_btns.discard(btn)
            if getattr(self, "_info_anchor", None) is btn:
                self._info_hide()
        except Exception:
            pass

    def _info_btn(self, parent, title, body):
        """Small clickable (i) button: opens a themed wordwrapped card; no hover popups."""
        b = ttk.Button(parent, text="(i)", style="Info.TButton", width=0, takefocus=False,
                       command=lambda: None)
        if not hasattr(self, "_info_map"):
            self._info_map = {}
        if not hasattr(self, "_info_btns"):
            self._info_btns = set()
        self._info_map[b] = (title, body)
        self._info_btns.add(b)
        b.configure(command=lambda w=b: self._info_toggle(w))
        b.bind("<Destroy>", lambda _e, w=b: self._info_forget(w), add="+")
        return b

    def _lbl_info(self, parent, text, title, body, style=None):
        f = ttk.Frame(parent)
        kw = {"style": style} if style else {}
        ttk.Label(f, text=_t(text), **kw).pack(side="left")
        self._info_btn(f, title, body).pack(side="left", padx=(2, 0))
        return f

    def _info_root_click(self, event):
        try:
            if event.widget in getattr(self, "_info_btns", ()):
                return
            self._info_hide()
        except Exception:
            pass
        try:
            if not self._is_interactive_widget(event.widget):
                self._clear_input_selection()
        except Exception:
            pass

    def _is_interactive_widget(self, w) -> bool:
        """True for controls whose own click handling should keep/acquire focus."""
        kinds = (
            ttk.Button, tk.Button, ttk.Checkbutton, tk.Checkbutton, ttk.Radiobutton, tk.Radiobutton,
            ttk.Combobox, ttk.Entry, tk.Entry, ttk.Spinbox, tk.Spinbox, ttk.Scale, tk.Scale,
            ttk.Scrollbar, tk.Scrollbar, tk.Text, tk.Listbox, ttk.Treeview, ttk.Notebook,
        )
        while w is not None:
            if isinstance(w, kinds):
                return True
            w = getattr(w, "master", None)
        return False

    def _clear_input_selection(self):
        """Background click: close selector dropdown, clear text/number selection and focus."""
        f = None
        try:
            f = self.focus_get()
        except Exception:
            pass
        if f is not None:
            try:
                if isinstance(f, ttk.Combobox):
                    f.event_generate("<Escape>")
            except Exception:
                pass
            try:
                if hasattr(f, "selection_clear"):
                    f.selection_clear()
            except Exception:
                pass
        try:
            self.txt.tag_remove("sel", "1.0", "end")
        except Exception:
            pass
        try:
            self.focus_set()
        except Exception:
            pass

    def _bind_scale_keyboard(self, scale, step, var, callback, decimals=2):
        """Click-to-select slider + Left/Down and Right/Up steps (Shift = x5)."""
        try:
            scale.configure(takefocus=True)
        except Exception:
            pass

        def on_click(_e, s=scale):
            try:
                s.focus_set()
            except Exception:
                pass

        def on_key(e, s=scale, st=step, v=var, cb=callback, d=decimals):
            try:
                key = e.keysym
                if key in ("Right", "Up"):
                    direction = 1.0
                elif key in ("Left", "Down"):
                    direction = -1.0
                else:
                    return None
                mult = 5.0 if (int(getattr(e, "state", 0)) & 0x0001) else 1.0
                lo = float(s.cget("from"))
                hi = float(s.cget("to"))
                try:
                    cur = float(v.get())
                except Exception:
                    cur = lo
                # Snap to the slider's own step so arrows move uniformly.
                cur = round(cur / st) * st
                new = max(lo, min(hi, cur + direction * st * mult))
                v.set(round(new, int(d)))
                cb()
                return "break"
            except Exception:
                return None

        scale.bind("<Button-1>", on_click, add="+")
        for seq in ("<Left>", "<Right>", "<Up>", "<Down>"):
            scale.bind(seq, on_key, add="+")

    def _info_root_configure(self, event):
        try:
            if event.widget is self:
                self._info_hide()
        except Exception:
            pass

    def _info_toggle(self, btn):
        if getattr(self, "_info_anchor", None) is btn and getattr(self, "_tip_win", None) is not None:
            self._info_hide()
        else:
            self._info_show(btn)

    def _info_hide(self):
        top = getattr(self, "_tip_win", None)
        self._tip_win = None
        self._info_anchor = None
        if top is not None:
            try:
                top.destroy()
            except Exception:
                pass

    def _pack_info_body(self, parent, body, P):
        """Pack parsed info-card blocks with distinct heading/body colors and spacing."""
        field = P["field"]
        head_fg = P.get("info_head", P.get("head", P["fg"]))
        body_fg = P.get("info_body", P["fg"])
        blocks = _info_body_blocks(_t(body))
        # Drop leading/trailing blanks; collapse repeated gaps.
        while blocks and blocks[0][0] == "gap":
            blocks.pop(0)
        while blocks and blocks[-1][0] == "gap":
            blocks.pop()
        prev_gap = False
        for kind, text in blocks:
            if kind == "gap":
                if not prev_gap:
                    tk.Frame(parent, bg=field, height=5, width=1).pack(fill="x")
                prev_gap = True
                continue
            prev_gap = False
            if kind == "heading":
                tk.Label(parent, text=text, bg=field, fg=head_fg, font=(UI_FAMILY, 9, "bold"),
                         justify="left", anchor="w", wraplength=INFO_WRAP).pack(fill="x", pady=(4, 3))
            elif kind == "bullet":
                tk.Label(parent, text="•  " + text, bg=field, fg=body_fg, font=(UI_FAMILY, 9),
                         justify="left", anchor="w", wraplength=INFO_WRAP - 12).pack(
                             fill="x", padx=(8, 0), pady=(0, 2))
            else:
                tk.Label(parent, text=text, bg=field, fg=body_fg, font=(UI_FAMILY, 9),
                         justify="left", anchor="w", wraplength=INFO_WRAP).pack(fill="x", pady=(0, 2))

    def _info_show(self, btn):
        info = getattr(self, "_info_map", {}).get(btn)
        if not info:
            return
        try:
            if not btn.winfo_exists() or not btn.winfo_viewable():
                return
        except Exception:
            return
        self._info_hide()
        title, body = info
        P = getattr(self, "_pal", None) or dict(bg="#1e1e22", fg="#e8e8ea", field="#2c2c34",
                                                bord="#3c3c46", head="#9fd0ff", accent="#2f6fed",
                                                info_head="#8aa4c2", info_body="#e8e8ea")
        try:
            top = tk.Toplevel(self)
            top.withdraw()
            top.overrideredirect(True)
            try:
                top.attributes("-topmost", True)
            except Exception:
                pass
            top.configure(bg=P["bord"])
            card = tk.Frame(top, bg=P["field"])
            card.pack(fill="both", expand=True, padx=1, pady=1)
            tk.Frame(card, bg=P["accent"], width=4).pack(side="left", fill="y")
            inner = tk.Frame(card, bg=P["field"])
            inner.pack(side="left", fill="both", expand=True, padx=12, pady=10)
            hdr = tk.Frame(inner, bg=P["field"])
            hdr.pack(fill="x")
            tk.Label(hdr, text="i", bg=P["accent"], fg="#ffffff", font=(UI_FAMILY, 8, "bold"),
                     width=2, height=1).pack(side="left")
            tk.Label(hdr, text=_t(title), bg=P["field"], fg=P.get("info_head", P["head"]),
                     font=(UI_FAMILY, 10, "bold"), justify="left", anchor="w",
                     wraplength=INFO_WRAP).pack(side="left", padx=(8, 0))
            body_fr = tk.Frame(inner, bg=P["field"])
            body_fr.pack(fill="x", pady=(8, 0))
            self._pack_info_body(body_fr, body, P)
            top.bind("<ButtonPress-1>", lambda _e: self._info_hide(), add="+")
            top.update_idletasks()
            tw, th = top.winfo_reqwidth(), top.winfo_reqheight()
            sw, sh = top.winfo_screenwidth(), top.winfo_screenheight()
            bx, by = btn.winfo_rootx(), btn.winfo_rooty()
            bw, bh = btn.winfo_width(), btn.winfo_height()
            x = bx
            y = by + bh + 8
            if x + tw > sw - 8:
                x = sw - tw - 8
            if y + th > sh - 8:
                y = by - th - 8
            x = max(8, min(x, sw - tw - 8))
            y = max(8, min(y, sh - th - 8))
            top.geometry(f"+{int(x)}+{int(y)}")
            top.deiconify()
            top.lift()
            self._tip_win = top
            self._info_anchor = btn
        except Exception:
            self._info_hide()

    def _dialog(self, title, message, yesno=False, ok_text=None, extra=None, cancel_text=None):
        """Themed modal dialog (follows dark/light theme). Returns True=OK, False=Cancel,
        or extra[1] when the optional extra button (label, value) is clicked."""
        P = getattr(self, "_pal", None) or dict(bg="#1e1e22", fg="#e8e8ea", bord="#3c3c46")
        top = tk.Toplevel(self)
        top.withdraw()
        top.overrideredirect(True)
        top.transient(self)
        top.configure(bg=P["bg"])
        fr = tk.Frame(top, bg=P["bg"], highlightbackground=P["bord"], highlightthickness=1)
        fr.pack(fill="both", expand=True)
        tk.Label(fr, text=_t(title), bg=P["bg"], fg=P["fg"], font=(UI_FAMILY, 10, "bold"),
                 anchor="w").pack(fill="x", padx=14, pady=(12, 2))
        tk.Label(fr, text=_t(message), bg=P["bg"], fg=P["fg"], font=(UI_FAMILY, 9),
                 justify="left", anchor="w", wraplength=540).pack(fill="both", expand=True, padx=14, pady=(4, 12))
        btns = tk.Frame(fr, bg=P["bg"])
        btns.pack(fill="x", padx=14, pady=(0, 12))
        result = {"v": False}

        def close(v):
            result["v"] = v if isinstance(v, str) else bool(v)
            try:
                top.grab_release()
            except Exception:
                pass
            top.destroy()

        if extra is not None:
            ttk.Button(btns, text=_t(extra[0]), command=lambda: close(extra[1])).pack(side="left")
        if yesno:
            ttk.Button(btns, text=_t(cancel_text or "Cancel"), command=lambda: close(False)).pack(side="right")
            ttk.Button(btns, text=_t(ok_text or "OK"), style="Accent.TButton", command=lambda: close(True)).pack(side="right", padx=(0, 8))
        else:
            ttk.Button(btns, text=_t(ok_text or "OK"), style="Accent.TButton", command=lambda: close(True)).pack(side="right")
        top.bind("<Escape>", lambda e: close(False))
        top.bind("<Return>", lambda e: close(True))
        top.update_idletasks()
        w, h = top.winfo_reqwidth(), top.winfo_reqheight()
        try:
            if self.winfo_viewable() and self.winfo_width() > 1:
                x = self.winfo_rootx() + (self.winfo_width() - w) // 2
                y = self.winfo_rooty() + (self.winfo_height() - h) // 2
            else:
                x = (top.winfo_screenwidth() - w) // 2
                y = (top.winfo_screenheight() - h) // 2
        except Exception:
            x = y = 120
        top.geometry(f"+{max(0, x)}+{max(0, y)}")
        try:
            top.attributes("-topmost", True)
        except Exception:
            pass
        top.deiconify()
        top.lift()
        top.grab_set()
        try:
            top.focus_force()
        except Exception:
            pass
        self.wait_window(top)
        return result["v"]

    # ---------- frameless window ----------
    def _work_area(self):
        """Usable desktop area excluding taskbar/panels: (left, top, width, height)."""
        try:
            if IS_WIN:
                import ctypes
                from ctypes import wintypes
                rect = wintypes.RECT()
                if ctypes.windll.user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(rect), 0):
                    w, h = rect.right - rect.left, rect.bottom - rect.top
                    if w > 200 and h > 200:
                        return rect.left, rect.top, w, h
        except Exception:
            pass
        return 0, 0, self.winfo_screenwidth(), self.winfo_screenheight()

    def _restore_geom(self):
        """Fit the default window and any saved geometry inside the current work area so the
        footer and bottom-right resize grip are never hidden behind the taskbar/offscreen."""
        left, top, aw, ah = self._work_area()
        aw, ah = max(320, aw), max(300, ah)
        margin = 8
        avail_w, avail_h = max(300, aw - margin), max(280, ah - margin)
        min_w, min_h = min(780, avail_w), min(620, avail_h)
        self.minsize(min_w, min_h)
        m = re.match(r"^(\d+)x(\d+)\+(-?\d+)\+(-?\d+)$", str(self.cfg.get("win_geom") or "").strip())
        if not m:
            w, h = min(820, avail_w), min(930, avail_h)
            x = left + max(0, (aw - w) // 2)
            y = top + max(0, (ah - h) // 2 - 20)
        else:
            w, h, x, y = (int(v) for v in m.groups())
            w = max(min_w, min(w, avail_w))
            h = max(min_h, min(h, avail_h))
            x = max(left, min(x, left + aw - w))
            y = max(top, min(y, top + ah - h))
        self.geometry(f"{w}x{h}+{x}+{y}")

    def _apply_ui_min_size(self, fit: bool = False):
        """Keep the minimum window size at least the full layout requirement so the log/controls/footer
        can never be collapsed out of view; optionally grow a too-small saved/current geometry."""
        try:
            self.update_idletasks()
            left, top, aw, ah = self._work_area()
            margin = 8
            avail_w, avail_h = max(300, aw - margin), max(280, ah - margin)
            req_w = max(780, int(self.winfo_reqwidth()))
            req_h = max(620, int(self.winfo_reqheight()))
            min_w, min_h = min(req_w, avail_w), min(req_h, avail_h)
            self.minsize(min_w, min_h)
            if not fit or getattr(self, "_maximized", False):
                return
            geom = self.wm_geometry() if self.winfo_exists() else ""
            m = re.match(r"^(\d+)x(\d+)\+(-?\d+)\+(-?\d+)$", str(geom).strip())
            if not m:
                m = re.match(r"^(\d+)x(\d+)\+(-?\d+)\+(-?\d+)$",
                             str(self.cfg.get("win_geom") or "").strip())
            if m:
                w, h, x, y = (int(v) for v in m.groups())
            else:
                w, h = self.winfo_width(), self.winfo_height()
                x, y = self.winfo_x(), self.winfo_y()
            new_w, new_h = max(w, min_w), max(h, min_h)
            new_w, new_h = min(new_w, avail_w), min(new_h, avail_h)
            x = max(left, min(x, left + aw - new_w))
            y = max(top, min(y, top + ah - new_h))
            if (new_w, new_h) != (w, h):
                self.geometry(f"{new_w}x{new_h}+{x}+{y}")
        except Exception:
            pass

    def _win_geom_now(self):
        """Current normal (non-maximized) geometry as 'WxH+X+Y' for the config."""
        try:
            if getattr(self, "_maximized", False):
                g = getattr(self, "_normal_geom", "") or ""
                if g:
                    return g
            if not getattr(self, "_splash_active", False):
                w, h, x, y = self.winfo_width(), self.winfo_height(), self.winfo_x(), self.winfo_y()
                if w > 10 and h > 10 and abs(x) < 20000 and abs(y) < 20000:
                    return f"{w}x{h}+{x}+{y}"
        except Exception:
            pass
        return str(self.cfg.get("win_geom") or "")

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
        cv.create_text(W // 2, 104, text="OpenDub", fill="#7cc0ff", font=(UI_FAMILY, 34, "bold"))
        cv.create_text(W // 2, 150, text=_t("Realtime Local Translation & Dubbing"), fill="#9aa4b8", font=(UI_FAMILY, 12))
        cv.create_text(W // 2, 240, text=_t("loading…"), fill="#5c6478", font=(UI_FAMILY, 9))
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
        if IS_WIN:
            try:
                self._fix_taskbar()
            except Exception:
                pass
        else:
            try:
                self.deiconify()
                self.lift()
            except Exception:
                pass
        # now that the main window is actually visible, run the first-run check
        self.after(250, self._startup_check)

    def _fix_taskbar(self):
        if not IS_WIN:
            return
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
        if not IS_WIN:
            try:
                self.iconify()
            except Exception:
                pass
            return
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
            if IS_WIN:
                import ctypes
                from ctypes import wintypes
                rect = wintypes.RECT()
                ctypes.windll.user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(rect), 0)
                w, h = rect.right - rect.left, rect.bottom - rect.top
                self.geometry(f"{w}x{h}+{rect.left}+{rect.top}")
            else:
                w, h = self.winfo_screenwidth(), self.winfo_screenheight()
                self.geometry(f"{w}x{h}+0+0")
            self._maximized = True
        except Exception:
            pass

    def _resize_start(self, e):
        self._rs = (e.x_root, e.y_root, self.winfo_width(), self.winfo_height())

    def _resize_drag(self, e):
        if getattr(self, "_maximized", False) or not hasattr(self, "_rs"):
            return
        x0, y0, w0, h0 = self._rs
        try:
            min_w, min_h = self.minsize()
        except Exception:
            min_w, min_h = 780, 620
        w = max(int(min_w or 780), w0 + e.x_root - x0)
        h = max(int(min_h or 620), h0 + e.y_root - y0)
        self.geometry(f"{w}x{h}")

    # ---------- config ----------
    def _load_cfg(self):
        raw = {}
        try:
            if CONFIG_FILE.exists():
                raw = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
        except Exception:
            raw = {}
        defaults = dict(DEFAULTS)
        hw = getattr(self, "hw", None) or detect_hardware()
        defaults["lang_lock"] = default_lang_lock(hw[0] if hw else None)
        return normalize_config(raw, defaults, UI_LANG_LABEL_BY_CODE)

    def _collect_cfg(self):
        def fnum(var, default):
            try:
                return float(var.get())
            except Exception:
                return default

        voice = self.v_voice.get()
        is_unlimited = voice == REALTIME_CLONE_LABEL
        is_single = voice in REALTIME_CLONE_SINGLE_LABELS
        prefs = getattr(self, "_live_prefs", {})
        return {
            "voice_mode": ("custom" if voice == CUSTOM_VOICE_LABEL
                           else "live" if voice in REALTIME_CLONE_LABELS else "preset"),
            "voice_label": voice,
            "ref_path": self.v_ref.get().strip(),
            "ref_text": self.v_reftext.get().strip(),
            "gender_match": bool(self.v_gender.get()),
            "speaker_voices": (bool(prefs.get("speaker_voices", self.cfg.get("speaker_voices", False)))
                               if is_unlimited else bool(self.v_diar.get())),
            "auto_reset_voices": (bool(self.v_auto_reset.get()) if is_single
                                  else bool(prefs.get("auto_reset_voices", self.cfg.get("auto_reset_voices", False)))),
            "auto_reset_seconds": self._auto_reset_secs(),
            "auto_reset_graceful": (bool(self.v_auto_reset_graceful.get()) if is_single
                                    else bool(prefs.get("auto_reset_graceful", self.cfg.get("auto_reset_graceful", True)))),
            "keep_background": bool(self.v_bg.get()),
            "keep_background_device": self.cfg.get("keep_background_device", "cpu"),
            "collapse_repeats": bool(self.v_collapse.get()),
            "warmup_whisper": bool(self.v_warmup.get()),
            "ui_lang": self.cfg.get("ui_lang", "auto"),
            "capture": self.v_cap.get(),
            "capture_mode": self.v_mode.get(),
            "app_pid": int(self.app_map.get(self.v_app.get(), 0) or 0),
            "mic_device": self.v_mic.get().strip(),
            "mic_bleed_guard": bool(self.v_mic_guard.get()),
            "output": self.v_out.get(),
            "model": self.v_model.get(),
            "lang": LANG_CODE_BY_LABEL.get(self.v_lang.get().strip(), "AUTO"),
            "lang_lock": bool(self.v_lang_lock.get()),
            "target_lang": target_ui_code(self.v_target.get()),
            "english_via_mt": bool(self.v_english_mt.get()),
            "mt_same_lang_bypass": "bypass" if bool(self.v_mt_same_lang_bypass.get()) else "off",
            "raw_bypass": bool(self.v_raw_bypass.get()),
            "harmochrono_bed": bool(self.cfg.get("harmochrono_bed", True)),
            "harmo_stem_bus_v2": bool(self.cfg.get("harmo_stem_bus_v2", False)),
            "harmo_scene_router": bool(self.cfg.get("harmo_scene_router", False)),
            "music_gate_early_speech_exit": bool(self.cfg.get("music_gate_early_speech_exit", False)),
            "music_gate_speech_exit_windows": int(self.cfg.get("music_gate_speech_exit_windows", 10)),
            "tts_level_match": bool(self.cfg.get("tts_level_match", True)),
            "tts_live_catchup": bool(self.cfg.get("tts_live_catchup", True)),
            "tts_live_catchup_max_age_s": float(self.cfg.get("tts_live_catchup_max_age_s", 20.0)),
            "speech_guided_vad": bool(self.cfg.get("speech_guided_vad", True)),
            "incident_bundles": bool(self.cfg.get("incident_bundles", True)),
            "incident_ring_seconds": self.cfg.get("incident_ring_seconds", 60.0),
            "incident_min_interval_s": self.cfg.get("incident_min_interval_s", 180.0),
            "incident_keep": self.cfg.get("incident_keep", 10),
            "music_passthrough": bool(self.v_music_passthrough.get()),
            "music_ramp_enabled": (bool(self._music_ramp_pref) if hasattr(self, "_music_ramp_pref")
                                   else bool(self.v_music_ramp.get())),
            "music_ramp_start_percent": int(round(max(0.0, min(100.0, fnum(self.v_music_ramp_start, 10.0))))),
            "music_ramp_hold_seconds": round(max(0.0, min(120.0, fnum(self.v_music_ramp_hold, 15.0))), 2),
            "music_ramp_seconds": round(max(0.1, min(8.0, fnum(self.v_music_ramp_seconds, 2.0))), 2),
            "mt_model": mt_model_key(self.cfg.get("mt_model")),
            "mt_moe_cache_mib": self.cfg.get("mt_moe_cache_mib"),
            "mt_30b_full_gpu": bool(self.cfg.get("mt_30b_full_gpu", False)),
            "tts_quant": self._tts_quant_key(),
            "threshold": round(float(self.v_thr.get()), 4),
            "silence": max(0.2, min(2.0, fnum(self.v_silence, 2.0))),
            "maxseg": max(2.0, min(15.0, fnum(self.v_maxseg, 9.0))),
            "use_overlap": bool(self.v_overlap_on.get()),
            "chunk_overlap": self._overlap_seconds(),
            "ramp_up": bool(self.v_ramp_up.get()),
            "ramp_up_after_music": bool(self.v_ramp_after_music.get()),
            "volume": int(round(fnum(self.v_volume, 100.0))),
            "background_volume": int(round(max(0.0, min(100.0, fnum(self.v_bgvol, 100.0))))),
            "playback_speed": clamp_playback_speed(self.v_speed.get()
                                                   if hasattr(self, "v_speed") else DEFAULT_SPEED),
            "minseg": _as_float(self.cfg.get("minseg"), 0.8),
            "auto_server": bool(self.v_auto.get()),
            "auto_update": bool(self.v_auto_update.get()),
            "log_to_file": bool(self.v_log_to_file.get()),
            "verbose_log": bool(self.v_verbose.get()),
            "record_mode": self._record_mode_ui_key(),
            "record_output": self._record_mode_ui_key() != "off",
            "update_repo": self.cfg.get("update_repo", ""),
            "update_target": self.cfg.get("update_target", ""),
            "update_manifest_url": self.cfg.get("update_manifest_url", ""),
            "dark": bool(self.v_dark.get()),
            "last_out_id": self.cfg.get("last_out_id", ""),
            "win_geom": self._win_geom_now(),
        }

    def _save_cfg(self):
        try:
            new = self._collect_cfg()
            with _CFG_LOCK:
                # merge into the file's current content: keeps keys written by other threads (last_out_id)
                # and any unknown keys; atomic replace means a crash can never truncate the config
                data = {}
                try:
                    if CONFIG_FILE.exists():
                        data = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
                except Exception:
                    data = {}
                data.update(new)
                data["last_out_id"] = data.get("last_out_id") or new.get("last_out_id") or ""
                _atomic_write_text(CONFIG_FILE, json.dumps(data, indent=2))
                self.cfg = dict(data)
        except Exception as e:
            self._log_swallowed("save config", e)

    # ---------- UI ----------
    def _build_ui(self):
        self._info_hide()
        self._info_map = {}
        self._info_btns = set()
        frm = ttk.Frame(self, padding=(14, 3, 14, 4))
        frm.pack(fill="both", expand=True)

        hdr = ttk.Frame(frm)
        hdr.pack(fill="x")
        lbl_title = ttk.Label(hdr, text="OpenDub", style="Title.TLabel")
        lbl_title.pack(side="left")
        lbl_sub = ttk.Label(hdr, text=_t("Realtime Local Translation & Dubbing"), style="Sub.TLabel")
        lbl_sub.pack(side="left", padx=(10, 0), pady=(6, 0))
        tbox = ttk.Frame(hdr)
        tbox.pack(side="right", anchor="n")
        langbox = ttk.Frame(hdr)
        langbox.pack(side="right", anchor="n", padx=(0, 8), pady=(5, 0))
        ttk.Label(langbox, text=_t("UI:"), style="Sub.TLabel").pack(side="left", padx=(0, 4))
        self.v_uilang = tk.StringVar(value=UI_LANG_LABEL_BY_CODE.get(self._ui_lang, "English"))
        self.cb_uilang = ttk.Combobox(langbox, textvariable=self.v_uilang, values=[lbl for _, lbl in UI_LANGS],
                                      state="readonly", width=10)
        self.cb_uilang.pack(side="left")
        self.cb_uilang.bind("<<ComboboxSelected>>", self._on_ui_lang_change)
        self._info_btn(langbox, *INFO_TIPS["uilang"]).pack(side="left", padx=(2, 0))
        ttk.Button(tbox, text="—", style="TBar.TButton", width=3, command=self._win_min).pack(side="left")
        ttk.Button(tbox, text="▢", style="TBar.TButton", width=3, command=self._win_max).pack(side="left")
        ttk.Button(tbox, text="✕", style="TBar.TButton", width=3, command=self._on_close).pack(side="left")
        for w in (hdr, lbl_title, lbl_sub):
            w.bind("<ButtonPress-1>", self._drag_start)
            w.bind("<B1-Motion>", self._drag_move)
            w.bind("<Double-Button-1>", lambda e: self._win_max())

        top = ttk.Frame(frm)
        top.pack(fill="x", pady=(3, 1))
        self.lbl_server = tk.Label(top, text=_t("○ TTS server …"), anchor="w")
        self.lbl_server.pack(side="left")
        self.v_auto = tk.BooleanVar(value=bool(self.cfg.get("auto_server", True)))
        self._auto_enabled = bool(self.cfg.get("auto_server", True))
        ttk.Checkbutton(top, text=_t("auto-start server"), variable=self.v_auto, command=self._auto_toggled).pack(side="left", padx=(8, 0))
        self._info_btn(top, *INFO_TIPS["autostart"]).pack(side="left", padx=(1, 2))
        ttk.Checkbutton(top, text=_t("Dark mode"), variable=self.v_dark, command=self._theme_toggled).pack(side="left")
        self._info_btn(top, *INFO_TIPS["dark"]).pack(side="left", padx=(1, 0))
        self.btn_server = ttk.Button(top, text=_t("Start TTS server"), command=self._server_btn_click)
        self.btn_server.pack(side="right")
        ttk.Button(top, text=_t("Setup / Models…"), command=self._setup_models).pack(side="right", padx=(0, 6))

        # voice
        v = ttk.LabelFrame(frm, text=_t("Voice"), padding=(10, 6))
        v.pack(fill="x", pady=(4, 2))
        self.v_diar = tk.BooleanVar(value=bool(self.cfg.get("speaker_voices", False)))
        self.voice_choices = list_voice_choices()
        self._voice_map = {lbl: p for lbl, p in self.voice_choices if p and p not in ("custom", "live")}
        labels = [lbl for lbl, _ in self.voice_choices]
        self.v_voice = tk.StringVar()
        self._lbl_info(v, "Voice:", *INFO_TIPS["voice"]).grid(row=0, column=0, sticky="w")
        self.cb_voice = ttk.Combobox(v, textvariable=self.v_voice, values=labels, state="readonly", width=44)
        self.cb_voice.grid(row=0, column=1, sticky="we", padx=4)
        self.cb_voice.bind("<<ComboboxSelected>>", self._on_voice_choice_change)
        vbtns = ttk.Frame(v)
        vbtns.grid(row=0, column=2, sticky="e")
        ttk.Button(vbtns, text=_t("▶ Preview voice"), command=self._preview_voice).pack(side="left")
        self.btn_clear_voices = ttk.Button(vbtns, text=_t("Clear voices"), command=self._on_clear_voices)
        self.btn_clear_voices.pack(side="left", padx=(4, 0))
        self._info_btn(vbtns, *INFO_TIPS["clearvoices"]).pack(side="left", padx=(1, 0))
        sel = self.cfg.get("voice_label") or ""
        sel = _voice_label_aliases().get(sel, sel)
        if sel in REALTIME_CLONE_SINGLE_LABELS:
            sel = self._live_single_label()          # label follows current diarization state
        if sel not in labels and sel != REALTIME_CLONE_SINGLE_LABEL:
            mode = self.cfg.get("voice_mode")
            if mode in ("clone", "custom"):
                sel = CUSTOM_VOICE_LABEL
            elif mode == "preset":
                sel = DEFAULT_VOICE_LABEL
            else:                      # live / default / unknown -> realtime clone
                sel = REALTIME_CLONE_LABEL
        self.v_voice.set(sel)
        self._refresh_voice_dropdown()
        ttk.Label(v, text=_t(VOICE_HINT), style="Hint.TLabel").grid(row=1, column=0, columnspan=3, sticky="w", pady=(3, 0))
        self.v_gender = tk.BooleanVar(value=bool(self.cfg.get("gender_match", False)))
        self.v_auto_reset = tk.BooleanVar(value=bool(self.cfg.get("auto_reset_voices", False)))
        self.v_auto_reset_s = tk.StringVar(value=str(int(round(live_auto_reset_seconds(self.cfg)))))
        self.v_auto_reset_graceful = tk.BooleanVar(value=bool(self.cfg.get("auto_reset_graceful", True)))
        # Remember diarization/auto-reset/graceful for Realtime clone (1 live speaker); display-only
        # checkboxes are unchecked+disabled while those controls do not apply.
        self._live_prefs = {
            "speaker_voices": bool(self.cfg.get("speaker_voices", False)),
            "auto_reset_voices": bool(self.cfg.get("auto_reset_voices", False)),
            "auto_reset_graceful": bool(self.cfg.get("auto_reset_graceful", True)),
        }
        vmf = ttk.Frame(v)
        vmf.grid(row=2, column=0, columnspan=3, sticky="w", pady=(3, 0))
        v_gender_box = ttk.Frame(vmf)
        v_gender_box.pack(side="left", anchor="n")
        self.chk_gender = ttk.Checkbutton(v_gender_box, text=_t("Match voice to speaker gender"), variable=self.v_gender,
                                          command=self._on_voice_mode_change)
        self.chk_gender.pack(side="left")
        self._info_btn(v_gender_box, *INFO_TIPS["gender"]).pack(side="left", padx=(1, 0))
        v_diar_box = ttk.Frame(vmf)
        v_diar_box.pack(side="left", anchor="n", padx=(16, 0))
        self.chk_diar = ttk.Checkbutton(v_diar_box, text=_t("Different voice per speaker (diarization)"),
                                        variable=self.v_diar, command=self._on_voice_mode_change)
        self.chk_diar.pack(side="left")
        self._info_btn(v_diar_box, *INFO_TIPS["diar"]).pack(side="left", padx=(1, 0))
        v_auto_stack = ttk.Frame(vmf)
        v_auto_stack.pack(side="left", anchor="n", padx=(10, 0))
        vaf_top = ttk.Frame(v_auto_stack)
        vaf_top.pack(anchor="w")
        self.chk_auto_reset = ttk.Checkbutton(vaf_top, text=_t("Auto-reset voices every"), variable=self.v_auto_reset,
                                              command=self._on_auto_reset_change)
        self.chk_auto_reset.pack(side="left")
        self.sp_auto_reset = ttk.Spinbox(vaf_top, from_=1, to=3600, increment=5, textvariable=self.v_auto_reset_s,
                                         width=6, command=self._on_auto_reset_change)
        self.sp_auto_reset.pack(side="left", padx=(4, 0))
        self.sp_auto_reset.bind("<FocusOut>", self._on_auto_reset_change)
        self.sp_auto_reset.bind("<Return>", self._on_auto_reset_change)
        ttk.Label(vaf_top, text="s", style="Hint.TLabel").pack(side="left", padx=(2, 0))
        self._info_btn(vaf_top, *INFO_TIPS["autoreset"]).pack(side="left", padx=(1, 0))
        vaf_bot = ttk.Frame(v_auto_stack)
        vaf_bot.pack(anchor="w", pady=(2, 0))
        self.chk_auto_reset_graceful = ttk.Checkbutton(vaf_bot, text=_t("Graceful reset"), variable=self.v_auto_reset_graceful,
                                                       command=self._on_auto_reset_graceful_change)
        self.chk_auto_reset_graceful.pack(side="left")
        self._info_btn(vaf_bot, *INFO_TIPS["autoresetgraceful"]).pack(side="left", padx=(1, 0))
        self._sync_voice_choice_ui()
        self._lbl_info(v, "Custom clip (3–30 s) — used when “Custom reference clip…” is selected:",
                       *INFO_TIPS["customref"], style="Hint.TLabel").grid(
                           row=3, column=0, columnspan=3, sticky="w", pady=(4, 0))
        self.v_ref = tk.StringVar(value=self.cfg["ref_path"])
        ttk.Entry(v, textvariable=self.v_ref, width=58).grid(row=4, column=0, columnspan=2, sticky="we", padx=(0, 4), pady=(2, 2))
        ttk.Button(v, text=_t("Browse…"), command=self._pick_ref).grid(row=4, column=2, sticky="e", pady=(2, 2))
        self.v_reftext = tk.StringVar(value=self.cfg["ref_text"])
        ttk.Entry(v, textvariable=self.v_reftext, width=58).grid(row=5, column=0, columnspan=2, sticky="we", padx=(0, 4))
        ttk.Label(v, text=_t("transcript (optional)"), style="Hint.TLabel").grid(row=5, column=2, sticky="w", padx=(4, 0))
        v.columnconfigure(1, weight=1)

        # audio
        a = ttk.LabelFrame(frm, text=_t("Audio"), padding=(10, 6))
        a.pack(fill="x", pady=2)
        self._lbl_info(a, "Capture mode:", *INFO_TIPS["capture"]).grid(row=0, column=0, sticky="w")
        mf = ttk.Frame(a)
        mf.grid(row=0, column=1, sticky="w", padx=2)
        self.v_mode = tk.StringVar(value=self.cfg.get("capture_mode", "app"))
        ttk.Radiobutton(mf, text=_t("System loopback"), variable=self.v_mode, value="loopback",
                        command=self._on_capture_change).pack(side="left")
        ttk.Radiobutton(mf, text=_t("App (Mute and Dub Over)"), variable=self.v_mode, value="app",
                        command=self._on_capture_change).pack(side="left", padx=(2, 0))
        ttk.Radiobutton(mf, text=_t("Microphone"), variable=self.v_mode, value="mic",
                        command=self._on_capture_change).pack(side="left", padx=(2, 0))

        self.loop_widgets = []
        self.app_widgets = []
        self.mic_widgets = []
        w = self._lbl_info(a, "Loopback device:", *INFO_TIPS["loopdev"])
        w.grid(row=1, column=0, sticky="w")
        self.loop_widgets.append(w)
        self.v_cap = tk.StringVar(value=self.cfg.get("capture", ""))
        self.cb_cap = ttk.Combobox(a, textvariable=self.v_cap, values=list(getattr(self, "cap_map", {})),
                                   state="readonly", width=56)
        self.cb_cap.grid(row=1, column=1, sticky="we", padx=4)
        self.cb_cap.bind("<<ComboboxSelected>>", self._on_capture_change)
        self.loop_widgets.append(self.cb_cap)

        w = self._lbl_info(a, "App to capture:", *INFO_TIPS["appcap"])
        w.grid(row=2, column=0, sticky="w")
        self.app_widgets.append(w)
        apid = int(self.cfg.get("app_pid") or 0)
        prev_app = getattr(self, "_app_label_snap", "") or ""
        if not prev_app and apid:
            prev_app = next((k for k, v in getattr(self, "app_map", {}).items() if v == apid), "")
        self.v_app = tk.StringVar(value=prev_app)
        self.cb_app = ttk.Combobox(a, textvariable=self.v_app, values=list(getattr(self, "app_map", {})),
                                   state="readonly", width=56)
        self.cb_app.grid(row=2, column=1, sticky="we", padx=4)
        self.cb_app.bind("<<ComboboxSelected>>", self._on_capture_change)
        self.app_widgets.append(self.cb_app)

        w = self._lbl_info(a, "Microphone:", *INFO_TIPS["micdev"])
        w.grid(row=3, column=0, sticky="w")
        self.mic_widgets.append(w)
        self.v_mic = tk.StringVar(value=self.cfg.get("mic_device", ""))
        self.cb_mic = ttk.Combobox(a, textvariable=self.v_mic, values=list(getattr(self, "mic_map", {})),
                                   state="readonly", width=56)
        self.cb_mic.grid(row=3, column=1, sticky="we", padx=4)
        self.cb_mic.bind("<<ComboboxSelected>>", self._on_capture_change)
        self.mic_widgets.append(self.cb_mic)

        self._lbl_info(a, "Play dub to:", *INFO_TIPS["dubout"]).grid(row=4, column=0, sticky="w")
        self.v_out = tk.StringVar(value=self.cfg.get("output", ""))
        self.cb_out = ttk.Combobox(a, textvariable=self.v_out, values=list(getattr(self, "out_map", {})),
                                   state="readonly", width=56)
        self.cb_out.grid(row=4, column=1, sticky="we", padx=4)
        ttk.Button(a, text=_t("Refresh"), command=self._refresh_all).grid(row=0, column=2, rowspan=5, sticky="n")

        self.v_bg = tk.BooleanVar(value=bool(self.cfg.get("keep_background", False)))
        self.bgf = ttk.Frame(a)
        self.bgf.grid(row=5, column=0, columnspan=3, sticky="w", pady=(3, 0))
        self.chk_bg = ttk.Checkbutton(self.bgf, text=_t(BG_DEMUCS_LABEL), variable=self.v_bg,
                                      command=self._on_background_change)
        self.chk_bg.pack(side="left")
        self.info_bg = self._info_btn(self.bgf, *INFO_TIPS["bg"])
        self.info_bg.pack(side="left", padx=(2, 0))
        self._update_bg_backend_ui()

        self.v_mic_guard = tk.BooleanVar(value=bool(self.cfg.get("mic_bleed_guard", False)))
        self.micf = ttk.Frame(a)
        self.micf.grid(row=5, column=0, columnspan=3, sticky="w", pady=(3, 0))
        ttk.Checkbutton(self.micf, text=_t("Mute mic while dub plays"), variable=self.v_mic_guard,
                        command=self._on_mic_guard_change).pack(side="left")
        self._info_btn(self.micf, *INFO_TIPS["micguard"]).pack(side="left", padx=(2, 0))

        self.lbl_sink_hint = ttk.Label(a, text="", style="Hint.TLabel", wraplength=740, justify="left")
        self.lbl_sink_hint.grid(row=6, column=0, columnspan=3, sticky="w", pady=(1, 0))
        self._update_capture_mode_ui()
        a.columnconfigure(1, weight=1)

        # engine
        e = ttk.LabelFrame(frm, text=_t("Engine"), padding=(10, 6))
        e.pack(fill="x", pady=2)
        top = ttk.Frame(e)
        top.pack(fill="x")
        left = ttk.Frame(top)
        left.pack(side="left", anchor="n")
        lr0 = ttk.Frame(left)
        lr0.pack(anchor="w")
        self._lbl_info(lr0, "Whisper:", *INFO_TIPS["wmodel"]).pack(side="left")
        self.v_model = tk.StringVar(value=self.cfg["model"] if self.cfg["model"] in WHISPER_INFO else "large-v3")
        self.cb_model = ttk.Combobox(lr0, textvariable=self.v_model, values=["large-v3", "medium", "small"], state="readonly", width=9)
        self.cb_model.pack(side="left", padx=4)
        self.cb_model.bind("<<ComboboxSelected>>", lambda *_: self._update_fit())
        self._lbl_info(lr0, "Source language:", *INFO_TIPS["srclang"]).pack(side="left", padx=(12, 0))
        cur_lang = str(self.cfg["lang"]).strip().upper()
        self.v_lang = tk.StringVar(value=LANG_NAMES.get(cur_lang if cur_lang in LANGS else "AUTO", "Auto"))
        self.cb_lang = ttk.Combobox(lr0, textvariable=self.v_lang, values=LANG_LABELS, state="readonly", width=11)
        self.cb_lang.pack(side="left", padx=4)
        self.cb_lang.bind("<<ComboboxSelected>>", self._on_src_lang_change)
        self.v_lang_lock = tk.BooleanVar(value=bool(self.cfg.get("lang_lock", True)))
        self.chk_lang_lock = ttk.Checkbutton(lr0, text=_t("Lock"), variable=self.v_lang_lock,
                                             command=self._on_lang_lock_change)
        self.chk_lang_lock.pack(side="left", padx=(4, 0))
        self._info_btn(lr0, *INFO_TIPS["lock"]).pack(side="left", padx=(1, 0))
        lr1 = ttk.Frame(left)
        lr1.pack(anchor="w", pady=(2, 0))
        self._lbl_info(lr1, "VAD floor:", *INFO_TIPS["vad"]).pack(side="left")
        self.v_thr = tk.DoubleVar(value=float(self.cfg["threshold"]))
        self.sc_thr = ttk.Scale(lr1, from_=0.001, to=0.03, variable=self.v_thr, length=170,
                                command=lambda *_: self._thr_label())
        self.sc_thr.pack(side="left", padx=4)
        self._bind_scale_keyboard(self.sc_thr, 0.001, self.v_thr, self._thr_label, decimals=4)
        self.lbl_thr = ttk.Label(lr1, text="")
        self.lbl_thr.pack(side="left")
        self._thr_label()
        self._thr_logged = float(self.cfg.get("threshold", 0.003))
        # right column: Max chunk on top, Silence gap directly beneath (spinboxes aligned)
        right = ttk.Frame(top)
        right.pack(side="left", anchor="n", padx=(14, 0))
        self._lbl_info(right, "Max chunk (s):", *INFO_TIPS["maxseg"]).grid(row=0, column=0, sticky="w")
        self.v_maxseg = tk.StringVar(value=str(self.cfg["maxseg"]))
        self.sp_maxseg = ttk.Spinbox(right, from_=2, to=15, increment=1, textvariable=self.v_maxseg,
                                     width=4, command=self._on_maxseg_change)
        self.sp_maxseg.grid(row=0, column=1, sticky="w", padx=(4, 0))
        self.sp_maxseg.bind("<FocusOut>", self._on_maxseg_change)
        self.sp_maxseg.bind("<Return>", self._on_maxseg_change)
        rampbox = ttk.Frame(right)
        rampbox.grid(row=0, column=2, sticky="w", padx=(10, 0))
        self.v_ramp_up = tk.BooleanVar(value=bool(self.cfg.get("ramp_up", True)))
        self.chk_ramp_up = ttk.Checkbutton(rampbox, text=_t("Ramp up"), variable=self.v_ramp_up,
                                           command=self._on_ramp_up_toggle)
        self.chk_ramp_up.pack(side="left")
        self._info_btn(rampbox, *INFO_TIPS["rampup"]).pack(side="left", padx=(1, 0))
        self.v_ramp_after_music = tk.BooleanVar(value=bool(self.cfg.get("ramp_up_after_music", True)))
        self.chk_ramp_after_music = ttk.Checkbutton(
            rampbox, text=_t("Post Silence"), variable=self.v_ramp_after_music,
            command=self._on_ramp_after_music_toggle)
        self.chk_ramp_after_music.pack(side="left", padx=(8, 0))
        self._info_btn(rampbox, *INFO_TIPS["aftermusic"]).pack(side="left", padx=(1, 0))
        self._update_chunk_ramp_ui()
        self._lbl_info(right, "Silence gap (s):", *INFO_TIPS["silence"]).grid(row=1, column=0, sticky="w", pady=(4, 0))
        self.v_silence = tk.StringVar(value=str(self.cfg["silence"]))
        self.sp_silence = ttk.Spinbox(right, from_=0.2, to=2.0, increment=0.1, textvariable=self.v_silence,
                                      width=4, command=self._on_silence_change)
        self.sp_silence.grid(row=1, column=1, sticky="w", padx=(4, 0), pady=(2, 0))
        self.sp_silence.bind("<FocusOut>", self._on_silence_change)
        self.sp_silence.bind("<Return>", self._on_silence_change)
        ovbox = ttk.Frame(right)
        ovbox.grid(row=1, column=2, sticky="w", padx=(10, 0), pady=(4, 0))
        self.v_overlap_on = tk.BooleanVar(value=bool(self.cfg.get("use_overlap", True)))
        self.chk_overlap = ttk.Checkbutton(ovbox, text=_t("Overlap (s):"), variable=self.v_overlap_on,
                                           command=self._on_overlap_toggle)
        self.chk_overlap.pack(side="left")
        self.v_overlap = tk.StringVar(value=f"{chunk_overlap_seconds(self.cfg):g}")
        self.sp_overlap = ttk.Spinbox(ovbox, from_=0.1, to=0.85, increment=0.05, textvariable=self.v_overlap,
                                      width=4, command=self._on_overlap_change)
        self.sp_overlap.pack(side="left", padx=(4, 0))
        self.sp_overlap.bind("<FocusOut>", self._on_overlap_change)
        self.sp_overlap.bind("<Return>", self._on_overlap_change)
        self._info_btn(ovbox, *INFO_TIPS["overlap"]).pack(side="left", padx=(1, 0))
        self._sync_overlap_ui()
        r2 = ttk.Frame(e)
        r2.pack(anchor="w", fill="x", pady=(3, 0))
        self._lbl_info(r2, "Target language:", *INFO_TIPS["target"]).pack(side="left")
        cur_t = str(self.cfg.get("target_lang") or "auto").lower()
        cur_tlbl = AUTO_TARGET_LABEL if cur_t == "auto" else next((lbl for code, lbl, _ in TARGET_LANGS if code == cur_t), "English")
        self.v_target = tk.StringVar(value=_ui_target_label(cur_tlbl))
        self.cb_target = ttk.Combobox(r2, textvariable=self.v_target,
                                      values=[_ui_target_label(l) for l in TARGET_LABEL_VALUES],
                                      state="readonly", width=18 if current_ui_lang() != "en" else 15)
        self.cb_target.pack(side="left", padx=4)
        self.cb_target.bind("<<ComboboxSelected>>", self._on_target_change)
        self.lbl_target_hint = ttk.Label(r2, text=_t(TARGET_HINT_EN),
                                         style="Hint.TLabel", justify="left")
        self.lbl_target_hint.pack(side="left", padx=(8, 0), fill="x", expand=True)

        def _fit_target_hint(_e=None):
            try:
                avail = max(160, int(r2.winfo_width()) - self.lbl_target_hint.winfo_x() - 6)
                if int(float(self.lbl_target_hint.cget("wraplength") or 0)) != avail:
                    self.lbl_target_hint.configure(wraplength=avail)
            except Exception:
                pass

        r2.bind("<Configure>", _fit_target_hint, add="+")
        self.after_idle(_fit_target_hint)

        colf = ttk.Frame(e)
        colf.pack(anchor="w", fill="x", pady=(2, 0))
        self.v_english_mt = tk.BooleanVar(value=bool(self.cfg.get("english_via_mt", True)))
        self.chk_english_mt = ttk.Checkbutton(colf, text=_t("Hy-MT3 for English"),
                                              variable=self.v_english_mt, command=self._on_english_mt_toggle)
        self.chk_english_mt.pack(side="left")
        self._info_btn(colf, *INFO_TIPS["englishmt"]).pack(side="left", padx=(1, 0))
        self.v_mt_same_lang_bypass = tk.BooleanVar(
            value=same_lang_bypass_mode(self.cfg.get("mt_same_lang_bypass", "off")) != "off")
        self.chk_mt_same_lang_bypass = ttk.Checkbutton(
            colf, text=_t("Bypass on target language"), variable=self.v_mt_same_lang_bypass,
            command=self._on_mt_same_lang_bypass_toggle)
        self.chk_mt_same_lang_bypass.pack(side="left", padx=(16, 0))
        self._info_btn(colf, *INFO_TIPS["samebypass"]).pack(side="left", padx=(1, 0))
        mgrow = ttk.Frame(e)
        mgrow.pack(anchor="w", fill="x", pady=(2, 0))
        self.v_music_passthrough = tk.BooleanVar(value=bool(self.cfg.get("music_passthrough", False)))
        self.chk_music_passthrough = ttk.Checkbutton(
            mgrow, text=_t("Pass through music"), variable=self.v_music_passthrough,
            command=self._on_music_passthrough_toggle)
        self.chk_music_passthrough.pack(side="left")
        self._info_btn(mgrow, *INFO_TIPS["musicpass"]).pack(side="left", padx=(1, 0))
        self._music_ramp_pref = bool(self.cfg.get("music_ramp_enabled", False))
        self.v_music_ramp = tk.BooleanVar(
            value=bool(self._music_ramp_pref and self.cfg.get("music_passthrough", False)))
        self.chk_music_ramp = ttk.Checkbutton(
            mgrow, text=_t("Ramp up music"), variable=self.v_music_ramp,
            command=self._on_music_ramp_toggle)
        self.chk_music_ramp.pack(side="left", padx=(14, 0))
        self._info_btn(mgrow, *INFO_TIPS["musicramp"]).pack(side="left", padx=(1, 0))
        self.lbl_music_ramp_start_title = ttk.Label(mgrow, text=_t("Start %:"))
        self.lbl_music_ramp_start_title.pack(side="left", padx=(8, 0))
        start_pct = int(round(float(self.cfg.get("music_ramp_start_percent", 10))))
        self.v_music_ramp_start = tk.DoubleVar(value=float(start_pct))
        self.sc_music_ramp_start = ttk.Scale(
            mgrow, from_=0, to=100, variable=self.v_music_ramp_start, length=90,
            command=self._on_music_ramp_start_change)
        self.sc_music_ramp_start.pack(side="left", padx=(2, 0))
        self.sc_music_ramp_start.bind("<ButtonRelease-1>", lambda *_: self._save_cfg())
        self.lbl_music_ramp_start = ttk.Label(mgrow, text=f"{start_pct}%", width=4)
        self.lbl_music_ramp_start.pack(side="left")
        self.lbl_music_ramp_hold_title = ttk.Label(mgrow, text=_t("Hold (s):"))
        self.lbl_music_ramp_hold_title.pack(side="left", padx=(8, 0))
        hold_s = float(self.cfg.get("music_ramp_hold_seconds", 15.0))
        self.v_music_ramp_hold = tk.StringVar(value=f"{hold_s:g}")
        self.sp_music_ramp_hold = ttk.Spinbox(
            mgrow, from_=0, to=120, increment=0.5, textvariable=self.v_music_ramp_hold,
            width=4, command=self._on_music_ramp_hold_change)
        self.sp_music_ramp_hold.pack(side="left")
        self.sp_music_ramp_hold.bind("<FocusOut>", self._on_music_ramp_hold_change)
        self.sp_music_ramp_hold.bind("<Return>", self._on_music_ramp_hold_change)
        self.lbl_music_ramp_seconds_title = ttk.Label(mgrow, text=_t("Ramp (s):"))
        # (Ramp (s) title sits before the spinbox below)
        self.lbl_music_ramp_seconds_title.pack(side="left", padx=(8, 0))
        ramp_seconds = float(self.cfg.get("music_ramp_seconds", 2.0))
        self.v_music_ramp_seconds = tk.StringVar(value=f"{ramp_seconds:g}")
        self.sp_music_ramp_seconds = ttk.Spinbox(
            mgrow, from_=0.1, to=8.0, increment=0.1, textvariable=self.v_music_ramp_seconds,
            width=4, command=self._on_music_ramp_seconds_change)
        self.sp_music_ramp_seconds.pack(side="left")
        self.sp_music_ramp_seconds.bind("<FocusOut>", self._on_music_ramp_seconds_change)
        self.sp_music_ramp_seconds.bind("<Return>", self._on_music_ramp_seconds_change)
        self._update_music_ramp_ui()
        self.v_collapse = tk.BooleanVar(value=bool(self.cfg.get("collapse_repeats", True)))
        ttk.Checkbutton(colf, text=_t("Collapse repeated text (Whisper loop guard)"), variable=self.v_collapse,
                        command=self._on_collapse_change).pack(side="left", padx=(16, 0))
        self._info_btn(colf, *INFO_TIPS["collapse"]).pack(side="left", padx=(2, 0))
        self.v_warmup = tk.BooleanVar(value=bool(self.cfg.get("warmup_whisper", True)))
        self.chk_warmup = ttk.Checkbutton(colf, text=_t("Warm up Whisper"), variable=self.v_warmup,
                                          command=self._on_warmup_toggle)
        self.chk_warmup.pack(side="left", padx=(16, 0))
        self._info_btn(colf, *INFO_TIPS["warmup"]).pack(side="left", padx=(1, 0))
        eng_bottom = ttk.Frame(e)
        eng_bottom.pack(fill="x", pady=(2, 0))
        self.lbl_engine_info = ttk.Label(eng_bottom, text="", style="Hint.TLabel")
        self.lbl_engine_info.pack(side="left", anchor="w")
        self.btn_reset_defaults = ttk.Button(eng_bottom, text=_t("Reset to defaults"),
                                             command=self._on_reset_defaults)
        self.btn_reset_defaults.pack(side="right")
        self._update_fit()
        self._update_lang_lock_state()

        # controls: Start/Stop button with status to its right, Record output underneath
        bar = ttk.Frame(frm)
        bar.pack(fill="x", pady=(4, 2))
        leftbar = ttk.Frame(bar)
        leftbar.pack(side="left", anchor="n")
        ctrl = ttk.Frame(leftbar)
        ctrl.grid(row=0, column=0, sticky="w")
        self.btn_toggle = ttk.Button(ctrl, text=_t("▶  Start dubbing"), command=self._toggle, style="Accent.TButton")
        self.btn_toggle.pack(side="left")
        self.lbl_state = ttk.Label(ctrl, text=_t("idle"))
        self.lbl_state.pack(side="left", padx=(10, 0))
        self._record_mode_disp_to_key = {
            _t("Record off"): "off",
            _t("Record output"): "output",
            _t("What you Hear"): "hear",
        }
        self._record_mode_key_to_disp = {v: k for k, v in self._record_mode_disp_to_key.items()}
        cur_record_mode = record_mode_value(self.cfg.get("record_mode", "off"))
        self.v_record_mode = tk.StringVar(value=self._record_mode_key_to_disp.get(cur_record_mode, _t("Record off")))
        byrow = ttk.Frame(leftbar)
        byrow.grid(row=1, column=0, sticky="w", pady=(2, 0))
        self.v_raw_bypass = tk.BooleanVar(value=bool(self.cfg.get("raw_bypass", False)))
        self.chk_raw_bypass = ttk.Checkbutton(
            byrow, text=_t("Bypass"), variable=self.v_raw_bypass,
            command=self._on_raw_bypass_toggle)
        self.chk_raw_bypass.pack(side="left")
        self._info_btn(byrow, *INFO_TIPS["rawbypass"]).pack(side="left", padx=(1, 0))
        self._update_raw_bypass_ui()
        recrow = ttk.Frame(leftbar)
        recrow.grid(row=2, column=0, sticky="w", pady=(2, 0))
        self.cb_record_mode = ttk.Combobox(
            recrow, textvariable=self.v_record_mode, state="readonly", width=17,
            values=[self._record_mode_key_to_disp[k] for k in ("off", "output", "hear")])
        self.cb_record_mode.bind("<<ComboboxSelected>>", self._on_record_mode_change)
        self.cb_record_mode.pack(side="left")
        self._info_btn(recrow, *INFO_TIPS["recordmode"]).pack(side="left", padx=(1, 0))
        # voice level meter with the volume slider directly beneath it: meter and slider share the same
        # grid column (identical left/right edges, 230 px); "Vol 100%" sits to the left, outside the meter
        right = ttk.Frame(bar)
        right.pack(side="right")
        right.columnconfigure(1, minsize=230, weight=1)
        self.meter = ttk.Progressbar(right, length=230, maximum=100)
        self.meter.grid(row=0, column=1, sticky="we")
        txt = ttk.Frame(right)
        txt.grid(row=1, column=0, sticky="e", padx=(0, 6), pady=(2, 0))
        ttk.Label(txt, text=_t("Vol"), style="Hint.TLabel").pack(side="left")
        self._info_btn(txt, *INFO_TIPS["vol"]).pack(side="left", padx=(1, 0))
        self.lbl_volume = ttk.Label(txt, text="", width=6, anchor="e")
        self.lbl_volume.pack(side="left", padx=(4, 0))
        self.v_volume = tk.DoubleVar(value=float(self.cfg.get("volume", 100)))
        self.sc_vol = ttk.Scale(right, from_=0, to=100, variable=self.v_volume, length=1,
                                command=self._on_volume)
        self.sc_vol.grid(row=1, column=1, sticky="we", pady=(2, 0))
        self._bind_scale_keyboard(self.sc_vol, 1.0, self.v_volume, self._on_volume, decimals=0)
        txt_bg = ttk.Frame(right)
        txt_bg.grid(row=2, column=0, sticky="e", padx=(0, 6), pady=(2, 0))
        ttk.Label(txt_bg, text=_t("Bg"), style="Hint.TLabel").pack(side="left")
        self._info_btn(txt_bg, *INFO_TIPS["bgvol"]).pack(side="left", padx=(1, 0))
        self.lbl_bgvol = ttk.Label(txt_bg, text="", width=6, anchor="e")
        self.lbl_bgvol.pack(side="left", padx=(4, 0))
        self.v_bgvol = tk.DoubleVar(value=float(self.cfg.get("background_volume", 100)))
        self.sc_bgvol = ttk.Scale(right, from_=0, to=100, variable=self.v_bgvol, length=1,
                                  command=self._on_bg_volume)
        self.sc_bgvol.grid(row=2, column=1, sticky="we", pady=(2, 0))
        self._bind_scale_keyboard(self.sc_bgvol, 1.0, self.v_bgvol, self._on_bg_volume, decimals=0)
        txt_sp = ttk.Frame(right)
        txt_sp.grid(row=3, column=0, sticky="e", padx=(0, 6), pady=(2, 0))
        ttk.Label(txt_sp, text=_t("Speed"), style="Hint.TLabel").pack(side="left")
        self._info_btn(txt_sp, *INFO_TIPS["speed"]).pack(side="left", padx=(1, 0))
        self.lbl_speed = ttk.Label(txt_sp, text="", width=6, anchor="e")
        self.lbl_speed.pack(side="left", padx=(4, 0))
        sp_box = ttk.Frame(right)
        sp_box.grid(row=3, column=1, sticky="w", pady=(2, 0))
        self.v_speed = tk.StringVar(value=f"{clamp_playback_speed(self.cfg.get('playback_speed', DEFAULT_SPEED)):.3f}")
        self.v_speed.trace_add("write", lambda *_: self._speed_label())
        self.sp_speed = ttk.Spinbox(sp_box, from_=SPEED_MIN, to=SPEED_MAX, increment=SPEED_STEP,
                                    width=6, textvariable=self.v_speed, command=self._on_speed_change)
        self.sp_speed.pack(side="left")
        self.sp_speed.bind("<FocusOut>", self._on_speed_change)
        self.sp_speed.bind("<Return>", self._on_speed_change)
        ttk.Label(sp_box, text="×", style="Hint.TLabel").pack(side="left", padx=(2, 0))
        self._vol_label()
        self._speed_label()

        # log + footer (update controls left, resize grip right)
        lg = ttk.Frame(frm)
        foot = ttk.Frame(frm)
        foot.pack(side="bottom", fill="x")
        self.lbl_update = ttk.Label(foot, text=_t("Updates: idle"), style="Hint.TLabel", anchor="w")
        self.lbl_update.pack(side="left")
        self.btn_update = ttk.Button(foot, text=_t("Check for updates"), command=self._on_update_click)
        self.btn_update.pack(side="left", padx=(6, 0))
        self.btn_changelog = ttk.Button(foot, text=_t("Changelog"), command=self._on_changelog_click)
        self.btn_changelog.pack(side="left", padx=(4, 0))
        self.v_auto_update = tk.BooleanVar(value=bool(self.cfg.get("auto_update", False)))
        ttk.Checkbutton(foot, text=_t("Auto-update"), variable=self.v_auto_update,
                        command=self._on_auto_update_toggle).pack(side="left", padx=(10, 0))
        self._info_btn(foot, *INFO_TIPS["updates"]).pack(side="left", padx=(1, 0))
        self.v_log_to_file = tk.BooleanVar(value=bool(self.cfg.get("log_to_file", False)))
        self.chk_log_to_file = ttk.Checkbutton(foot, text=_t("Log to file"), variable=self.v_log_to_file,
                                               command=self._on_log_to_file_toggle)
        self.chk_log_to_file.pack(side="left", padx=(10, 0))
        self._info_btn(foot, *INFO_TIPS["logfile"]).pack(side="left", padx=(1, 0))
        self.v_verbose = tk.BooleanVar(value=bool(self.cfg.get("verbose_log", False)))
        self.chk_verbose = ttk.Checkbutton(foot, text=_t("Verbose"), variable=self.v_verbose,
                                           command=self._on_verbose_toggle)
        self.chk_verbose.pack(side="left", padx=(10, 0))
        self.grip = ttk.Label(foot, text="◢", style="Hint.TLabel", cursor="size_nw_se" if IS_WIN else "sizing")
        self.grip.pack(side="right")
        self.grip.bind("<ButtonPress-1>", self._resize_start)
        self.grip.bind("<B1-Motion>", self._resize_drag)
        _ver = app_version()
        self.lbl_version = ttk.Label(foot, text=(f"v{_ver}" if _ver else ""), style="Hint.TLabel")
        self.lbl_version.pack(side="right", padx=(0, 6))
        self.lbl_git = ttk.Label(foot, text="GitHub ↗", style="Hint.TLabel", cursor="hand2")
        self.lbl_git.pack(side="right", padx=(0, 8))
        self.lbl_git.bind("<Button-1>", self._on_repo_link_click)
        lg.pack(fill="both", expand=True)
        logbar = ttk.Frame(lg)
        logbar.pack(side="bottom", fill="x", pady=(2, 0))
        self.btn_clear_log = ttk.Button(logbar, text=_t("Clear"), width=8, command=self._on_clear_log)
        self.btn_clear_log.pack(side="right")
        logwrap = ttk.Frame(lg)
        logwrap.pack(side="top", fill="both", expand=True)
        self.txt = tk.Text(logwrap, height=10, state="disabled", wrap="word", font=(MONO_FAMILY, 9))
        sb = ttk.Scrollbar(logwrap, command=self.txt.yview)
        self.txt.configure(yscrollcommand=sb.set)
        self.txt.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        self._apply_ui_min_size(fit=True)

    def _update_capture_mode_ui(self, *_):
        """Show only the input-device row and mode options relevant to the selected capture mode."""
        try:
            mode = (self.v_mode.get() or "loopback").strip().lower()
            def show(w, on):
                try:
                    (w.grid() if on else w.grid_remove())
                except Exception:
                    pass
            for w in getattr(self, "loop_widgets", ()):
                show(w, mode == "loopback")
            for w in getattr(self, "app_widgets", ()):
                show(w, mode == "app")
            for w in getattr(self, "mic_widgets", ()):
                show(w, mode == "mic")
            show(self.bgf, mode == "app")
            show(self.micf, mode == "mic")
            self._update_sink_hint()
            self._update_raw_bypass_ui()
        except Exception:
            pass

    def _update_raw_bypass_ui(self, *_):
        """Bypass is App-mode only; grey it out and clear it when another capture mode is selected."""
        try:
            app = (self.v_mode.get() or "").strip().lower() == "app"
            w = getattr(self, "chk_raw_bypass", None)
            if w is not None:
                w.state(["!disabled"] if app else ["disabled"])
            v = getattr(self, "v_raw_bypass", None)
            if v is not None and not app and bool(v.get()):
                v.set(False)
                self.cfg["raw_bypass"] = False
                if self.engine is not None:
                    self.engine.set_raw_bypass(False)
        except Exception:
            pass

    def _update_sink_hint(self):
        try:
            mode = (self.v_mode.get() or "loopback").strip().lower()
            if mode == "mic":
                self.lbl_sink_hint.config(
                    text=_t("Microphone mode: use headphones or a virtual output in Play dub to so the mic does not hear the dub."))
                return
            if mode != "app":
                self.lbl_sink_hint.config(text="")
                return
            if IS_WIN:
                d = find_silent_sink()
                if d is not None:
                    s = _t("App mode: original audio → silent sink '{name}' while dubbing — you hear only the dub."
                           ).format(name=d.FriendlyName)
                else:
                    s = _t("App mode: no silent sink found — install VB-CABLE (free, vb-audio.com/Cable) or "
                           "Voicemeeter, or use System loopback.")
            else:
                s = _t("App mode: the app's stream → private silent OpenDub sink — you hear only the dub.")
            self.lbl_sink_hint.config(text=s)
        except Exception:
            pass

    def _vol_label(self):
        try:
            self.lbl_volume.config(text=f"{int(round(float(self.v_volume.get())))}%")
        except Exception:
            pass
        try:
            self.lbl_bgvol.config(text=f"{int(round(float(self.v_bgvol.get())))}%")
        except Exception:
            pass

    def _on_volume(self, *_):
        """Dub volume slider: update the label and the live engine (if dubbing) immediately."""
        self._vol_label()
        if self.engine is not None:
            try:
                self.engine.set_volume(self.v_volume.get())
            except Exception:
                pass

    def _on_bg_volume(self, *_):
        """Background bed volume slider: update the label and the live engine immediately."""
        self._vol_label()
        if self.engine is not None:
            try:
                self.engine.set_bed_volume(self.v_bgvol.get())
            except Exception:
                pass

    def _speed_label(self, *_):
        """Show playback speed as a percentage derived from the spinner value."""
        try:
            raw = float(str(self.v_speed.get()).strip().replace(",", "."))
            val = clamp_playback_speed(raw)
            text = f"{val * 100.0:.1f}%"
        except Exception:
            return
        try:
            self.lbl_speed.config(text=text)
        except Exception:
            pass

    def _on_speed_change(self, *_):
        """Playback speed spinner: clamp, quantize to 0.025, save, apply to live engine."""
        try:
            cur = clamp_playback_speed(self.cfg.get("playback_speed", DEFAULT_SPEED))
        except Exception:
            cur = DEFAULT_SPEED
        val = clamp_playback_speed(self.v_speed.get(), default=cur)
        self.v_speed.set(f"{val:.3f}")
        self._speed_label()
        if abs(val - cur) < 1e-9:
            return
        self.cfg["playback_speed"] = val
        if self.engine is not None:
            try:
                self.engine.set_speed(val)
            except Exception:
                pass
        self._ui_log(f"playback speed: {val:.3f}× (pitch preserved; applies from the next chunk)")
        self._save_cfg()

    def _thr_label(self, *_):
        """VAD floor slider: update label and live engine immediately; save/log after settling."""
        try:
            v = round(max(0.001, min(0.03, float(self.v_thr.get()))), 4)
        except Exception:
            return
        try:
            self.lbl_thr.config(text=f"{v:.3f}")
        except Exception:
            pass
        self.cfg["threshold"] = v
        if self.engine is not None:
            try:
                self.engine.set_threshold(v)
            except Exception:
                pass
        try:
            if getattr(self, "_thr_save_job", None):
                self.after_cancel(self._thr_save_job)
            self._thr_save_job = self.after(350, self._commit_threshold)
        except Exception:
            self._commit_threshold()

    def _commit_threshold(self):
        self._thr_save_job = None
        try:
            v = round(max(0.001, min(0.03, float(self.v_thr.get()))), 4)
        except Exception:
            return
        if abs(v - float(getattr(self, "_thr_logged", self.cfg.get("threshold", v)))) < 1e-9:
            return
        self._thr_logged = v
        self._ui_log(f"VAD floor: {v:.4f} — applies live from the next block"
                     if self.engine is not None else f"VAD floor: {v:.4f} (applies on next dub)")
        self._save_cfg()

    def _update_fit(self, *a):
        try:
            vram, ram = getattr(self, "hw", (None, None))
            m = self.v_model.get()
            info = WHISPER_INFO.get(m, WHISPER_INFO["large-v3"])
            parts = [_t("GPU {v} GB VRAM").format(v=f"{vram / 1024:.0f}") if vram else _t("no NVIDIA GPU detected")]
            if ram:
                parts.append(_t("RAM {r} GB").format(r=f"{ram / 1024:.0f}"))
            if vram is None:
                fit = _t("needs an NVIDIA GPU for real-time (CPU-only works but is slow)")
            elif vram >= info["vram"]:
                fit = _t("fits ✓")
            else:
                fit = _t("tight — may fall back to CPU")
            self.lbl_engine_info.config(
                text=_t("{parts}   |   whisper {m}: {dl} download, needs ~{v} GB VRAM ({note}) → {fit}").format(
                    parts=" · ".join(parts), m=m, dl=info["dl"], v=f"{info['vram'] / 1024:.0f}",
                    note=info["note"], fit=fit))
        except Exception:
            pass

    # ---------- helpers ----------
    def _ui_log(self, s):
        self.ui_q.put(("log", s))

    def _log_swallowed(self, where, exc):
        seen = getattr(self, "_swallowed_seen", None)
        if seen is None:
            seen = set()
            self._swallowed_seen = seen
        log_swallowed_once(seen, self._ui_log, where, exc)

    def _log_at_bottom(self):
        """True when the log view is already at (or effectively at) the bottom."""
        try:
            return float(self.txt.yview()[1]) >= 0.999
        except Exception:
            return True

    @staticmethod
    def _is_verbose_log_line(stamped) -> bool:
        """Diagnostic lines that are always stored/logged but shown in the UI only in Verbose mode."""
        s = str(stamped)
        return ("auto language candidate:" in s or "music gate window:" in s
                or "music gate duck:" in s or "harmochrono window:" in s)

    def _show_log_line(self, stamped) -> bool:
        return bool(self.cfg.get("verbose_log", False)) or not self._is_verbose_log_line(stamped)

    def _insert_log_line(self, stamped):
        at_bottom = self._log_at_bottom()
        top_index = None
        if not at_bottom:
            try:
                top_index = self.txt.index("@0,0")
            except Exception:
                top_index = None
        self.txt.configure(state="normal")
        self.txt.insert("end", stamped + "\n")
        if at_bottom:
            self.txt.see("end")
        elif top_index is not None:
            try:
                self.txt.yview(top_index)      # keep user's scrolled-up position while new lines arrive
            except Exception:
                pass
        self.txt.configure(state="disabled")

    def _refresh_log_view(self):
        """Redraw the visible log from the session buffer using the current Verbose filter."""
        try:
            with self._log_lock:
                lines = [ln for ln in self._session_log if self._show_log_line(ln)]
        except Exception:
            lines = []
        try:
            self.txt.configure(state="normal")
            self.txt.delete("1.0", "end")
            if lines:
                self.txt.insert("end", "\n".join(lines) + "\n")
            self.txt.see("end")
            self.txt.configure(state="disabled")
        except Exception:
            pass

    def _append_log(self, line):
        stamped = time.strftime("%H:%M:%S ") + str(line)
        # Always persist every line (including hidden verbose diagnostics) in the session buffer and
        # log file; only the visible log honors the Verbose filter.
        try:
            with self._log_lock:
                self._session_log.append(stamped)
                if len(self._session_log) > 6000:
                    del self._session_log[:-4000]
                if self._log_fh is None and bool(self.cfg.get("log_to_file", False)):
                    self._open_log_file()          # dumps the whole current session, incl. hidden lines
                elif self._log_fh is not None:
                    self._log_fh.write(stamped + "\n")
                    self._log_fh.flush()
        except Exception:
            try:
                if self._log_fh is not None:
                    self._log_fh.close()
            except Exception:
                pass
            self._log_fh = None
            self._log_path = ""
        if self._show_log_line(stamped):
            self._insert_log_line(stamped)

    def _on_clear_log(self):
        """Clear the visible log box and in-memory session buffer (open log files keep prior lines)."""
        try:
            self.txt.configure(state="normal")
            self.txt.delete("1.0", "end")
            self.txt.configure(state="disabled")
        except Exception:
            pass
        try:
            with self._log_lock:
                self._session_log.clear()
        except Exception:
            pass

    def _open_log_file(self):
        """Create this session's log file under logs/ and flush the current session log into it."""
        with self._log_lock:
            if self._log_fh is not None:
                return True
            try:
                LOGS_DIR.mkdir(parents=True, exist_ok=True)
                ver = app_version() or "unknown"
                stamp = time.strftime("%Y%m%d-%H%M%S")
                path = LOGS_DIR / f"OpenDub-v{ver}-{stamp}.log"
                n = 1
                while path.exists():
                    path = LOGS_DIR / f"OpenDub-v{ver}-{stamp}-{n}.log"
                    n += 1
                fh = open(path, "a", encoding="utf-8", newline="\n")
                fh.write(f"OpenDub v{ver} session log\n")
                fh.write(f"Started: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                fh.write(f"App folder: {ROOT}\n")
                fh.write(f"Python: {sys.version.split()[0]} ({sys.platform})\n")
                build = ROOT / ".opendub-build.json"
                if build.is_file():
                    try:
                        info = json.loads(build.read_text(encoding="utf-8"))
                        parts = [f"{k}={info[k]}" for k in ("source_repo", "commit", "branch", "dirty", "synced_at")
                                 if info.get(k) not in (None, "")]
                        if parts:
                            fh.write("Build: " + ", ".join(parts) + "\n")
                    except Exception:
                        pass
                fh.write("-" * 60 + "\n")
                for ln in self._session_log:
                    fh.write(ln + "\n")
                fh.flush()
                self._log_fh = fh
                self._log_path = str(path)
                self._prune_logs()
                return True
            except Exception as e:
                self._log_fh = None
                self._log_path = ""
                try:
                    self._ui_log(f"log file error: {_short_err(e)}")
                except Exception:
                    pass
                return False

    def _prune_logs(self):
        """Keep only the newest LOG_KEEP session logs in logs/."""
        try:
            files = sorted(LOGS_DIR.glob("OpenDub-v*.log"), key=lambda p: p.stat().st_mtime, reverse=True)
            for old in files[LOG_KEEP:]:
                try:
                    old.unlink()
                except Exception:
                    pass
        except Exception as e:
            self._log_swallowed("prune log files", e)

    def _on_log_to_file_toggle(self, *_):
        """Log to file checkbox: start/stop session logging immediately and save the preference."""
        enabled = bool(self.v_log_to_file.get())
        self.cfg["log_to_file"] = enabled
        if enabled:
            if self._open_log_file():
                self._ui_log(f"log to file: on — {self._log_path}")
            else:
                self.v_log_to_file.set(False)
                self.cfg["log_to_file"] = False
        else:
            with self._log_lock:
                if self._log_fh is not None:
                    try:
                        self._log_fh.write(time.strftime("%H:%M:%S ") + "log to file: off\n")
                        self._log_fh.flush()
                        self._log_fh.close()
                    except Exception:
                        pass
                    self._log_fh = None
                    self._log_path = ""
            self._ui_log("log to file: off")
        self._save_cfg()

    def _recording_meta(self, cfg=None):
        c = cfg or self.cfg
        return {
            "app": "OpenDub",
            "version": app_version(),
            "model": c.get("model", ""),
            "source_lang": c.get("lang", ""),
            "target_lang": c.get("target_lang", ""),
            "voice_label": c.get("voice_label", ""),
            "capture_mode": c.get("capture_mode", ""),
            "capture": c.get("capture", ""),
            "app_pid": int(c.get("app_pid") or 0),
            "output": c.get("output", ""),
            "volume": int(c.get("volume", 100) or 0),
            "playback_speed": clamp_playback_speed(c.get("playback_speed", DEFAULT_SPEED)),
            "keep_background": bool(c.get("keep_background", False)),
            "record_mode": record_mode_value(c.get("record_mode", "off")),
        }

    def _on_raw_bypass_toggle(self, *_):
        """App-mode raw bypass: hear selected app's original audio at Vol %, no effects; models stay loaded."""
        want = bool(self.v_raw_bypass.get())
        mode = (self.v_mode.get() or "").strip().lower()
        if want and mode != "app":
            try:
                self.v_raw_bypass.set(False)
            except Exception:
                pass
            self.cfg["raw_bypass"] = False
            self._ui_log("bypass: App mode only — switch Capture mode to App")
            self._save_cfg()
            return
        self.cfg["raw_bypass"] = want
        if self.engine is not None:
            try:
                self.engine.set_raw_bypass(want)
            except Exception:
                pass
        if want:
            self._ui_log("bypass: on — hearing the selected app's original audio at Vol % only "
                         "(no dubbing/effects); Whisper/Hy-MT3/TTS/Demucs stay loaded and muted")
        else:
            self._ui_log("bypass: off — normal dubbing resumed")
        self._save_cfg()

    def _record_mode_ui_key(self) -> str:
        try:
            return self._record_mode_disp_to_key.get(self.v_record_mode.get(), "off")
        except Exception:
            return "off"

    def _early_output_device(self, p, want):
        """Pick the playback device for pre-engine What you Hear loopback capture."""
        wasapi = p.get_host_api_info_by_type(pa.paWASAPI)["index"]
        want = (want or "").strip()
        if want:
            for i in range(p.get_device_count()):
                d = p.get_device_info_by_index(i)
                if (d.get("hostApi") == wasapi and d.get("maxOutputChannels", 0) >= 1
                        and not d.get("isLoopbackDevice", False) and d["name"] == want):
                    return d
        for i in range(p.get_device_count()):
            d = p.get_device_info_by_index(i)
            if (d.get("hostApi") == wasapi and d.get("maxOutputChannels", 0) >= 1
                    and not d.get("isLoopbackDevice", False) and "Speakers" in d["name"]):
                return d
        try:
            return p.get_default_output_device_info()
        except Exception:
            return None

    def _early_hear_worker(self, output_name, stop_ev):
        """Pre-engine What you Hear: record the selected playback device immediately on Start click."""
        if not IS_WIN:
            return
        p = stream = None
        try:
            p = pa.PyAudio()
            dev = self._early_output_device(p, output_name)
            if dev is None:
                raise RuntimeError("no output device found")
            lb = DubEngine._find_output_loopback(p, dev)
            if lb is None:
                raise RuntimeError(f"no loopback for output device '{dev.get('name')}'")
            sr = int(lb["defaultSampleRate"])
            ch = max(1, int(lb.get("maxInputChannels") or 2))
            stream = p.open(format=pa.paFloat32, channels=ch, rate=sr, input=True,
                            input_device_index=lb["index"], frames_per_buffer=1024)
            self._ui_log(f"what you hear: capturing output loopback ({lb['name']}, {sr} Hz x{ch})")
            while not stop_ev.is_set():
                if record_mode_value(self.cfg.get("record_mode", "off")) != "hear":
                    break
                raw = stream.read(1024, exception_on_overflow=False)
                x = np.frombuffer(raw, dtype=np.float32).reshape(-1, ch).mean(axis=1)
                self._output_recorder.feed(x, sr)
        except Exception as e:
            if not stop_ev.is_set():
                self._ui_log(f"what you hear unavailable: {_short_err(e)}")
        finally:
            if stream is not None:
                try:
                    stream.stop_stream()
                except Exception:
                    pass
                try:
                    stream.close()
                except Exception:
                    pass
            if p is not None:
                try:
                    p.terminate()
                except Exception:
                    pass

    def _start_early_hear(self, cfg):
        """Start What you Hear at Start-button click so the pre-dub source is in the same file."""
        if not IS_WIN or record_mode_value((cfg or {}).get("record_mode", "off")) != "hear":
            return False
        try:
            self._stop_early_hear()
        except Exception:
            pass
        try:
            res = self._output_recorder.start(meta=self._recording_meta(cfg), include_preroll=False,
                                               label="what you hear")
            if res.get("pending"):
                self._ui_log("what you hear: on — recording current output now (pre-dub source included)")
        except Exception as e:
            self._ui_log(f"what you hear failed to start: {_short_err(e)}")
            return False
        ev = threading.Event()
        self._early_hear_stop = ev
        t = threading.Thread(target=self._early_hear_worker, args=(cfg.get("output", ""), ev),
                             daemon=True, name="opendub-early-hear")
        self._early_hear_thread = t
        t.start()
        return True

    def _stop_early_hear(self, join: bool = True, timeout: float = 2.0):
        ev = getattr(self, "_early_hear_stop", None)
        t = getattr(self, "_early_hear_thread", None)
        self._early_hear_stop = None
        self._early_hear_thread = None
        if ev is not None:
            ev.set()
        if join and t is not None and t is not threading.current_thread():
            t.join(timeout=timeout)

    def _on_record_mode_change(self, *_):
        """Drop menu: Record off / Record output (dub voice) / What you Hear (full output device mix)."""
        mode = self._record_mode_ui_key()
        old = record_mode_value(self.cfg.get("record_mode", "off"))
        self.cfg["record_mode"] = mode
        self.cfg["record_output"] = mode != "off"
        label = "what you hear" if mode == "hear" else "record output"
        running = self.engine is not None and not self.engine_busy
        if mode != "hear" and hasattr(self, "_stop_early_hear"):
            try:
                self._stop_early_hear()
            except Exception:
                pass
        if (self.engine is None and old == "hear" and mode != "hear"
                and mode != "off" and hasattr(self, "_stop_early_hear")):
            self._output_recorder.stop("recording mode changed")
            self._output_recorder.reset()
        if mode == "hear" and self.engine is None and bool(getattr(self, "engine_busy", False)) \
                and hasattr(self, "_start_early_hear"):
            self._start_early_hear(self.cfg)
        if mode == "off":
            self._output_recorder.stop("recording mode off")
            self._ui_log("recording mode: off")
        elif running:
            if old == "hear" or mode == "hear":
                if old != mode:
                    self._output_recorder.stop("recording mode changed")
                    self._output_recorder.reset()
            if mode == "hear":
                try:
                    res = self._output_recorder.start(meta=self._recording_meta(self.cfg),
                                                       include_preroll=False, label=label)
                    if res.get("pending"):
                        self._ui_log("what you hear: on — full output mix recording starts now")
                except Exception as e:
                    self._ui_log(f"what you hear failed to start: {_short_err(e)}")
            else:
                try:
                    res = self._output_recorder.start(meta=self._recording_meta(self.cfg),
                                                       include_preroll=(old == "off"), label=label)
                    if res.get("pending"):
                        self._ui_log("record output: on — starts when the first dub audio plays")
                except Exception as e:
                    self._ui_log(f"record output failed to start: {_short_err(e)}")
        elif mode != "off":
            self._ui_log(f"{label}: on — starts with dubbing")
        if self.engine is not None:
            try:
                self.engine.set_record_mode(mode)
            except Exception as e:
                self._log_swallowed("record mode change", e)
        self._save_cfg()

    def _pump(self):
        """Drain the UI queue. Every message is dispatched in its own try/except, and the pump always
        reschedules itself: one bad handler can never freeze the log / state / indicator updates."""
        try:
            while True:
                kind, val = self.ui_q.get_nowait()
                try:
                    self._pump_one(kind, val)
                except Exception as e:
                    try:
                        self._append_log(f"ui error ({kind}): {_short_err(e)}")
                    except Exception:
                        pass
        except queue.Empty:
            pass
        try:
            if self.winfo_exists():
                self.after(80, self._pump)
        except Exception:
            pass

    def _pump_one(self, kind, val):
        if kind == "log":
            self._append_log(val)
        elif kind == "rms":
            self.meter["value"] = max(0.0, min(100.0, float(val) * 100.0))
        elif kind == "server":
            if val is None:
                self.lbl_server.config(text=_t("◌ TTS server loading…"), fg="#e0a800")
                try:
                    self.btn_server.config(text=_t("Stop TTS Server"))
                except Exception:
                    pass
            elif val:
                self.lbl_server.config(text=_t("● TTS server ready") + f" (:{TTS_PORT})", fg="#1a7f37")
                try:
                    self.btn_server.config(text=_t("Stop TTS Server"))
                except Exception:
                    pass
            else:
                self.lbl_server.config(text=_t("○ TTS server not running"), fg="#a00")
                try:
                    self.btn_server.config(text=_t("Start TTS server"))
                except Exception:
                    pass
        elif kind == "devices":
            loops, outs, def_name = val[:3]
            def_out = val[3] if len(val) > 3 else ""
            mics = val[4] if len(val) > 4 else []
            def_mic = val[5] if len(val) > 5 else ""
            self.cap_map = {n: i for i, n in loops}
            self.out_map = {n: i for i, n in outs}
            self.mic_map = {n: i for i, n in mics}
            self.cb_cap["values"] = [n for _, n in loops]
            self.cb_out["values"] = [n for _, n in outs]
            self.cb_mic["values"] = [n for _, n in mics]
            self._update_sink_hint()
            # keep a valid selection the user already made in the UI; only fill missing/unknown ones
            if loops and self.v_cap.get() not in self.cap_map:
                pref = self.cfg.get("capture") or ""
                self.v_cap.set(pref if pref in self.cap_map else (def_name or loops[0][1]))
            if mics and self.v_mic.get() not in self.mic_map:
                pref = self.cfg.get("mic_device") or ""
                self.v_mic.set(pref if pref in self.mic_map else (def_mic or mics[0][1]))
            if outs and self.v_out.get() not in self.out_map:
                pref = self.cfg.get("output") or ""
                if pref in self.out_map:
                    self.v_out.set(pref)
                elif def_out and def_out in self.out_map:
                    self.v_out.set(def_out)
                else:
                    self.v_out.set(next((n for _, n in outs if "Speakers" in n), outs[0][1]))
        elif kind == "apps":
            note = "(no app is playing audio — start playback; list refreshes automatically)"
            new_map = {f"{n} (pid {p})": p for n, p in val}
            cur = self.v_app.get()
            cur_pid = int(self.app_map.get(cur) or 0)
            want = int(self.cfg.get("app_pid") or 0) or cur_pid
            if cur in new_map:
                sel = cur
            else:
                sel = next((k for k, v in new_map.items() if v == want), "") if want else ""
                if not sel and want:
                    # the chosen app is only absent from this scan (paused stream / transient COM error):
                    # keep the selection and its PID so live capture never jumps to a different app
                    sel = cur if (cur and cur != note and cur_pid) else f"App (pid {want})"
                    new_map[sel] = want
                elif not sel:
                    sel = cur if (cur and cur != note) else ""
                    if not sel:
                        sel = next(iter(new_map), "")
            self.app_map = new_map
            if not self.app_map:
                self.cb_app["values"] = [note]
                self.v_app.set(note)
            else:
                self.cb_app["values"] = list(new_map.keys())
                if sel:
                    self.v_app.set(sel)
            try:
                if self.engine is not None and not self.engine_busy and self.v_mode.get() == "app":
                    self._sync_engine_capture(quiet=True)
            except Exception:
                pass
        elif kind == "setup_done":
            ok, cancelled = val
            if cancelled:
                self._ui_log("setup: download cancelled — run 'Setup / Models…' again to resume")
            elif ok:
                self._dialog("OpenDub — setup complete",
                             "All components are ready.\n\nIf 'auto-start server' is on, the TTS server starts automatically.")
            else:
                self._dialog("OpenDub — download failed",
                             "Some downloads did not finish (network/firewall/disk?).\n\n"
                             "Partial files are kept. Check the log, then click "
                             "'Setup / Models…' to retry — no need to restart OpenDub.")
            self._refresh_mt_manager()
        elif kind == "mt_done":
            pending = bool(getattr(self, "_restart_after_mt", False)) and self.engine is not None
            self._restart_after_mt = False
            if val:
                target_diff = self._current_target_code() != self._engine_target_code()
                route_diff = self._current_uses_mt() != self._engine_uses_mt()
                if pending and target_diff:
                    tlbl = next((l for c, l, _ in TARGET_LANGS if c == self._current_target_code()),
                                self.v_target.get())
                    self._apply_target_live(self._current_target_code(), tlbl,
                                            why=f"translator ready — target language → {tlbl}")
                elif pending and route_diff:
                    self._apply_english_mt_live(bool(self.v_english_mt.get()),
                                                why="translator ready — English via Hy-MT3")
                elif pending:
                    self._ui_log("translator ready — target route unchanged; dubbing continues")
                else:
                    self._dialog("OpenDub — translator ready",
                                 "Translator model downloaded.\n\nPress Start dubbing again to use the selected target language.")
            else:
                if pending:
                    if self._current_target_code() != self._engine_target_code():
                        self._revert_target_to_engine()
                    elif self._current_uses_mt() != self._engine_uses_mt():
                        self.v_english_mt.set(self._engine_uses_mt())
                        self._save_cfg()
                        self._ui_log("translator download failed — English route kept unchanged")
                self._dialog("OpenDub — download failed",
                             "The translator model did not finish downloading.\n\n"
                             "Partial files are kept — press Start dubbing to retry.")
        elif kind == "mt_manager_done":
            self._mt_setup_downloading = None
            key, ok = val
            spec = mt_model_spec(key)
            if ok:
                self._ui_log(f"translator model ready ✓ ({spec['label']})")
            else:
                self._dialog("OpenDub — download failed",
                             f"{spec['file']} did not finish downloading.\n\nPartial files are kept — try again.")
            self._refresh_mt_manager()
        elif kind == "bg_gpu_install_done":
            ok, msg = val
            self._bg_gpu_install_state = "idle"
            try:
                self._invalidate_bg_ort_probe()
            except Exception:
                pass
            if ok:
                self._ui_log(msg or "onnxruntime-gpu installed — GPU background separator ready")
                self._ui_log("background voice remover device: GPU (CUDA) — needs ~8 GB free VRAM")
            else:
                self._ui_log(f"onnxruntime-gpu install failed: {msg}")
                if self.cfg.get("keep_background_device") == "cuda":
                    self.cfg["keep_background_device"] = "cpu"
                    if self.engine is not None:
                        try:
                            self.engine.cfg["keep_background_device"] = "cpu"
                        except Exception:
                            pass
                    self._save_cfg()
                    self._ui_log("background voice remover device: CPU (GPU setup failed)")
            try:
                self._refresh_mt_manager()
            except Exception:
                pass
        elif kind == "bg_ort_probe_done":
            if val == getattr(self, "_bg_ort_probe_gen", 0) and getattr(self, "_bg_ort_probe_info", None) is not None:
                try:
                    self._refresh_mt_manager()
                except Exception:
                    pass
        elif kind == "whisper_manager_done":
            self._whisper_setup_downloading = None
            key, ok = val
            if ok:
                self._ui_log(f"whisper model ready ✓ ({key})")
            else:
                self._dialog("OpenDub — download failed",
                             f"Whisper model '{key}' did not finish downloading.\n\nPartial files are kept — try again.")
            self._refresh_mt_manager()
        elif kind == "tts_manager_done":
            self._tts_setup_downloading = None
            key, ok = val
            spec = tts_model_spec(key)
            if ok:
                self._ui_log(f"Qwen3-TTS {key} model ready ✓ ({spec['label']})")
            else:
                self._dialog("OpenDub — download failed",
                             f"{spec['file']} did not finish downloading.\n\nPartial files are kept — try again.")
            self._refresh_mt_manager()
        elif kind == "component_manager_done":
            self._component_setup_downloading = None
            key, ok = val
            if ok:
                self._ui_log(f"component ready ✓ ({key})")
            else:
                self._dialog("OpenDub — download failed",
                             f"{key} did not finish downloading.\n\nPartial files are kept — try again.")
                try:
                    if key == "gender" and self.v_gender.get():
                        self.v_gender.set(False)
                        self._on_voice_mode_change()
                    elif key == "diarize" and self.v_diar.get():
                        self.v_diar.set(False)
                        self._on_voice_mode_change()
                    elif key in ("background", "harmochrono") and self.v_bg.get() \
                            and (key == "harmochrono") == self._bg_backend_is_harmo():
                        self.v_bg.set(False)
                        self._on_background_change()
                except Exception:
                    pass
            self._refresh_mt_manager()
        elif kind == "update":
            self._on_update_result(val[0], val[1])
        elif kind == "state":
            self.lbl_state.config(text=_t(str(val)))
        elif kind == "btn_idle":
            self.btn_toggle.config(text=_t("▶  Start dubbing"))
        elif kind == "check_target":
            # target language/route or capture changed while the engine was starting -> apply it now
            try:
                if self.engine is not None and not self.engine_busy:
                    if self._current_target_code() != self._engine_target_code():
                        self._on_target_change()
                    elif self._current_uses_mt() != self._engine_uses_mt():
                        self._on_english_mt_toggle()
                    self._sync_engine_capture()
            except Exception:
                pass

    def _server_poll(self):
        while True:
            if not getattr(self, "_server_starting", False):
                self.ui_q.put(("server", tts_healthy()))
            time.sleep(5)

    def _refresh_all(self):
        self._refresh_devices()
        self._refresh_apps()

    def _apps_tick(self):
        """Periodic refresh so apps appear in 'App to capture' as soon as they start playing audio."""
        self._refresh_apps()
        self.after(3000, self._apps_tick)

    def _refresh_apps(self):
        if not IS_WIN:
            def run_linux():
                try:
                    import pulse
                    items, seen = [], set()
                    for i in pulse.list_sink_inputs():
                        pid = int(i.get("pid") or 0)
                        name = i.get("name") or "app"
                        key = (name, pid)
                        if key in seen:
                            continue
                        seen.add(key)
                        items.append((name, pid, 0 if i.get("corked") else 1))
                    items.sort(key=lambda t: (0 if t[2] == 1 else 1, t[0].lower()))
                    self.ui_q.put(("apps", [(n, p) for n, p, _ in items]))
                except Exception as e:
                    self._ui_log(f"app scan failed: {e}")
            threading.Thread(target=run_linux, daemon=True).start()
            return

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
        if not IS_WIN:
            def run_linux():
                try:
                    import pulse
                    sinks = pulse.list_sinks()
                    ds = pulse.default_sink()
                    loops = [(s["monitor"], f"{s['description']} [Monitor]") for s in sinks]
                    outs = [(s["name"], s["description"]) for s in sinks]
                    d = next((s for s in sinks if s["name"] == ds), sinks[0] if sinks else None)
                    def_loop = f"{d['description']} [Monitor]" if d else ""
                    def_out = d["description"] if d else ""
                    sources = pulse.list_sources()
                    dsrc = pulse.default_source()
                    mics = [(s["name"], s["description"]) for s in sources]
                    dm = next((s for s in sources if s["name"] == dsrc), sources[0] if sources else None)
                    def_mic = dm["description"] if dm else ""
                    self.ui_q.put(("devices", (loops, outs, def_loop, def_out, mics, def_mic)))
                except Exception as e:
                    self._ui_log(f"device scan failed: {e}")
            threading.Thread(target=run_linux, daemon=True).start()
            return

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
                mics = []
                for i in range(p.get_device_count()):
                    d = p.get_device_info_by_index(i)
                    if d.get("hostApi") == wasapi and not d.get("isLoopbackDevice", False):
                        if d.get("maxOutputChannels", 0) >= 1:
                            outs.append((i, d["name"]))
                        if d.get("maxInputChannels", 0) >= 1:
                            mics.append((i, d["name"]))
                try:
                    di_name = p.get_default_input_device_info().get("name") or ""
                except Exception:
                    di_name = ""
                def_mic = di_name if any(n == di_name for _, n in mics) else ""
                p.terminate()
                self.ui_q.put(("devices", (loops, outs, def_name, "", mics, def_mic)))
            except Exception as e:
                self._ui_log(f"device scan failed: {e}")

        threading.Thread(target=run, daemon=True).start()

    def _live_single_label(self):
        """Single-profile clone label follows diarization: 1 live speaker, or up to 8 with it on."""
        return (REALTIME_CLONE_SINGLE_DIAR_LABEL if bool(self.v_diar.get())
                else REALTIME_CLONE_SINGLE_LABEL)

    def _refresh_voice_dropdown(self):
        """Always list up to 8 live speakers; also list 1 live speaker while that fallback is active."""
        labels = []
        for lbl, _ in self.voice_choices:
            if lbl == REALTIME_CLONE_SINGLE_DIAR_LABEL:
                if self.v_voice.get() == REALTIME_CLONE_SINGLE_LABEL:
                    labels.append(REALTIME_CLONE_SINGLE_LABEL)
                labels.append(REALTIME_CLONE_SINGLE_DIAR_LABEL)
            else:
                labels.append(lbl)
        try:
            self.cb_voice.configure(values=labels)
        except Exception:
            pass

    def _ensure_optional_model(self, key, label, size) -> bool:
        """If an optional feature model is missing, ask to download it now; return feature-allowed."""
        try:
            if components_status(self.v_model.get()).get(key):
                return True
        except Exception:
            pass
        if not self._dialog(
                "OpenDub — model not downloaded",
                f"{label} is not downloaded ({size}).\n\nDownload now?", yesno=True):
            return False
        if getattr(self, "_component_setup_downloading", None):
            self._ui_log(f"{label.lower()}: another component download is already in progress")
            return False
        self._component_manager_download(key)
        return True

    def _on_voice_choice_change(self, *_):
        """Voice dropdown picked: auto-enable diarization for Up to 8 live speakers; save (next dub)."""
        if self.v_voice.get() == REALTIME_CLONE_SINGLE_DIAR_LABEL:
            if not self._ensure_optional_model("diarize", "Speaker diarization models", "~8.5 MB"):
                self.v_voice.set(REALTIME_CLONE_SINGLE_LABEL)
                self.v_diar.set(False)
                try:
                    self._live_prefs["speaker_voices"] = False
                except Exception:
                    pass
                self.cfg["speaker_voices"] = False
                self._ui_log("realtime clone: diarization models not downloaded — staying on 1 live speaker")
                self._refresh_voice_dropdown()
                self._sync_voice_choice_ui()
                self._save_cfg()
                return
            if not bool(self.v_diar.get()):
                self.v_diar.set(True)
                try:
                    self._live_prefs["speaker_voices"] = True
                except Exception:
                    pass
                self.cfg["speaker_voices"] = True
                self._ui_log("realtime clone: diarization enabled — up to 8 live speakers")
        self._refresh_voice_dropdown()
        self._sync_voice_choice_ui()
        self._save_cfg()

    def _sync_voice_choice_ui(self):
        """Realtime clone follows the actual speaker, so gender matching does not apply."""
        try:
            voice = self.v_voice.get()
            is_unlimited = voice == REALTIME_CLONE_LABEL
            is_single = voice in REALTIME_CLONE_SINGLE_LABELS
            if voice in REALTIME_CLONE_LABELS:
                self.v_gender.set(False)      # don't show a checked-but-disabled box
                self.chk_gender.state(["disabled"])
                self.btn_clear_voices.state(["!disabled"])
            else:
                self.chk_gender.state(["!disabled"])
                self.btn_clear_voices.state(["disabled"])
            if is_unlimited:
                # Disabled and visually off; remembered settings come back in 1-live-speaker mode.
                self.chk_diar.state(["disabled"])
                self.v_diar.set(False)
            else:
                self.chk_diar.state(["!disabled"])
                self.v_diar.set(bool(self._live_prefs.get("speaker_voices", False)))
            if is_single:
                self.v_auto_reset.set(bool(self._live_prefs.get("auto_reset_voices", False)))
                self.v_auto_reset_graceful.set(bool(self._live_prefs.get("auto_reset_graceful", True)))
                self.chk_auto_reset.state(["!disabled"])
                self.sp_auto_reset.state(["!disabled"])
                self.chk_auto_reset_graceful.state(
                    ["!disabled"] if bool(self.v_auto_reset.get()) else ["disabled"])
            else:
                self.v_auto_reset.set(False)
                self.v_auto_reset_graceful.set(False)
                self.chk_auto_reset.state(["disabled"])
                self.sp_auto_reset.state(["disabled"])
                self.chk_auto_reset_graceful.state(["disabled"])
        except Exception:
            pass

    def _on_clear_voices(self, *_):
        """Clear live voice profiles + diarization anchors (applies live to a running engine)."""
        if self.v_voice.get() not in REALTIME_CLONE_LABELS:
            self._ui_log("clear voices: only available with Realtime clone")
            return
        if self.engine is None:
            self._ui_log("clear voices: start dubbing first")
            return
        try:
            self.engine.clear_live_voices()
            self._ui_log("clear voices: clearing live profiles…")
        except Exception as e:
            self._ui_log(f"clear voices error: {_short_err(e)}")

    def _auto_reset_secs(self):
        """Spinbox value clamped to 1-3600 s; invalid text falls back to the saved value."""
        try:
            secs = float(str(self.v_auto_reset_s.get()).strip().replace(",", "."))
        except Exception:
            secs = live_auto_reset_seconds({"auto_reset_seconds": self.cfg.get("auto_reset_seconds", 240)})
        return int(round(max(1.0, min(3600.0, secs))))

    def _on_auto_reset_change(self, *_):
        """Auto-reset toggle/interval changed: normalize, save, and apply live to a running engine."""
        secs = self._auto_reset_secs()
        self.v_auto_reset_s.set(str(secs))
        enabled = bool(self.v_auto_reset.get())
        old_enabled = bool(self.cfg.get("auto_reset_voices", False))
        old_secs = int(round(live_auto_reset_seconds({"auto_reset_seconds": self.cfg.get("auto_reset_seconds", 240)})))
        if enabled == old_enabled and secs == old_secs:
            return
        graceful = bool(self.v_auto_reset_graceful.get())
        if self.engine is not None:
            try:
                secs = self.engine.set_auto_reset(enabled, secs, graceful=graceful)
            except Exception:
                pass
        try:
            self._live_prefs["auto_reset_voices"] = enabled
        except Exception:
            pass
        self.cfg["auto_reset_voices"] = enabled
        self.cfg["auto_reset_seconds"] = secs
        self.cfg["auto_reset_graceful"] = graceful
        self._save_cfg()
        if self.v_voice.get() in REALTIME_CLONE_LABELS:
            try:
                self.chk_auto_reset_graceful.state(["!disabled"] if enabled else ["disabled"])
            except Exception:
                pass
            self._ui_log(f"auto-reset voices: every {secs} s (while dubbing)" if enabled
                         else "auto-reset voices: off")

    def _on_auto_reset_graceful_change(self, *_):
        """Graceful auto-reset toggled: save and apply live to a running engine."""
        graceful = bool(self.v_auto_reset_graceful.get())
        try:
            self._live_prefs["auto_reset_graceful"] = graceful
        except Exception:
            pass
        old = bool(self.cfg.get("auto_reset_graceful", True))
        if graceful == old:
            return
        if self.engine is not None:
            try:
                self.engine.cfg["auto_reset_graceful"] = graceful
            except Exception:
                pass
        self.cfg["auto_reset_graceful"] = graceful
        self._save_cfg()
        if self.v_voice.get() in REALTIME_CLONE_LABELS:
            self._ui_log("auto-reset voices: graceful — waits for a speaker change" if graceful
                         else "auto-reset voices: timed (graceful off)")

    def _on_voice_mode_change(self, *_):
        """Voice gender matching / speaker diarization toggled: save and apply to a live engine."""
        if self.v_gender.get() and not self._ensure_optional_model(
                "gender", "Gender voice classifier", "0.64 MB"):
            self.v_gender.set(False)
        if self.v_diar.get() and not self._ensure_optional_model(
                "diarize", "Speaker diarization models", "~8.5 MB"):
            self.v_diar.set(False)
        self.cfg["gender_match"] = bool(self.v_gender.get())
        self.cfg["speaker_voices"] = bool(self.v_diar.get())
        try:
            self._live_prefs["speaker_voices"] = self.cfg["speaker_voices"]
        except Exception:
            pass
        if self.v_voice.get() in REALTIME_CLONE_SINGLE_LABELS:
            self.v_voice.set(self._live_single_label())
        self._refresh_voice_dropdown()
        if self.engine is not None:
            try:
                self.engine.cfg["gender_match"] = self.cfg["gender_match"]
                self.engine.cfg["speaker_voices"] = self.cfg["speaker_voices"]
            except Exception:
                pass
        if self.v_voice.get() in REALTIME_CLONE_LABELS:
            self._ui_log("voice mode: realtime clone — live voice"
                         + (" per speaker (diarization)" if self.cfg["speaker_voices"] else "")
                         + " (gender matching ignored)")
        else:
            self._ui_log("voice mode: different voice per detected speaker (diarization)"
                         if self.cfg["speaker_voices"] else
                         "voice mode: match voice to speaker gender" if self.cfg["gender_match"] else
                         "voice mode: fixed voice")
        self._save_cfg()

    def _overlap_seconds(self):
        try:
            v = float(str(self.v_overlap.get()).strip().replace(",", "."))
        except Exception:
            v = chunk_overlap_seconds(self.cfg)
        return round(max(CHUNK_OVERLAP_MIN, min(CHUNK_OVERLAP_MAX, v)), 2)

    def _sync_overlap_ui(self):
        try:
            if bool(self.v_overlap_on.get()):
                self.sp_overlap.state(["!disabled"])
            else:
                self.sp_overlap.state(["disabled"])
        except Exception:
            pass

    def _apply_overlap_live(self) -> bool:
        if self.engine is None:
            return False
        try:
            self.engine.set_overlap(bool(self.cfg.get("use_overlap", True)),
                                    self._overlap_seconds())
            return True
        except Exception:
            return False

    def _on_overlap_toggle(self, *_):
        on = bool(self.v_overlap_on.get())
        secs = self._overlap_seconds()
        self._sync_overlap_ui()
        self.cfg["use_overlap"] = on
        self.cfg["chunk_overlap"] = secs
        live = self._apply_overlap_live()
        if on:
            self._ui_log(f"boundary overlap: on — {secs:g} s " +
                         ("— applies live from the next boundary" if live else "(applies on next dub)"))
        else:
            self._ui_log("boundary overlap: off " +
                         ("— applies live from the next boundary" if live else "(applies on next dub)"))
        self._save_cfg()

    def _on_overlap_change(self, *_):
        secs = self._overlap_seconds()
        self.v_overlap.set(f"{secs:g}")
        if abs(secs - chunk_overlap_seconds(self.cfg)) < 1e-9:
            return
        self.cfg["chunk_overlap"] = secs
        live = self._apply_overlap_live()
        if bool(self.v_overlap_on.get()):
            self._ui_log(f"boundary overlap: {secs:g} s " +
                         ("— applies live from the next boundary" if live else "(applies on next dub)"))
        self._save_cfg()

    def _on_reset_defaults(self, *_):
        """Reset all app settings to the installation defaults (keeps update wiring and window geometry)."""
        if not self._dialog(
                "Reset to defaults?",
                "Reset all settings to the installation defaults? Current settings will be replaced. "
                "Models and custom reference files are not deleted.",
                yesno=True, ok_text="Yes", cancel_text="No"):
            return
        try:
            self._output_recorder.stop("reset defaults")
        except Exception:
            pass
        keep_keys = ("update_repo", "update_target", "update_manifest_url", "win_geom")
        keep = {k: self.cfg.get(k, DEFAULTS.get(k)) for k in keep_keys}
        new_cfg = dict(DEFAULTS)
        hw = getattr(self, "hw", None) or (None, None)
        new_cfg["lang_lock"] = default_lang_lock(hw[0] if hw else None)
        new_cfg.update(keep)
        try:
            with _CFG_LOCK:
                _atomic_write_text(CONFIG_FILE, json.dumps(new_cfg, indent=2))
        except Exception as e:
            self._ui_log(f"reset defaults failed: {_short_err(e)}")
            return
        with self._log_lock:
            if self._log_fh is not None:
                try:
                    self._log_fh.write(time.strftime("%H:%M:%S ") + "settings reset — log to file off\n")
                    self._log_fh.flush()
                    self._log_fh.close()
                except Exception:
                    pass
                self._log_fh = None
                self._log_path = ""
        self.cfg = dict(new_cfg)
        self.v_dark.set(bool(new_cfg.get("dark", True)))
        self._auto_enabled = bool(new_cfg.get("auto_server", True))
        self._ui_lang = set_ui_lang(new_cfg.get("ui_lang", "auto"))
        try:
            log_text = self.txt.get("1.0", "end-1c")
        except Exception:
            log_text = ""
        try:
            self._info_hide()
            self._app_label_snap = self.v_app.get() if hasattr(self, "v_app") else ""
            for c in self.winfo_children():
                c.destroy()
            self._build_ui()
            self._app_label_snap = ""
            self.title("OpenDub — " + _t("Realtime Local Translation & Dubbing"))
            self._apply_theme()
            if log_text:
                self.txt.config(state="normal")
                self.txt.insert("1.0", log_text)
                self.txt.see("end")
                self.txt.config(state="disabled")
            if self.engine is not None:
                self.lbl_state.config(text=_t("listening — dubbing live"))
                self.btn_toggle.config(text=_t("■  Stop"))
            self._ui_log("settings reset to installation defaults (applies on next start)")
            self._refresh_all()
        except Exception as e:
            self._ui_log(f"reset defaults UI error: {_short_err(e)}")

    def _on_maxseg_change(self, *_):
        """Max chunk spinbox changed: save and apply live from the next chunk cut."""
        cur = _as_float(self.cfg.get("maxseg"), 9.0)
        try:
            v = float(str(self.v_maxseg.get()).strip().replace(",", "."))
        except Exception:
            self.v_maxseg.set(f"{cur:g}")
            self._ui_log(f"max chunk: invalid value — keeping {cur:g} s")
            return
        v = max(2.0, min(15.0, round(v, 2)))
        self.v_maxseg.set(f"{v:g}")
        if abs(v - cur) < 1e-9:
            return
        self.cfg["maxseg"] = v
        self._save_cfg()
        if self.engine is not None:
            try:
                self.engine.set_maxseg(v)
                self._ui_log(f"max chunk: {v:g} s — applies live from the next cut")
                return
            except Exception:
                pass
        self._ui_log(f"max chunk: {v:g} s (applies on next dub)")

    def _on_silence_change(self, *_):
        """Silence gap spinbox changed: save and apply live from the next block."""
        cur = _as_float(self.cfg.get("silence"), 2.0)
        try:
            v = float(str(self.v_silence.get()).strip().replace(",", "."))
        except Exception:
            self.v_silence.set(f"{cur:g}")
            self._ui_log(f"silence gap: invalid value — keeping {cur:g} s")
            return
        v = max(0.2, min(2.0, round(v, 2)))
        self.v_silence.set(f"{v:g}")
        if abs(v - cur) < 1e-9:
            return
        self.cfg["silence"] = v
        self._save_cfg()
        if self.engine is not None:
            try:
                self.engine.set_silence(v)
                self._ui_log(f"silence gap: {v:g} s — applies live from the next block")
                return
            except Exception:
                pass
        self._ui_log(f"silence gap: {v:g} s (applies on next dub)")

    def _update_chunk_ramp_ui(self, *_):
        """Post Silence belongs to Ramp up: disabled/greyed when Ramp up is off."""
        try:
            w = getattr(self, "chk_ramp_after_music", None)
            if w is not None:
                w.state(["!disabled"] if bool(self.v_ramp_up.get()) else ["disabled"])
        except Exception:
            pass

    def _on_ramp_up_toggle(self, *_):
        """Ramp up checkbox toggled: save (applies on next dub)."""
        self.cfg["ramp_up"] = bool(self.v_ramp_up.get())
        upd = getattr(self, "_update_chunk_ramp_ui", None)
        if callable(upd):
            upd()
        self._ui_log("chunk ramp up: on (applies on next dub)" if self.cfg["ramp_up"]
                     else "chunk ramp up: off (applies on next dub)")
        self._save_cfg()

    def _on_ramp_after_music_toggle(self, *_):
        """Post Silence toggled: live-toggle chunk-ramp reset after music/no-speech gaps."""
        want = bool(self.v_ramp_after_music.get())
        self.cfg["ramp_up_after_music"] = want
        if self.engine is not None:
            try:
                self.engine.set_ramp_after_music(want)
            except Exception:
                pass
        self._ui_log("chunk ramp after music: on — Ramp up restarts after a music/no-speech gap (live)"
                     if want else
                     "chunk ramp after music: off — Ramp up continues across music/no-speech gaps (live)")
        self._save_cfg()

    def _bg_backend_is_harmo(self) -> bool:
        try:
            return bool(self.cfg.get("harmochrono_bed", True))
        except Exception:
            return True

    def _update_bg_backend_ui(self, *_):
        """Keep-background checkbox label/(i) follow the selected backend (HarmoChrono default / Demucs)."""
        harmo = self._bg_backend_is_harmo()
        try:
            self.chk_bg.config(text=_t(BG_HARMOCRONO_LABEL if harmo else BG_DEMUCS_LABEL))
        except Exception:
            pass
        try:
            if getattr(self, "info_bg", None) is not None:
                self._info_map[self.info_bg] = INFO_TIPS["bg_harmochrono"] if harmo else INFO_TIPS["bg"]
                if getattr(self, "_info_anchor", None) is self.info_bg:
                    self._info_hide()
        except Exception:
            pass

    def _on_bg_backend_select(self, harmo):
        """Setup / Models background backend dropdown: HarmoChrono (default) or Demucs; applies live."""
        harmo = bool(harmo)
        self.cfg["harmochrono_bed"] = harmo
        if self.engine is not None:
            try:
                self.engine.cfg["harmochrono_bed"] = harmo
                self.engine.set_harmochrono_bed(harmo)
            except Exception as e:
                self._log_swallowed("background backend change", e)
        self._update_bg_backend_ui()
        try:
            self._update_music_ramp_ui()
        except Exception:
            pass
        self._ui_log("background voice remover: " + ("HarmoChrono (default)" if harmo else "Demucs")
                     + " selected — applies live")
        self._save_cfg()
        try:
            self._refresh_mt_manager()
        except Exception:
            pass

    def _on_background_change(self, *_):
        """Keep-background layer toggled: save and apply the selected backend to a live engine."""
        if self.v_bg.get():
            if self._bg_backend_is_harmo():
                if not self._ensure_optional_model("harmochrono", "HarmoChrono splitter", HARMOCRONO_DL_LABEL):
                    self.v_bg.set(False)
            elif not self._ensure_optional_model("background", "Background voice remover model", "~158 MB"):
                self.v_bg.set(False)
        self.cfg["keep_background"] = bool(self.v_bg.get())
        if self.engine is not None:
            try:
                self.engine.cfg["keep_background"] = self.cfg["keep_background"]
            except Exception:
                pass
        if self.cfg["keep_background"]:
            if self._bg_backend_is_harmo():
                self._ui_log("background layer: on — HarmoChrono accompaniment bed under dub at Bg (App mode; near-real-time)")
            else:
                self._ui_log("background layer: on — voices removed, music/noise kept (App mode; bed starts after ~9–15 s)")
        else:
            self._ui_log("background layer: off")
        self._save_cfg()

    def _remove_onnxruntime_gpu(self):
        """Remove the app-local onnxruntime-gpu overlay from Setup / Models."""
        if getattr(self, "_bg_gpu_install_state", "idle") == "installing":
            return
        if self.engine is not None:
            self._dialog("OpenDub — Setup / Models", "Stop dubbing before removing onnxruntime-gpu.")
            return
        if not self._dialog("OpenDub — remove onnxruntime-gpu",
                            "Remove onnxruntime-gpu and its bundled GPU runtime DLLs from the app environment?\n\n"
                            "GPU background separation will be disabled and CPU onnxruntime used instead "
                            "(~230 MB, or more if NVIDIA DLL packages were installed).",
                            yesno=True):
            return
        ok, msg = remove_onnxruntime_gpu(log=self._ui_log)
        self._ui_log(msg)
        if ok:
            try:
                self._invalidate_bg_ort_probe()
            except Exception:
                pass
        if ok and normalize_background_device(self.cfg.get("keep_background_device")) == "cuda":
            self.cfg["keep_background_device"] = "cpu"
            if self.engine is not None:
                try:
                    self.engine.cfg["keep_background_device"] = "cpu"
                except Exception:
                    pass
            self._save_cfg()
            self._ui_log("background voice remover device: CPU")
        try:
            self._refresh_mt_manager()
        except Exception:
            pass

    def _on_background_device_toggle(self, use_gpu=None):
        """Background separator CPU/GPU toggle from Setup / Models: save, auto-install ORT GPU, apply live."""
        dev = normalize_background_device("cuda" if use_gpu else "cpu")
        if dev == "cuda" and getattr(self, "_bg_gpu_install_state", "idle") == "installing":
            self._ui_log("background voice remover GPU: onnxruntime-gpu install already in progress…")
            return
        if dev == "cuda" and not self._bg_gpu_compatible():
            self.cfg["keep_background_device"] = "cpu"
            if self.engine is not None:
                try:
                    self.engine.cfg["keep_background_device"] = "cpu"
                except Exception:
                    pass
            self._ui_log("background separator: GPU (CUDA) needs ~8.4 GB free VRAM and does not fit "
                         "with the current translator stack — using CPU")
            self._save_cfg()
            try:
                self._refresh_mt_manager()
            except Exception:
                pass
            return
        self.cfg["keep_background_device"] = dev
        if self.engine is not None:
            try:
                self.engine.cfg["keep_background_device"] = dev
            except Exception:
                pass
        probe = getattr(self, "_bg_ort_probe_info", None)
        cuda_ok = _cuda_ready(probe) if isinstance(probe, dict) else background_cuda_available()
        if dev == "cuda" and not cuda_ok:
            if "onnxruntime" in sys.modules:
                # A running CPU background separator already loaded onnxruntime DLLs; Windows cannot
                # replace loaded DLLs in place. Revert and ask for one restart before auto-install.
                self.cfg["keep_background_device"] = "cpu"
                if self.engine is not None:
                    try:
                        self.engine.cfg["keep_background_device"] = "cpu"
                    except Exception:
                        pass
                self._ui_log("background GPU: onnxruntime is already loaded in this session — restart "
                             "OpenDub, then tick Use GPU in Setup / Models to auto-install onnxruntime-gpu")
                self._save_cfg()
                try:
                    self._refresh_mt_manager()
                except Exception:
                    pass
                return
            self._save_cfg()
            self._start_bg_gpu_install()
            return
        if dev == "cuda":
            self._ui_log("background voice remover device: GPU (CUDA) — needs ~8 GB free VRAM")
        else:
            self._ui_log("background voice remover device: CPU")
        self._save_cfg()

    def _start_bg_gpu_install(self):
        """Start one background download+install of onnxruntime-gpu for the Use GPU toggle."""
        if getattr(self, "_bg_gpu_install_state", "idle") == "installing":
            return
        self._bg_gpu_install_state = "installing"
        self._ui_log("background voice remover GPU: installing onnxruntime-gpu automatically "
                     "(one-time download ~250–300 MB; see log)…")
        try:
            self._refresh_mt_manager()
        except Exception:
            pass

        def run():
            try:
                ok, msg = install_onnxruntime_gpu(log=self._ui_log)
            except Exception as e:
                ok, msg = False, f"install error: {_short_err(e)}"
            self.ui_q.put(("bg_gpu_install_done", (bool(ok), str(msg or ""))))

        threading.Thread(target=run, daemon=True, name="opendub-ortgpu-install").start()

    def _on_mic_guard_change(self, *_):
        """Microphone bleed guard toggled: save and apply to a live engine."""
        self.cfg["mic_bleed_guard"] = bool(self.v_mic_guard.get())
        if self.engine is not None:
            try:
                self.engine.cfg["mic_bleed_guard"] = self.cfg["mic_bleed_guard"]
            except Exception:
                pass
        self._ui_log("mic bleed guard: on — microphone capture pauses while the dub plays"
                     if self.cfg["mic_bleed_guard"] else
                     "mic bleed guard: off — microphone capture stays open while the dub plays")
        self._save_cfg()

    def _on_verbose_toggle(self, *_):
        val = bool(self.v_verbose.get())
        self.cfg["verbose_log"] = val
        if self.engine is not None:
            try:
                self.engine.cfg["verbose_log"] = val
            except Exception:
                pass
        self._save_cfg()
        self._refresh_log_view()   # reveal hidden older diagnostics too, or hide them again
        self._ui_log("verbose logging: on — showing stored diagnostics (language candidates, music-gate windows/ducking)"
                     if val else "verbose logging: off — hidden diagnostics are still logged to file")

    def _on_lang_lock_change(self, *_):
        """Source-language Lock toggled: save and apply to a live engine (Auto source only)."""
        self.cfg["lang_lock"] = bool(self.v_lang_lock.get())
        if self.engine is not None:
            try:
                self.engine.cfg["lang_lock"] = self.cfg["lang_lock"]
            except Exception:
                pass
        self._ui_log("source language lock: on — Auto detects once and stays locked"
                     if self.cfg["lang_lock"] else
                     "source language lock: off — Auto re-detects every chunk (GPU recommended)")
        self._save_cfg()

    def _update_lang_lock_state(self, *_):
        """Lock only applies to Auto unlocked detection; disable it for explicit source or bypass."""
        try:
            auto = LANG_CODE_BY_LABEL.get(self.v_lang.get().strip(), "AUTO") == "AUTO"
            bypass = same_lang_bypass_enabled(self.cfg)
            if auto and not bypass:
                self.chk_lang_lock.state(["!disabled"])
            else:
                self.chk_lang_lock.state(["disabled"])
        except Exception:
            pass

    def _on_src_lang_change(self, *_):
        self._update_lang_lock_state()
        self._save_cfg()

    # ---------- updates (git source checkout or portable release manifest) ----------
    def _set_update_status(self, text):
        try:
            self.lbl_update.config(text=_t(text))
        except Exception:
            pass

    def _on_auto_update_toggle(self, *_):
        self.cfg["auto_update"] = bool(self.v_auto_update.get())
        self._ui_log("auto-update: on — checks at startup / every 4 h and installs updates"
                     if self.cfg["auto_update"] else "auto-update: off")
        self._save_cfg()
        if self.cfg["auto_update"] and not getattr(self, "_update_busy", False):
            self._start_update_task(apply=True)

    def _on_update_click(self, *_):
        if getattr(self, "_update_busy", False):
            return
        if getattr(self, "_update_applied", False):
            self._prompt_restart()
            return
        apply = bool(getattr(self, "_update_available", False))
        self._start_update_task(apply=apply)

    def _prompt_restart(self):
        """Ask Yes/No whether to restart OpenDub now (after an update was applied)."""
        if self._dialog("Restart Now?",
                        "OpenDub has been updated. Restart now to use the new version?",
                        yesno=True, ok_text="Yes", cancel_text="No"):
            self._restart_app()

    def _restart_app(self):
        """Close cleanly and launch a fresh OpenDub instance once this process releases its lock."""
        try:
            # Portable installs must relaunch through the launcher so a newly activated runtime is picked up.
            try:
                under_runtime = Path(sys.executable).resolve().is_relative_to((ROOT / "runtime").resolve())
            except Exception:
                under_runtime = False
            if under_runtime and IS_WIN and (ROOT / "OpenDub.vbs").is_file():
                launch_cmd = ["wscript.exe", str(ROOT / "OpenDub.vbs")]
            elif under_runtime and (not IS_WIN) and (ROOT / "opendub.sh").is_file():
                launch_cmd = ["/bin/sh", str(ROOT / "opendub.sh")]
            else:
                launch_cmd = [sys.executable, str(ROOT / "opendub.pyw")]
            helper = (
                "import os,sys,time,subprocess\n"
                "lock,cwd,cmd=sys.argv[1],sys.argv[2],sys.argv[3:]\n"
                "def free():\n"
                "    f=None\n"
                "    try:\n"
                "        f=open(lock,'a+b')\n"
                "        if os.name=='nt':\n"
                "            import msvcrt\n"
                "            f.seek(0,os.SEEK_END)\n"
                "            if f.tell()==0: f.write(b'x'); f.flush()\n"
                "            f.seek(0); msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1); msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)\n"
                "        else:\n"
                "            import fcntl\n"
                "            fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB); fcntl.flock(f.fileno(),fcntl.LOCK_UN)\n"
                "        f.close(); return True\n"
                "    except Exception:\n"
                "        try:\n"
                "            if f: f.close()\n"
                "        except Exception: pass\n"
                "        return False\n"
                "deadline=time.time()+20\n"
                "while time.time()<deadline and not free(): time.sleep(0.2)\n"
                "subprocess.Popen(cmd,cwd=cwd,close_fds=True)\n"
            )
            win_flags = (getattr(subprocess, "DETACHED_PROCESS", 0)
                         | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
            kw = {"cwd": str(ROOT), "close_fds": True}
            if IS_WIN:
                kw["creationflags"] = win_flags
            else:
                kw["start_new_session"] = True
            subprocess.Popen([sys.executable, "-c", helper, str(TMP / "opendub.lock"),
                              str(ROOT)] + launch_cmd, **kw)
            self._ui_log("restart: launching a new OpenDub instance after this one closes…")
        except Exception as e:
            self._ui_log(f"restart failed: {_short_err(e)}")
            return
        self._on_close()

    def _on_repo_link_click(self, *_):
        try:
            import webbrowser
            ok = webbrowser.open(PROJECT_URL)
        except Exception as e:
            self._ui_log(f"github: could not open browser ({_short_err(e)}): {PROJECT_URL}")
            return
        self._ui_log(("github: opened " if ok else "github: open failed — ") + PROJECT_URL)

    def _on_changelog_click(self, *_):
        url = str(getattr(self, "_update_notes_url", "") or "").strip()
        if not url:
            try:
                import updater
                url = updater.DEFAULT_CHANGELOG_URL
            except Exception:
                url = "https://github.com/rugabunda/OpenDub/releases"
        try:
            import webbrowser
            ok = webbrowser.open(url)
        except Exception as e:
            self._ui_log(f"changelog: could not open browser ({_short_err(e)}): {url}")
            return
        self._ui_log(("changelog: opened " if ok else "changelog: open failed — ") + url)

    def _start_update_task(self, apply=False):
        if getattr(self, "_closing", False) or getattr(self, "_update_busy", False):
            return
        self._update_busy = True
        self._update_applied = False
        self._set_update_status("Checking for updates…")
        try:
            self.btn_update.config(state="disabled")
        except Exception:
            pass
        repo = str(self.cfg.get("update_repo") or "")
        target = str(self.cfg.get("update_target") or "")
        manifest = str(self.cfg.get("update_manifest_url") or "")

        def work():
            try:
                import updater
                res = (updater.update(ROOT, repo, target, manifest) if apply
                       else updater.check(ROOT, repo, target, manifest))
            except Exception as e:
                res = {"ok": False, "available": False, "applied": False,
                       "error": str(e), "detail": f"update check failed: {e}"}
            self.ui_q.put(("update", (res, bool(apply))))

        threading.Thread(target=work, daemon=True, name="opendub-update").start()

    def _on_update_result(self, res, apply=False):
        self._update_busy = False
        try:
            self.btn_update.config(state="normal")
        except Exception:
            pass
        ok = bool(res.get("ok"))
        avail = bool(res.get("available"))
        applied = bool(res.get("applied"))
        err = str(res.get("error") or "")
        detail = str(res.get("detail") or err or "")
        notes_url = str(res.get("notes_url") or "").strip()
        if notes_url:
            self._update_notes_url = notes_url
        if applied:
            self._update_available = False
            self._update_applied = True
            self._set_update_status("Updated — restart OpenDub")
            btn = "Restart now"
        elif avail:
            self._update_available = True
            self._update_applied = False
            self._set_update_status("Update available")
            btn = "Install update"
        elif ok and not err and not res.get("warning"):
            self._update_available = False
            self._update_applied = False
            self._set_update_status("Up to date")
            btn = "Check for updates"
        elif "no update source" in err.lower():
            self._update_available = False
            self._update_applied = False
            self._set_update_status("No update source")
            btn = "Check for updates"
        elif not apply and not applied:
            # Check-only failure (offline / manifest not published yet): keep the last known
            # status; the log line below still reports the error detail.
            self._update_available = False
            self._update_applied = False
            btn = "Check for updates"
        else:
            self._update_available = False
            self._update_applied = False
            self._set_update_status("Update failed")
            btn = "Check for updates"
        try:
            self.btn_update.config(text=_t(btn))
        except Exception:
            pass
        if detail:
            self._ui_log("update: " + detail)
        if applied:
            self._prompt_restart()

    def _auto_update_tick(self):
        if getattr(self, "_closing", False):
            return
        if not getattr(self, "_update_busy", False) and not getattr(self, "_update_applied", False):
            try:
                auto = bool(self.v_auto_update.get())
            except Exception:
                auto = False
            self._start_update_task(apply=auto)
        try:
            self.after(4 * 60 * 60 * 1000, self._auto_update_tick)
        except Exception:
            pass

    def _on_warmup_toggle(self, *_):
        """Whisper warm-up checkbox toggled: save; applies on the next Start."""
        self.cfg["warmup_whisper"] = bool(self.v_warmup.get())
        self._ui_log("whisper warm-up: on — preload alongside server startup (applies on next Start)"
                     if self.cfg["warmup_whisper"] else "whisper warm-up: off (applies on next Start)")
        self._save_cfg()

    def _on_collapse_change(self, *_):
        """Whisper repetition guard toggled: save and apply to a live engine."""
        self.cfg["collapse_repeats"] = bool(self.v_collapse.get())
        if self.engine is not None:
            try:
                self.engine.cfg["collapse_repeats"] = self.cfg["collapse_repeats"]
            except Exception:
                pass
        self._ui_log("repetition guard: on (repeated sentences collapsed)" if self.cfg["collapse_repeats"]
                     else "repetition guard: off (Whisper output passed through as-is)")
        self._save_cfg()

    def _on_ui_lang_change(self, *_):
        """UI language selector: rebuild the interface in the chosen language (see scripts/ui_i18n.py)."""
        code = UI_LANG_CODE_BY_LABEL.get(self.v_uilang.get(), "en")
        self._rebuild_ui(code)

    def _rebuild_ui(self, code: str):
        """Switch UI language live: snapshot widget state, rebuild the interface, keep the log text and the
        running engine (config saved with ui_lang). Engine logs/dialogs stay English."""
        try:
            snap = self._collect_cfg()
        except Exception:
            snap = {}
        try:
            log_text = self.txt.get("1.0", "end-1c")
        except Exception:
            log_text = ""
        code = code if code in UI_LANG_LABEL_BY_CODE else "en"
        snap["ui_lang"] = code
        self._ui_lang = set_ui_lang(code)
        self.cfg.update(snap)
        try:
            with _CFG_LOCK:
                data = {}
                if CONFIG_FILE.exists():
                    data = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
                data.update(snap)
                data["ui_lang"] = self._ui_lang
                _atomic_write_text(CONFIG_FILE, json.dumps(data, indent=2))
                self.cfg = dict(data)
        except Exception as e:
            self._log_swallowed("persist UI language", e)
        try:
            self._info_hide()
            self._app_label_snap = self.v_app.get()
            for c in self.winfo_children():
                c.destroy()
            self._build_ui()
            self._app_label_snap = ""
            self.title("OpenDub — " + _t("Realtime Local Translation & Dubbing"))
            self._apply_theme()
            if log_text:
                self.txt.config(state="normal")
                self.txt.insert("1.0", log_text)
                self.txt.see("end")
                self.txt.config(state="disabled")
            if self.engine is not None:
                self.lbl_state.config(text=_t("listening — dubbing live"))
                self.btn_toggle.config(text=_t("■  Stop"))
            self._refresh_all()
        except Exception as e:
            try:
                self._ui_log(f"ui language switch failed: {_short_err(e)}")
            except Exception:
                pass

    def _pick_ref(self):
        fn = filedialog.askopenfilename(
            title="Reference voice clip (3–30 s)",
            filetypes=[("Audio", "*.wav *.mp3 *.flac *.m4a *.ogg"), ("All files", "*.*")])
        if fn:
            self.v_ref.set(fn)

    def _tts_quant_key(self) -> str:
        return tts_quant_key(self.cfg.get("tts_quant"))

    def _hardware_summary(self) -> str:
        vram, ram = getattr(self, "hw", (None, None)) or (None, None)
        parts = [f"GPU {vram / 1024:.0f} GB VRAM" if vram else "no NVIDIA GPU detected"]
        if ram:
            parts.append(f"RAM {ram / 1024:.0f} GB")
        cc = getattr(self, "gpu_cc", None)
        if is_blackwell(cc):
            parts.append(f"Blackwell sm_{cc}")
        return " · ".join(parts)

    def _recommended_models(self) -> dict:
        vram, ram = getattr(self, "hw", (None, None)) or (None, None)
        return recommend_models(vram, ram, getattr(self, "gpu_cc", None))

    def _tts_components_ready(self) -> bool:
        """True when the llama.cpp runtime + selected TTS model files are present (auto-start/watchdog only then)."""
        try:
            st = components_status(self.cfg.get("model") or "large-v3", self._tts_quant_key())
            return bool(st.get("llama") and st.get("tts_model") and st.get("tts_mmproj"))
        except Exception:
            return False

    def _autostart_server(self):
        try:
            if self.v_auto.get() and not tts_healthy():
                threading.Thread(target=self._autostart_worker, daemon=True).start()
        except Exception as e:
            self._log_swallowed("auto-start server", e)

    def _autostart_worker(self):
        # fresh install: runtime/models not downloaded yet -> do nothing (Setup / first-run dialog handles it)
        if self._tts_components_ready():
            if not self._ensure_server():
                return
            try:
                if target_uses_mt(resolve_target_code(self.cfg.get("target_lang")), self.cfg) and mt_model_ok(self._mt_model_key()):
                    self._ensure_mt_server()
            except Exception as e:
                self._log_swallowed("auto-start translator", e)

    def _auto_toggled(self):
        try:
            self._auto_enabled = bool(self.v_auto.get())
            if self._auto_enabled:
                self._tts_manual_stop = False
        except Exception:
            pass
        self._autostart_server()

    def _ensure_server(self) -> bool:
        """server.ensure() for the selected TTS quant, with yellow 'loading' state (serialized)."""
        with self._server_lock:
            key = self._tts_quant_key()
            self._tts_manual_stop = False
            if tts_healthy() and getattr(self.server, "loaded_key", None) == key:
                return True
            if tts_healthy() and getattr(self.server, "loaded_key", None) is None:
                spec = tts_model_spec(key)
                self.server.model_key = key
                self.server.model_path = spec["path"]
                self.server.loaded_key = key
                return True
            self.server.clear_cancel()
            self._server_starting = True
            self.ui_q.put(("server", None))
            try:
                return self.server.ensure(self._ui_log, model_key=key)
            finally:
                self._server_starting = False
                self.ui_q.put(("server", tts_healthy()))

    def _mt_model_key(self) -> str:
        return mt_model_key(self.cfg.get("mt_model"))

    def _bg_gpu_wanted(self) -> bool:
        """True when background separation is enabled and configured for CUDA."""
        try:
            return bool(self.cfg.get("keep_background")) and normalize_background_device(
                self.cfg.get("keep_background_device")) == "cuda"
        except Exception:
            return False

    def _bg_gpu_compatible(self, cfg=None) -> bool:
        """Whether GPU Demucs (~8.4 GB peak) fits alongside the selected TTS/Whisper/translator stack."""
        c = cfg or self.cfg
        try:
            vram = self.hw[0] if getattr(self, "hw", None) else None
            model = c.get("model") or "large-v3"
            if cfg is None and getattr(self, "v_model", None) is not None:
                try:
                    model = self.v_model.get() or model
                except Exception:
                    pass
            reserve = live_stack_peak_mib(model, tts_quant_key(c.get("tts_quant")))
            return demucs_gpu_fits_stack(vram, reserve, mt_model_key(c.get("mt_model")),
                                         full_gpu=bool(c.get("mt_30b_full_gpu", False)))
        except Exception:
            return True

    def _enforce_bg_gpu_compat(self, log=None):
        """Auto-fallback background Demucs to CPU when GPU mode cannot coexist with the stack."""
        if not self._bg_gpu_wanted() or self._bg_gpu_compatible():
            return False
        self.cfg["keep_background_device"] = "cpu"
        if self.engine is not None:
            try:
                self.engine.cfg["keep_background_device"] = "cpu"
            except Exception:
                pass
        (log or self._ui_log)(
            "background separator: GPU (CUDA) needs ~8.4 GB free VRAM and does not fit with "
            "the current translator stack — using CPU")
        return True

    def _ensure_mt_server(self, model_key=None) -> bool:
        """Start the selected Hy-MT3 translator model if needed (restarts if model changed)."""
        key = mt_model_key(model_key or self._mt_model_key())
        self._enforce_bg_gpu_compat()
        reserve = live_stack_peak_mib(self.cfg.get("model") or "large-v3", self._tts_quant_key())
        demucs_gpu = self._bg_gpu_wanted()
        vram = None
        try:
            hw = getattr(self, "hw", None)
            if hw:
                vram = hw[0]
        except Exception:
            vram = None
        with self._mt_lock:
            prev = getattr(self.mt_server, "loaded_key", None)
            self.mt_server.clear_cancel()
            ok = self.mt_server.ensure(self._ui_log, model_key=key,
                                       total_vram_mb=vram, reserve_mb=reserve,
                                       cache_override_mib=self.cfg.get("mt_moe_cache_mib"),
                                       full_gpu=bool(self.cfg.get("mt_30b_full_gpu", False)),
                                       demucs_gpu=demucs_gpu)
            if ok and prev != key:
                detail = getattr(self.mt_server, "launch_detail", "")
                suffix = f", {detail}" if detail else ""
                self._ui_log(f"translator server ready ✓ ({mt_model_spec(key)['label']}{suffix})")
            elif not ok:
                self._ui_log("translator server failed to start")
            return ok

    def _download_mt_worker(self, key=None):
        ok = False
        try:
            ok = download_mt_model(self._ui_log, key=mt_model_key(key or self._mt_model_key()))
        except Exception as e:
            self._ui_log(f"setup: translator download failed: {_short_err(e)}")
        finally:
            self.ui_q.put(("mt_done", ok))

    def _tts_watchdog(self):
        """Keep the TTS server (and, when a non-English target is active, the translator) alive."""
        while True:
            time.sleep(3.0)
            try:
                if time.time() - getattr(self, "_t0", 0.0) < 10.0:   # startup grace (initial auto-start may be running)
                    continue
                if getattr(self, "_server_starting", False) or getattr(self, "_server_restarting", False):
                    continue
                if not getattr(self, "_tts_manual_stop", False):
                    if not (self.engine is None and not getattr(self, "_auto_enabled", True)):
                        if not tts_healthy() and self._tts_components_ready():
                            self._server_restarting = True
                            try:
                                self._ui_log("TTS server stopped responding — restarting…")
                                ok = self._ensure_server()
                                self._ui_log("TTS server restarted" if ok else "TTS server restart failed — will retry")
                                if not ok:
                                    time.sleep(8.0)
                            finally:
                                self._server_restarting = False
                # translator server (all targets default; English direct fallback does not need it)
                try:
                    need_mt = bool(self.engine is not None and self._engine_uses_mt() and mt_model_ok(self._mt_model_key()))
                except Exception:
                    need_mt = False
                if (need_mt and not mt_healthy() and not getattr(self, "_mt_restarting", False)
                        and not getattr(self, "_mt_starting", False)):
                    self._mt_restarting = True
                    try:
                        self._ui_log("translator server stopped responding — restarting…")
                        ok = self._ensure_mt_server()
                        if not ok:
                            time.sleep(8.0)
                    finally:
                        self._mt_restarting = False
                # translator VRAM: release Hy-MT3 when English direct is active / no live route needs it
                if (not self.engine_busy and not getattr(self, "_mt_restarting", False)
                        and resolve_target_code(self.cfg.get("target_lang")) == "en"
                        and not (self.engine is not None and self._engine_uses_mt())
                        and mt_healthy(0.5)):
                    self._release_mt_server("target language is English")
            except Exception:
                self._server_restarting = False
                self._mt_restarting = False

    def _server_btn_click(self):
        starting = bool(getattr(self, "_server_starting", False))

        def work():
            if starting or tts_healthy():
                self._tts_manual_stop = True
                self._ui_log("cancelling TTS server startup…" if starting else "stopping TTS server…")
                ok = self.server.stop(self._ui_log, own_only=False)   # explicit request: also stop an external one
                if starting:
                    for _ in range(40):
                        if not getattr(self, "_server_starting", False):
                            break
                        time.sleep(0.1)
                    self._ui_log("TTS server startup cancelled")
                else:
                    self._ui_log("TTS server stopped" if ok else "no TTS server found to stop")
                self.ui_q.put(("server", tts_healthy()))
            else:
                self._tts_manual_stop = False
                self._ensure_server()

        threading.Thread(target=work, daemon=True).start()

    def _repair_stuck_default(self):
        """If a previous session left Windows' default output on the silent sink, restore the last real device.
        Only the instance-lock holder may do this: another instance (or a test/scratch instance) may be
        dubbing in App mode right now and deliberately holding the default on the silent sink."""
        if getattr(self, "_instance_lock", None) is None:
            return
        try:
            import comtypes
            try:
                comtypes.CoInitialize()
            except Exception:
                pass
            from pycaw.pycaw import AudioUtilities
            from pycaw.constants import ERole
            sp = AudioUtilities.GetSpeakers()
            if not (sp.FriendlyName or "").startswith(SILENT_SINK_PREFIXES):
                return
            prev = self.cfg.get("last_out_id") or ""
            if not prev or prev == sp.id:
                return
            roles = [ERole.eConsole, ERole.eMultimedia, ERole.eCommunications]
            AudioUtilities.SetDefaultDevice(prev, roles=roles)
            self._ui_log("startup: default output was stuck on the silent sink — restored to the previous device")
        except Exception:
            pass

    def _startup_check(self):
        if getattr(self, "_startup_checked", False):
            return
        self._startup_checked = True
        if IS_WIN:
            self._repair_stuck_default()
            self._enforce_bg_gpu_compat()
            try:
                d = find_silent_sink()
                self._ui_log(f"silent sink: {d.FriendlyName} ✓" if d is not None else
                             "silent sink: none found — App mode needs VB-CABLE or Voicemeeter (or use System loopback)")
            except Exception:
                pass
        try:
            model = self.v_model.get()
            tts_key = self._tts_quant_key()
            tts_spec = tts_model_spec(tts_key)
            mt_key = self._mt_model_key()
            mt_spec = mt_model_spec(mt_key)
            st = components_status(model, tts_key)
            mt_need = (target_uses_mt(resolve_target_code(self.cfg.get("target_lang")), self.cfg)
                       and not mt_model_ok(mt_key))
            missing_core = [k for k in CORE_COMPONENTS if not st.get(k)]
            if not missing_core and not mt_need:
                return
            self._append_log("missing components: " + ", ".join(missing_core + (["mt"] if mt_need else [])) +
                             " — click 'Setup / Models…' to download them")
            lines = []
            for k in ("llama", "tts_model", "tts_mmproj", "voice_ref", "whisper"):
                if st.get(k):
                    continue
                if k == "tts_model":
                    lines.append(f"✗ Qwen3-TTS {tts_key} backbone ({tts_spec['dl']})")
                elif k == "whisper":
                    lines.append(f"✗ Whisper {model} ({WHISPER_INFO.get(model, {}).get('dl', '')})")
                else:
                    lines.append("✗ " + COMPONENT_NAMES.get(k, k))
            if mt_need:
                lines.append(f"✗ Hy-MT3 translator {mt_spec['label']} ({mt_spec['dl']})")
            rec = self._recommended_models()
            rec_text = describe_recommendation(rec)
            notes = ("\n" + "\n".join(rec.get("notes") or [])) if rec.get("notes") else ""
            msg = (
                "Some components are missing:\n\n" + "\n".join(lines) +
                f"\n\nDetected: {self._hardware_summary()}\n"
                f"Recommended for this system: {rec_text}.{notes}\n\n"
                "Recommended defaults: apply these settings and download the recommended setup now.\n\n"
                "Customize: open Setup / Models to choose Whisper size, Qwen3-TTS quant, Hy-MT3 quant, "
                "and exactly which items to download."
            )
            if self._dialog("OpenDub — first-run setup", msg, yesno=True,
                            ok_text="Recommended defaults", cancel_text="Customize"):
                self._download_recommended_defaults()
            else:
                self._mt_model_manager()
        except Exception:
            pass

    def _setup_models(self, confirm=True):
        if confirm:
            self._mt_model_manager()
            return
        self._download_missing_components(confirm=False)

    def _download_recommended_defaults(self):
        """First-run 'Recommended defaults': apply hardware-aware choices and download them."""
        rec = self._recommended_models()
        try:
            self.v_model.set(rec["whisper"])
            self.cfg["model"] = rec["whisper"]
            self.cfg["tts_quant"] = rec["tts_quant"]
            self.cfg["mt_model"] = rec["mt_model"]
            self._save_cfg()
            self._update_fit()
        except Exception:
            pass
        self._ui_log(f"recommended defaults applied: {describe_recommendation(rec)}")
        self._download_missing_components(confirm=False, include_mt=True,
                                          include_optional=bool(rec.get("include_optional", True)))

    def _download_missing_components(self, confirm=True, include_mt=None, include_optional=True):
        model = self.v_model.get()
        tts_key = self._tts_quant_key()
        tts_spec = tts_model_spec(tts_key)
        st = components_status(model, tts_key)
        mt_key = self._mt_model_key()
        mt_spec = mt_model_spec(mt_key)
        mt_need = not mt_model_ok(mt_key)
        tts_need = not tts_model_ok(tts_key)
        core_missing = [k for k in CORE_COMPONENTS if not st.get(k)]
        bg_harmo = self._bg_backend_is_harmo()
        bg_key = "harmochrono" if bg_harmo else "background"
        optional_missing = [k for k in ("gender", "diarize", "music_gate") if not st.get(k)]
        if not st.get(bg_key):
            optional_missing.append(bg_key)
        lines = []
        for k, ok in st.items():
            if k in ("background", "harmochrono") and k != bg_key:
                continue
            label = (f"Qwen3-TTS {tts_key} backbone ({tts_spec['dl']})" if k == "tts_model"
                     else COMPONENT_NAMES.get(k, k) + (f" [{model}]" if k == "whisper" else ""))
            lines.append(("✓ " if ok else "✗ ") + label)
        if mt_need:
            lines.append(f"✗ Hy-MT3 translator [{mt_spec['label']} ({mt_spec['dl']})]")
        needed_optional_missing = optional_missing if include_optional else []
        if (not core_missing and not tts_need and not mt_need
                and (include_mt is False or not mt_need) and not needed_optional_missing):
            if confirm:
                self._dialog("OpenDub — models", "All components present:\n\n" + "\n".join(lines))
            return
        if self._setup_thread is not None and self._setup_thread.is_alive():
            choice = self._dialog(
                "OpenDub — download in progress",
                "A download is already running.\n\nKeep waiting, or cancel it and retry from 'Setup / Models…'.",
                yesno=True, ok_text="Keep waiting", extra=("Cancel download", "cancel"))
            if choice == "cancel" and self._setup_cancel is not None:
                self._setup_cancel.set()
                self._ui_log("setup: cancelling download…")
            return
        if confirm:
            wlines = "\n".join(f"  {k}: {v['dl']} download, ~{v['vram'] / 1024:.0f} GB VRAM — {v['note']}"
                               for k, v in WHISPER_INFO.items())
            info = WHISPER_INFO.get(model, WHISPER_INFO["large-v3"])
            if IS_WIN:
                lsize = {"cuda-13.5": "~0.22 GB", "cuda-12.4": "~0.37 GB", "vulkan": "~0.03 GB", "cpu": "~0.03 GB"}
            else:
                lsize = {"cuda-13.5": "~0.65 GB", "cuda-12.4": "~0.8 GB", "vulkan": "~0.03 GB", "cpu": "~0.024 GB"}
            parts = []
            if not st.get("llama"):
                parts.append(f"llama.cpp runtime ({lsize.get(detect_llama_build(), '~0.2 GB')})")
            if not st.get("tts_model"):
                parts.append(f"Qwen3-TTS backbone {tts_spec['label']} ({tts_spec['dl']})")
            if not st.get("tts_mmproj"):
                parts.append("mmproj (0.42 GB)")
            if not st.get("voice_ref"):
                parts.append("voice reference (copied from bundled assets)")
            if not st.get("whisper"):
                parts.append(f"whisper {model} ({info['dl']})")
            if include_optional:
                if not st.get("gender"):
                    parts.append("gender voice classifier (~0.6 MB)")
                if not st.get("diarize"):
                    parts.append("speaker diarization models (~8.5 MB; polyvoice, Python 3.12)")
                if not st.get("music_gate"):
                    parts.append("FireRedVAD music/speech detector (~2.3 MB)")
                if bg_harmo and not st.get("harmochrono"):
                    parts.append("HarmoChrono splitter (~46 MB weights + ~0.06 MB package; CC-BY-NC-SA-4.0)")
                if not bg_harmo and not st.get("background"):
                    parts.append("background voice remover (demucs vocals ONNX, ~158 MB)")
            if mt_need:
                parts.append(f"translator model {mt_spec['label']} ({mt_spec['dl']})")
            ans = self._dialog(
                "OpenDub — download models",
                "Components:\n\n" + "\n".join(lines) +
                f"\n\nWhisper (chosen in Engine dropdown): {model} — {info['dl']}\n" + wlines +
                "\n\nWill download only the missing items:\n  • " + "\n  • ".join(parts) +
                "\n\n(already-present components are skipped)  Download now?",
                yesno=True)
            if not ans:
                return
        self._ui_log("setup: checking/downloading missing components…")
        cancel = threading.Event()
        self._setup_cancel = cancel

        download_mt_too = bool((confirm if include_mt is None else include_mt) and mt_need)

        def run():
            ok = False
            try:
                ok = setup_missing(model, self._ui_log, cancel=cancel, tts_quant=tts_key,
                                   include_optional=include_optional,
                                   bg_backend=("harmochrono" if bg_harmo else "demucs"))
                if ok and download_mt_too and not cancel.is_set() and not mt_model_ok(mt_key):
                    ok = download_mt_model(self._ui_log, cancel=cancel, key=mt_key)
            except Exception as e:
                self._ui_log(f"setup failed: {_short_err(e)}")
            finally:
                self.ui_q.put(("setup_done", (ok, cancel.is_set())))

        self._setup_thread = threading.Thread(target=run, daemon=True)
        self._setup_thread.start()

    def _close_mt_manager(self):
        top = getattr(self, "_mt_mgr", None)
        self._mt_mgr = None
        try:
            if top is not None and top.winfo_exists():
                top.destroy()
        except Exception:
            pass

    def _select_mt_model(self, key):
        key = mt_model_key(key)
        spec = mt_model_spec(key)
        changed = (key != self._mt_model_key()) or (self.cfg.get("mt_model") != key)
        self.cfg["mt_model"] = key
        self._enforce_bg_gpu_compat()
        self._save_cfg()
        if changed:
            if self.engine is not None:
                self._ui_log(f"translator model → {spec['label']} ({spec['file']}) — stop and start dubbing to apply")
            else:
                self._ui_log(f"translator model → {spec['label']} ({spec['file']})")
        self._refresh_mt_manager()

    def _select_tts_quant(self, key):
        key = tts_quant_key(key)
        if key == "IQ4_XS" and is_blackwell(getattr(self, "gpu_cc", None)):
            use_safe = self._dialog(
                "OpenDub — Qwen3-TTS quant",
                "IQ4_XS is not recommended on NVIDIA Blackwell (RTX 50-series / sm_120): "
                "IQ4_XS CUDA kernels have known issues there, so llama.cpp falls back to slower paths.\n\n"
                "Use Q4_K_M instead?",
                yesno=True, ok_text="Use Q4_K_M", cancel_text="Keep IQ4_XS")
            if use_safe:
                key = "Q4_K_M"
        spec = tts_model_spec(key)
        changed = (key != self._tts_quant_key()) or (self.cfg.get("tts_quant") != key)
        self.cfg["tts_quant"] = key
        self._enforce_bg_gpu_compat()
        self._save_cfg()
        if changed:
            if self.engine is not None:
                self._ui_log(f"TTS model → {spec['label']} ({spec['file']}) — stop dubbing, then Start to restart TTS on the new quant")
            else:
                self._ui_log(f"TTS model → {spec['label']} ({spec['file']}) — applies on next Start (restarts TTS server if needed)")
        self._refresh_mt_manager()

    def _select_whisper_model(self, key):
        key = key if key in WHISPER_INFO else "large-v3"
        changed = (self.v_model.get() != key) or (self.cfg.get("model") != key)
        self.v_model.set(key)
        self._update_fit()
        self._enforce_bg_gpu_compat()
        self._save_cfg()
        if changed:
            if self.engine is not None:
                self._ui_log(f"whisper model → {key} — stop and start dubbing to apply")
            else:
                self._ui_log(f"whisper model → {key}")
        self._refresh_mt_manager()

    def _component_manager_download(self, key):
        if getattr(self, "_component_setup_downloading", None):
            return
        if (getattr(self, "_mt_setup_downloading", None) or getattr(self, "_whisper_setup_downloading", None)
                or getattr(self, "_tts_setup_downloading", None)):
            return
        self._component_setup_downloading = key
        self._refresh_mt_manager()
        model = self.v_model.get()
        tts_key = self._tts_quant_key()

        def work():
            ok = False
            try:
                ok = download_component(key, model, self._ui_log, tts_quant=tts_key)
            except Exception as e:
                self._ui_log(f"setup: {key} download failed: {_short_err(e)}")
            finally:
                self.ui_q.put(("component_manager_done", (key, ok)))

        threading.Thread(target=work, daemon=True, name="opendub-component-download").start()

    def _tts_manager_download(self, key):
        key = tts_quant_key(key)
        if getattr(self, "_tts_setup_downloading", None):
            return
        if (getattr(self, "_mt_setup_downloading", None) or getattr(self, "_whisper_setup_downloading", None)
                or getattr(self, "_component_setup_downloading", None)):
            return
        self._tts_setup_downloading = key
        self._refresh_mt_manager()

        def work():
            ok = False
            try:
                ok = download_tts_model(self._ui_log, key=key)
            except Exception as e:
                self._ui_log(f"setup: TTS backbone download failed: {_short_err(e)}")
            finally:
                self.ui_q.put(("tts_manager_done", (key, ok)))

        threading.Thread(target=work, daemon=True, name="opendub-tts-download").start()

    def _whisper_manager_download(self, key):
        key = key if key in WHISPER_INFO else "large-v3"
        if getattr(self, "_whisper_setup_downloading", None):
            return
        if (getattr(self, "_tts_setup_downloading", None) or getattr(self, "_mt_setup_downloading", None)
                or getattr(self, "_component_setup_downloading", None)):
            return
        self._whisper_setup_downloading = key
        self._refresh_mt_manager()

        def work():
            ok = False
            try:
                ok = download_whisper_model(key, self._ui_log)
            except Exception as e:
                self._ui_log(f"setup: whisper download failed: {_short_err(e)}")
            finally:
                self.ui_q.put(("whisper_manager_done", (key, ok)))

        threading.Thread(target=work, daemon=True, name="opendub-whisper-download").start()

    def _mt_manager_download(self, key):
        key = mt_model_key(key)
        if getattr(self, "_mt_setup_downloading", None):
            return
        if (getattr(self, "_tts_setup_downloading", None) or getattr(self, "_whisper_setup_downloading", None)
                or getattr(self, "_component_setup_downloading", None)):
            return
        self._mt_setup_downloading = key
        self._refresh_mt_manager()

        def work():
            ok = False
            try:
                ok = download_mt_model(self._ui_log, key=key)
            except Exception as e:
                self._ui_log(f"setup: translator download failed: {_short_err(e)}")
            finally:
                self.ui_q.put(("mt_manager_done", (key, ok)))

        threading.Thread(target=work, daemon=True, name="opendub-mt-download").start()

    def _delete_tts_model(self, key):
        key = tts_quant_key(key)
        spec = tts_model_spec(key)
        path = spec["path"]
        active = self._tts_quant_key()
        if key == active and self.engine is not None:
            self._dialog("OpenDub — Qwen3-TTS models",
                         "Stop dubbing before deleting the currently selected TTS model.")
            return
        fallback = next((k for k in TTS_MODELS if k != key and tts_model_ok(k)), None)
        if key == active:
            if fallback is None:
                self._dialog(
                    "OpenDub — Qwen3-TTS models",
                    f"Cannot delete {spec['label']}: it is the selected model and no other TTS quant "
                    "is installed.\n\nDownload another quant first, or select it before deleting this one.")
                return
            msg = (f"{spec['label']} is the selected TTS model.\n\n"
                   f"Delete {spec['file']} and switch to {tts_model_spec(fallback)['label']}?")
            if not self._dialog("OpenDub — delete TTS model", msg, yesno=True):
                return
        else:
            msg = (f"Delete {spec['label']} ({spec['file']}, {format_mt_size(spec['size'])})?\n\n"
                   "It will need to be downloaded again to use it.")
            if not self._dialog("OpenDub — delete TTS model", msg, yesno=True):
                return
        try:
            if (self.engine is None and getattr(self.server, "loaded_key", None) == key
                    and tts_healthy(0.3)):
                self.server.stop(self._ui_log, own_only=True)
                self.server.loaded_key = None
        except Exception:
            pass
        try:
            removed = False
            for target in (path, path.with_suffix(path.suffix + ".part")):
                if target.exists():
                    target.unlink()
                    removed = True
            if not removed:
                raise FileNotFoundError(spec["file"])
        except Exception as e:
            self._dialog("OpenDub — delete failed",
                         f"Could not delete {spec['file']}:\n{_short_err(e)}\n\n"
                         "Stop dubbing / TTS server and try again.")
            return
        if key == active and fallback:
            self.cfg["tts_quant"] = fallback
            self._save_cfg()
        self._ui_log(f"TTS model deleted: {spec['label']} ({spec['file']})")
        self._refresh_mt_manager()

    def _delete_mt_model(self, key):
        key = mt_model_key(key)
        spec = mt_model_spec(key)
        path = spec["path"]
        active = self._mt_model_key()
        if key == active and self.engine is not None:
            self._dialog("OpenDub — translator models",
                         "Stop dubbing before deleting the currently selected translator model.")
            return
        fallback = next((k for k in MT_MODELS if k != key and mt_model_ok(k)), None)
        if key == active:
            if fallback is None:
                self._dialog(
                    "OpenDub — translator models",
                    f"Cannot delete {spec['label']}: it is the selected model and no other translator model "
                    "is installed.\n\nDownload the other quant first, or select it before deleting this one.")
                return
            msg = (f"{spec['label']} is the selected translator model.\n\n"
                   f"Delete {spec['file']} and switch to {mt_model_spec(fallback)['label']}?")
            if not self._dialog("OpenDub — delete translator model", msg, yesno=True):
                return
        else:
            msg = (f"Delete {spec['label']} ({spec['file']}, {format_mt_size(spec['size'])})?\n\n"
                   "It will need to be downloaded again to use it.")
            if not self._dialog("OpenDub — delete translator model", msg, yesno=True):
                return
        try:
            if (self.engine is None and getattr(self.mt_server, "loaded_key", None) == key
                    and mt_healthy(0.3)):
                self.mt_server.stop(self._ui_log, own_only=True)
                self.mt_server.loaded_key = None
        except Exception:
            pass
        try:
            removed = False
            for target in (path, path.with_suffix(path.suffix + ".part")):
                if target.exists():
                    target.unlink()
                    removed = True
            if not removed:
                raise FileNotFoundError(spec["file"])
        except Exception as e:
            self._dialog("OpenDub — delete failed",
                         f"Could not delete {spec['file']}:\n{_short_err(e)}\n\n"
                         "Stop dubbing / translator server and try again.")
            return
        if key == active and fallback:
            self.cfg["mt_model"] = fallback
            self._save_cfg()
        self._ui_log(f"translator model deleted: {spec['label']} ({spec['file']})")
        self._refresh_mt_manager()

    def _component_delete_targets(self, key):
        """Files/directories backing a Setup component (empty if not deletable/missing)."""
        model = self.v_model.get()
        if key == "llama":
            d = find_llama_dir()
            return [d] if d is not None else []
        if key == "tts_model":
            return [tts_model_path(self._tts_quant_key())]
        if key == "tts_mmproj":
            return [TTS_MMPROJ]
        if key == "gender":
            return [GENDER_MODEL]
        if key == "diarize":
            return [POLYVOICE_DIR]
        if key == "background":
            return [DEMUCS_MODEL]
        if key == "music_gate":
            return [MUSIC_GATE_MODEL, MUSIC_GATE_CMVN]
        if key == "harmochrono":
            repo_dir = HARMOCRONO_CACHE_DIR / "models--VoVanPhuc--HarmoChrono"
            return [repo_dir] if repo_dir.exists() else []
        if key == "whisper":
            try:
                from huggingface_hub import try_to_load_from_cache
                found = try_to_load_from_cache(whisper_repo(model), "model.bin")
                if isinstance(found, str):
                    cur = Path(found)
                    for parent in [cur] + list(cur.parents):
                        if parent.name.startswith("models--"):
                            return [parent]
            except Exception:
                pass
        return []

    def _delete_component(self, key):
        targets = [Path(t) for t in self._component_delete_targets(key) if Path(t).exists()]
        if not targets:
            self._refresh_mt_manager()
            return
        if self.engine is not None:
            self._dialog("OpenDub — Setup / Models", "Stop dubbing before deleting components.")
            return
        labels = {
            "llama": "llama.cpp runtime",
            "tts_model": f"Qwen3-TTS {self._tts_quant_key()} backbone",
            "tts_mmproj": "Qwen3-TTS mmproj",
            "whisper": f"Whisper {self.v_model.get()} (Hugging Face cache)",
            "gender": "gender voice classifier",
            "diarize": "speaker diarization models",
            "background": "background voice remover",
            "music_gate": "FireRedVAD music/speech detector",
            "harmochrono": "HarmoChrono splitter weights (sep_base_48k FP16+INT8)",
        }
        label = labels.get(key, key)
        extra = "\n".join(f"  {t}" for t in targets[:2])
        if not self._dialog(
                "OpenDub — delete component",
                f"Delete {label}?\n\n{extra}\n\nIt will need to be downloaded again to use it.",
                yesno=True):
            return
        if key in ("llama", "tts_model", "tts_mmproj"):
            try:
                if tts_healthy(0.3):
                    self.server.stop(self._ui_log, own_only=True)
            except Exception:
                pass
            try:
                if mt_healthy(0.3):
                    self.mt_server.stop(self._ui_log, own_only=True)
            except Exception:
                pass
        try:
            for target in targets:
                if target.is_dir():
                    shutil.rmtree(target)
                elif target.exists():
                    target.unlink()
        except Exception as e:
            self._dialog("OpenDub — delete failed",
                         f"Could not delete {label}:\n{_short_err(e)}\n\n"
                         "Stop servers or close any process using the files and try again.")
            return
        if key in ("background", "harmochrono"):
            try:
                if self.v_bg.get() and (key == "harmochrono") == self._bg_backend_is_harmo():
                    self.v_bg.set(False)
                    self.cfg["keep_background"] = False
                    if self.engine is not None:
                        self.engine.cfg["keep_background"] = False
                    self._save_cfg()
            except Exception:
                pass
        self._ui_log(f"component deleted: {label}")
        self._refresh_mt_manager()

    def _mt_model_manager(self):
        existing = getattr(self, "_mt_mgr", None)
        try:
            if existing is not None and existing.winfo_exists():
                self._refresh_mt_manager()
                existing.deiconify()
                existing.lift()
                existing.focus_force()
                return
        except Exception:
            self._mt_mgr = None
        top = tk.Toplevel(self)
        self._mt_mgr = top
        top.title("OpenDub — Setup / Models")
        top.transient(self)
        top.resizable(False, False)
        top.protocol("WM_DELETE_WINDOW", self._close_mt_manager)
        self._refresh_mt_manager()
        try:
            top.update_idletasks()
            w, h = top.winfo_reqwidth(), top.winfo_reqheight()
            x = max(0, self.winfo_rootx() + (self.winfo_width() - w) // 2)
            y = max(0, self.winfo_rooty() + (self.winfo_height() - h) // 2)
            top.geometry(f"+{x}+{y}")
        except Exception:
            pass
        top.lift()
        try:
            top.focus_force()
        except Exception:
            pass

    def _ensure_bg_ort_probe(self, force=False):
        """Run the slow ONNX Runtime probe off the UI thread; result cached on the app."""
        if force:
            self._bg_ort_probe_gen = getattr(self, "_bg_ort_probe_gen", 0) + 1
            self._bg_ort_probe_info = None
            self._bg_ort_probe_started = False
        if getattr(self, "_bg_ort_probe_info", None) is not None:
            return
        if getattr(self, "_bg_ort_probe_started", False):
            return
        if not hasattr(self, "_bg_ort_probe_gen"):
            self._bg_ort_probe_gen = 0
        self._bg_ort_probe_started = True
        gen = self._bg_ort_probe_gen

        def work():
            try:
                info = _probe_ort_details(_app_python_exe(), timeout=25.0)
            except Exception as e:
                info = {"providers": [], "error": _short_err(e), "cuda_dlls_ok": False, "missing_dlls": []}
            if getattr(self, "_bg_ort_probe_gen", 0) == gen:
                self._bg_ort_probe_info = info
                self._bg_ort_probe_started = False
                try:
                    self.ui_q.put(("bg_ort_probe_done", gen))
                except Exception:
                    pass

        threading.Thread(target=work, daemon=True, name="opendub-ort-probe").start()

    def _invalidate_bg_ort_probe(self):
        self._ensure_bg_ort_probe(force=True)

    def _refresh_mt_manager(self):
        top = getattr(self, "_mt_mgr", None)
        if top is None:
            return
        try:
            if not top.winfo_exists():
                self._mt_mgr = None
                return
            P = getattr(self, "_pal", None) or {
                "bg": "#1e1e22", "fg": "#e8e8ea", "field": "#25252c", "bord": "#3c3c46", "dim": "#9aa4b8"}
            top.configure(bg=P["bg"])
            old_children = list(top.winfo_children())
            outer = None
            model = self.v_model.get()
            tts_active = self._tts_quant_key()
            st = components_status(model, tts_active)
            active = self._mt_model_key()
            downloading = getattr(self, "_mt_setup_downloading", None)
            tts_downloading = getattr(self, "_tts_setup_downloading", None)
            tts_ok = tts_model_ok(tts_active)
            whisper_active = model if model in WHISPER_INFO else "large-v3"
            whisper_downloading = getattr(self, "_whisper_setup_downloading", None)
            component_downloading = getattr(self, "_component_setup_downloading", None)
            any_downloading = bool(downloading or tts_downloading or whisper_downloading or component_downloading)
            setup_busy = self._setup_thread is not None and self._setup_thread.is_alive()
            outer = tk.Frame(top, bg=P["bg"], padx=14, pady=10)
            tk.Label(outer, text="Setup / Models", bg=P["bg"], fg=P["fg"],
                     font=(UI_FAMILY, 11, "bold"), anchor="w").pack(fill="x")
            tk.Label(outer, text="Use the Qwen3-TTS / Whisper / Hy-MT3 dropdowns to choose "
                                  "models and quants; Delete removes files on disk (they can be downloaded again).",
                     bg=P["bg"], fg=P["dim"], font=(UI_FAMILY, 8), justify="left",
                     wraplength=640, anchor="w").pack(fill="x", pady=(2, 8))

            labels = {
                "llama": "llama.cpp runtime",
                "tts_model": "Qwen3-TTS-12Hz-1.7B-Base Q8_0 backbone (1.72 GB)",
                "tts_mmproj": "Qwen3-TTS mmproj Q8_0 (0.42 GB)",
                "voice_ref": "Default voice reference clip",
                "whisper": f"Whisper {model} (Hugging Face cache)",
                "gender": "Gender voice classifier (0.64 MB)",
                "diarize": "Speaker diarization models (polyvoice, ~8.5 MB)",
                "background": "Background voice remover",
                "music_gate": "FireRedVAD music/speech detector (~2.3 MB)",
            }
            if st.get("llama"):
                try:
                    ldir = find_llama_dir()
                    if ldir is not None:
                        total = sum(p.stat().st_size for p in ldir.rglob("*") if p.is_file())
                        if total > 0:
                            labels["llama"] = f"llama.cpp runtime ({format_mt_size(total)})"
                except Exception:
                    pass

            def make_row():
                row = tk.Frame(outer, bg=P["field"], highlightbackground=P["bord"], highlightthickness=1)
                row.pack(fill="x", pady=1)
                inner = tk.Frame(row, bg=P["field"])
                inner.pack(fill="x", padx=8, pady=4)
                return inner, row

            def add_check(inner, ok):
                tk.Label(inner, text="✓" if ok else "✗", bg=P["field"],
                         fg="#1a7f37" if ok else "#d33", font=(UI_FAMILY, 10, "bold"),
                         width=2).pack(side="left")

            infos = {
                "llama": ("llama.cpp runtime",
                          "Local inference server used by Qwen3-TTS and the Hy-MT3 translator. "
                          "Auto-selects a CUDA/Vulkan/CPU build for this PC. Required for dubbing; "
                          "deleting frees disk space and you must Download it again before TTS/translation work."),
                "tts_model": ("Qwen3-TTS backbone",
                              "Text-to-speech voice model (Qwen3-TTS-12Hz-1.7B-Base). Converts translated "
                              "text into the spoken dub using the selected voice.\n\n"
                              "- Q8_0 (~1.72 GB): highest quality default.\n"
                              "- IQ4_XS (~886 MiB): recommended low-VRAM pick, quality near/above Q4_K_M. "
                              "Avoid on NVIDIA Blackwell (RTX 50-series, sm_120) — CUDA kernel issues force "
                              "slower paths.\n"
                              "- Q4_K_M (~988 MiB): safe fallback; use this or Q8_0 on Blackwell.\n\n"
                              "Shares the Q8_0 mmproj companion. Selection is saved as tts_quant and applies "
                              "on next Start."),
                "tts_mmproj": ("Qwen3-TTS mmproj (0.42 GB)",
                               "Multimodal projector paired with the Qwen3-TTS backbone for voice "
                               "conditioning/reference audio. Required together with the backbone."),
                "voice_ref": ("Default voice reference clip",
                              "Bundled reference clip with known transcript used by the Bundled voice "
                              "option. Tiny; always available from assets/ and copied to models/ if needed."),
                "whisper": ("Whisper (speech recognition)",
                            "Captures speech and transcribes it before translation.\n\n"
                            "- small (~0.5 GB): fastest / CPU-friendly; less accurate on dialects/noise.\n"
                            "- medium (~1.5 GB): balanced; ~1.5x faster than large-v3 on GPU "
                            "(~0.2 s less per 9 s chunk).\n"
                            "- large-v3 (~3.1 GB): most accurate (100 languages); heaviest VRAM/latency "
                            "(recommended on 12 GB; with the optional 7B translator, choose medium to fit 12 GB).\n\n"
                            "Stored in the Hugging Face cache; switching applies on next Start."),
                "translator": ("Hy-MT3 translator",
                               "Hy-MT3 translates the Whisper source transcript for all targets "
                               "(including English by default).\n\n"
                               "- 1.8B Q8_0 (~1.82 GB): default, best quality, ~2.2 GB VRAM.\n"
                               "- 1.8B Q4_K_M (~1.29 GB): near-Q8 quality, faster, ~0.54 GB less VRAM.\n\n"
                               "## Optional larger builds:\n\n"
                               "- 7B Q4_K_M (~4.79 GiB): ~5.6 GB VRAM. Works on 12 GB with Whisper medium + "
                               "Q8 TTS (~93.8% VRAM measured live); with large-v3 on 12 GB it reaches ~98.7% "
                               "and is too tight. Best on 16 GB+ with large-v3.\n"
                               "- 30B-A3B Q4_K_M (~18.17 GiB MoE): CUDA uses CPU experts + auto GPU cache "
                               "(90-94% VRAM). Live on 12 GB (~1.3-1.6 s/chunk); faster on 24 GB+.\n\n"
                               "30B tuning tip: 12 GB uses the measured live budget; 16 GB defaults to 4096 MiB, "
                               "24 GB to 8192 MiB, 32 GB+ to 10240 MiB. With 30B selected, the Setup / Models "
                               "section below offers exact cache MiB customization (or automatic) and an "
                               "'Offload everything to GPU' checkbox (greyed out when VRAM is insufficient; "
                               "needs ~28 GB total with Q8 TTS + large-v3). The same values live in opendub-config.json "
                               "as mt_moe_cache_mib / mt_30b_full_gpu. Please report what works or fails at "
                               "https://github.com/rugabunda/OpenDub/issues with GPU, VRAM, cache MiB, peak VRAM "
                               "and latency.\n\n"
                               "Larger models fixed drones/headlines in testing without a glossary. Selection "
                               "is saved as mt_model and applies on next Start.\n\n"
                               "Glossary: models/mt_glossary.txt (source term = target term)."),
                "gender": ("Gender voice classifier (0.64 MB)",
                           "Tiny ONNX classifier used by Match voice to speaker gender to pick a "
                           "male/female bank voice per chunk. Optional; deleting only disables automatic "
                           "gender matching until Download."),
                "diarize": ("Speaker diarization models (polyvoice, ~8.5 MB)",
                            "Embedding/clustering models used by Different voice per speaker (diarization) "
                            "to track speakers across the session. Optional; needs polyvoice on Python 3.12. "
                            "Deleting disables diarization until Download."),
                "background": ("Background voice remover — HarmoChrono / Demucs",
                               "Choose the App-mode background bed backend here (applies live; the Engine "
                               "checkbox 'Keep background music/noise' turns the bed on/off).\n\n"
                               "**HarmoChrono (default)** — tiny real-time 48 kHz stereo splitter (sep_base_48k, "
                               "10 ms hops, ~53 ms algorithmic delay + buffering). Plays the accompaniment stem "
                               "under the continuous dub at Bg (ducked 25% while TTS speaks); original app audio "
                               "still handles Pass through music; Demucs is paused. Prefers GPU FP16 + CUDA Graph "
                               "via the app-local onnxruntime overlay, falls back to CPU INT8. Install adds the "
                               "harmochrono package (~0.06 MB) and downloads FP16+INT8 weights (~46 MB). "
                               "Weights are CC-BY-NC-SA-4.0 (non-commercial).\n\n"
                               "**Demucs** — HT-Demucs vocals ONNX (~158 MB). First bed appears after ~9–15 s. "
                               "Important: Demucs removes ALL vocals — including sung vocals/lyrics in songs — "
                               "leaving instrumental music/noise under the dub. CPU (default) uses no extra VRAM "
                               "but ~5 GB system RAM (working set ~4.9 GiB; private up to ~9.3 GiB); low-RAM PCs "
                               "(e.g. 8 GB) may struggle. GPU (optional) uses ~8.4 GB free VRAM and needs "
                               "onnxruntime-gpu ('Use GPU' / 'Remove GPU runtime' appear when Demucs is selected; "
                               "auto-installs onnxruntime-gpu + CUDA/cuDNN wheels into an app-local overlay).\n\n"
                               "Both backends remove voices; Delete removes the selected backend's model files "
                               "(it becomes unavailable until Install/Download)."),
                "music_gate": ("FireRedVAD AED music/speech detector (~2.3 MB)",
                               "Small CPU-only audio event detector (FireRedVAD AED ONNX, Apache-2.0) used by "
                               "the optional 'Pass through music' checkbox in App mode. Every 0.25 s "
                               "it scores the last 1.5 s of captured audio for speech, singing, and music, and "
                               "adds the selected app's original audio as a layer under the continuous dub "
                               "while music is active.\n\n"
                               "It stays engaged through singing/vocals, brief music gaps, and isolated false "
                               "speech spikes, and removes the original-music layer after music drops below 50% "
                               "and sustained speech (~1.5 s) returns. The dub never stops or mutes; Bg controls "
                               "the music layer's volume; layer transitions use a 0.5 s exponential gain ramp. "
                               "Runs on CPU with the existing onnxruntime (no GPU/VRAM use; ~75-80x realtime). "
                               "Deleting it removes the detector files; 'Pass through music' becomes "
                               "unavailable until Download restores them."),
            }

            def add_download_button(inner, cmd, disabled=False, text="Download"):
                box = tk.Frame(inner, bg="#d32f2f")
                box.pack(side="right")
                tk.Button(box, text=text, command=cmd,
                          state=("disabled" if disabled else "normal"),
                          bg=P["field"], fg=P["fg"],
                          activebackground=P.get("btn_act", P["field"]), activeforeground=P["fg"],
                          disabledforeground=P["dim"], relief="flat", bd=0,
                          padx=7, pady=1, font=(UI_FAMILY, 8)).pack(padx=1, pady=1)

            order = ["llama", "__tts__", "tts_mmproj", "voice_ref", "__whisper__",
                     "__translator__", "gender", "diarize", "background", "music_gate"]
            bg_backend_harmo = bool(self.cfg.get("harmochrono_bed", True))
            disp_to_key = {}
            key_to_disp = {}
            for key in MT_MODELS:
                meta = mt_model_meta(key)
                status = "installed" if mt_model_ok(key) else "download"
                disp = f"{mt_model_display_key(key)} — {status} ({meta['dl']})"
                disp_to_key[disp] = key
                key_to_disp[key] = disp
            tts_disp_to_key = {}
            tts_key_to_disp = {}
            for key in TTS_MODELS:
                meta = tts_model_meta(key)
                status = "installed" if tts_model_ok(key) else "download"
                disp = f"{key} — {status} ({meta['dl']})"
                if key == "IQ4_XS" and is_blackwell(getattr(self, "gpu_cc", None)):
                    disp += " ⚠ Blackwell: use Q4_K_M"
                tts_disp_to_key[disp] = key
                tts_key_to_disp[key] = disp
            for key in order:
                inner, row_frame = make_row()
                bg_note, bg_note_fg = "", P["dim"]
                if key == "__tts__":
                    add_check(inner, tts_ok)
                    tk.Label(inner, text="Qwen3-TTS:", bg=P["field"], fg=P["fg"],
                             font=(UI_FAMILY, 9), anchor="w").pack(side="left", padx=(4, 0))
                    self._info_btn(inner, *infos["tts_model"]).pack(side="left", padx=(1, 0))
                    tcombo = ttk.Combobox(inner, state="readonly", width=36,
                                          values=[tts_key_to_disp[k] for k in TTS_MODELS])
                    tcombo.set(tts_key_to_disp.get(tts_active, ""))
                    tcombo.bind("<<ComboboxSelected>>",
                                lambda _e, c=tcombo, cur=tts_active: self._select_tts_quant(
                                    tts_disp_to_key.get(c.get(), cur)))
                    tcombo.pack(side="left", padx=(8, 0))
                    if tts_downloading == tts_active:
                        tstate = "downloading…"
                    else:
                        tstate = "installed" if tts_ok else "not downloaded"
                    tk.Label(inner, text=tstate, bg=P["field"], fg=P["dim"],
                             font=(UI_FAMILY, 8)).pack(side="left", padx=(8, 0))
                    if not tts_ok:
                        add_download_button(inner,
                                            lambda k=tts_active: self._tts_manager_download(k),
                                            disabled=any_downloading or setup_busy)
                    else:
                        ttk.Button(inner, text="Delete", width=7,
                                   command=lambda: self._delete_tts_model(self._tts_quant_key()),
                                   state=("disabled" if any_downloading or setup_busy else "normal")).pack(side="right")
                    continue
                if key == "__whisper__":
                    wok = whisper_cached(whisper_active)
                    add_check(inner, wok)
                    tk.Label(inner, text="Whisper:", bg=P["field"], fg=P["fg"],
                             font=(UI_FAMILY, 9), anchor="w").pack(side="left", padx=(4, 0))
                    self._info_btn(inner, *infos["whisper"]).pack(side="left", padx=(1, 0))
                    wmap, wvals = {}, []
                    for wk in ("large-v3", "medium", "small"):
                        wi = WHISPER_INFO[wk]
                        wd = f"{wk} — {'installed' if whisper_cached(wk) else 'download'} ({wi['dl']})"
                        wmap[wd] = wk
                        wvals.append(wd)
                    wdisp = next((d for d, k in wmap.items() if k == whisper_active), "")
                    wc = ttk.Combobox(inner, state="readonly", width=36, values=wvals)
                    wc.set(wdisp)
                    wc.bind("<<ComboboxSelected>>",
                            lambda _e, c=wc, cur=whisper_active: self._select_whisper_model(wmap.get(c.get(), cur)))
                    wc.pack(side="left", padx=(8, 0))
                    if whisper_downloading == whisper_active:
                        wstate = "downloading…"
                    else:
                        wstate = "installed" if wok else "not downloaded"
                    tk.Label(inner, text=wstate, bg=P["field"], fg=P["dim"],
                             font=(UI_FAMILY, 8)).pack(side="left", padx=(8, 0))
                    if not wok:
                        add_download_button(inner,
                                            lambda k=whisper_active: self._whisper_manager_download(k),
                                            disabled=any_downloading or setup_busy)
                    else:
                        ttk.Button(inner, text="Delete", width=7,
                                   command=lambda: self._delete_component("whisper"),
                                   state=("disabled" if any_downloading or setup_busy else "normal")).pack(side="right")
                    continue
                if key == "__translator__":
                    ok = mt_model_ok(active)
                    add_check(inner, ok)
                    tk.Label(inner, text="Hy-MT3 translator:", bg=P["field"], fg=P["fg"],
                             font=(UI_FAMILY, 9), anchor="w").pack(side="left", padx=(4, 0))
                    self._info_btn(inner, *infos["translator"]).pack(side="left", padx=(1, 0))
                    combo = ttk.Combobox(inner, state="readonly", width=44,
                                         values=[key_to_disp[k] for k in MT_MODELS])
                    combo.set(key_to_disp.get(active, ""))
                    combo.bind("<<ComboboxSelected>>",
                               lambda _e, c=combo: self._select_mt_model(disp_to_key.get(c.get(), active)))
                    combo.pack(side="left", padx=(8, 0))
                    if downloading == active:
                        state_txt = "downloading…"
                    else:
                        state_txt = "installed" if ok else "not downloaded"
                    tk.Label(inner, text=state_txt, bg=P["field"], fg=P["dim"],
                             font=(UI_FAMILY, 8)).pack(side="left", padx=(8, 0))
                    if not ok:
                        add_download_button(inner,
                                            lambda k=active: self._mt_manager_download(k),
                                            disabled=any_downloading or setup_busy)
                    else:
                        ttk.Button(inner, text="Delete", width=7,
                                   command=lambda: self._delete_mt_model(self._mt_model_key()),
                                   state=("disabled" if any_downloading or setup_busy else "normal")).pack(side="right")
                    continue
                component_key = ("harmochrono" if bg_backend_harmo else "background") \
                    if key == "background" else key
                ok = bool(st.get(component_key))
                add_check(inner, ok)
                if key == "background":
                    tk.Label(inner, text="Background voice remover:", bg=P["field"], fg=P["fg"],
                             font=(UI_FAMILY, 9), anchor="w").pack(side="left", padx=(4, 0))
                    self._info_btn(inner, *infos["background"]).pack(side="left", padx=(1, 0))
                    self.v_setup_bg_backend = tk.StringVar(
                        value="HarmoChrono (default)" if bg_backend_harmo else "Demucs")
                    cb_bg = ttk.Combobox(inner, textvariable=self.v_setup_bg_backend, state="readonly",
                                         width=23, values=["HarmoChrono (default)", "Demucs"])
                    cb_bg.pack(side="left", padx=(8, 0))
                    cb_bg.bind("<<ComboboxSelected>>",
                               lambda _e, c=cb_bg: self._on_bg_backend_select(
                                   str(c.get()).startswith("HarmoChrono")))
                else:
                    tk.Label(inner, text=labels.get(key, COMPONENT_NAMES.get(key, key)), bg=P["field"],
                             fg=P["fg"], font=(UI_FAMILY, 9), anchor="w").pack(side="left", padx=(4, 0))
                    if key in infos:
                        self._info_btn(inner, *infos[key]).pack(side="left", padx=(1, 0))
                bg_local_gpu = False
                bg_install = getattr(self, "_bg_gpu_install_state", "idle")
                bg_overlay_present = False
                bg_probe_ready = False
                if key == "background":
                    if bg_backend_harmo:
                        bg_note = ("HarmoChrono selected (default) — Demucs paused; GPU FP16 + CUDA Graph "
                                   "preferred, CPU INT8 fallback; weights CC-BY-NC-SA-4.0 (non-commercial)")
                        bg_note_fg = P["dim"]
                    else:
                        # Never block the UI on the ~9 s fresh-subprocess ORT probe; use cached result
                        # or paint a checking state and refresh when the background probe finishes.
                        bg_probe = getattr(self, "_bg_ort_probe_info", None)
                        if bg_probe is None:
                            try:
                                self._ensure_bg_ort_probe()
                            except Exception:
                                pass
                            bg_overlay_present = _local_gpu_overlay_present()
                            bg_cuda_ok = False
                        else:
                            bg_probe_ready = True
                            bg_cuda_ok = "CUDAExecutionProvider" in set(bg_probe.get("providers") or [])
                            bg_local_gpu, _bg_overlay = _local_gpu_overlay_info(bg_probe)
                            bg_overlay_present = bool(_bg_overlay and _bg_overlay.is_dir())
                        bg_stack_ok = self._bg_gpu_compatible()
                        bg_gpu_var = tk.BooleanVar(
                            value=(normalize_background_device(self.cfg.get("keep_background_device")) == "cuda"
                                   and bg_stack_ok))
                        self.v_setup_bg_gpu = bg_gpu_var
                        ttk.Checkbutton(inner, text="Use GPU", variable=bg_gpu_var,
                                        command=lambda v=bg_gpu_var: self._on_background_device_toggle(v.get()),
                                        state=("disabled" if (bg_install == "installing" or not bg_stack_ok) else "normal")
                                        ).pack(side="left", padx=(10, 0))
                        if bg_install == "installing":
                            bg_note, bg_note_fg = "installing onnxruntime-gpu… (see log)", "#d9a441"
                        elif not bg_stack_ok:
                            bg_note = ("GPU Demucs needs ~8.4 GB free VRAM — not available with the current "
                                       "translator stack (CPU fallback)")
                            bg_note_fg = "#d9a441"
                        elif not bg_probe_ready:
                            bg_note, bg_note_fg = "checking CUDA runtime…", P["dim"]
                        elif not bg_cuda_ok and bg_overlay_present:
                            bg_note = "onnxruntime-gpu installed — CUDA 13/cuDNN 9 unavailable, CPU fallback"
                            bg_note_fg = "#d9a441"
                        elif not bg_cuda_ok:
                            bg_note = ("CUDA provider missing (needs onnxruntime-gpu) — "
                                       "auto-installs on selection / CPU fallback")
                            bg_note_fg = "#d9a441"
                targets = self._component_delete_targets(component_key)
                if ok and any(Path(t).exists() for t in targets):
                    ttk.Button(inner, text="Delete", width=7,
                               command=lambda k=component_key: self._delete_component(k),
                               state=("disabled" if any_downloading or setup_busy else "normal")).pack(side="right")
                elif not ok:
                    if component_downloading == component_key:
                        tk.Label(inner, text="downloading…", bg=P["field"], fg=P["dim"],
                                 font=(UI_FAMILY, 8)).pack(side="right", padx=(0, 6))
                    add_download_button(inner,
                                        lambda k=component_key: self._component_manager_download(k),
                                        disabled=any_downloading or setup_busy,
                                        text=("Install" if component_key == "harmochrono" else "Download"))
                if key == "background" and not bg_backend_harmo and (bg_local_gpu if bg_probe_ready else bg_overlay_present) and bg_install != "installing":
                    ttk.Button(inner, text="Remove GPU runtime",
                               command=self._remove_onnxruntime_gpu,
                               state=("disabled" if any_downloading or setup_busy else "normal")
                               ).pack(side="right", padx=(4, 0))
                if key == "background" and bg_note:
                    # Below the controls and wrapped: long status text must not widen the window.
                    tk.Label(row_frame, text=bg_note, bg=P["field"], fg=bg_note_fg,
                             font=(UI_FAMILY, 8), justify="left", anchor="w",
                             wraplength=600).pack(fill="x", padx=(30, 8), pady=(0, 5))
            foot = tk.Frame(outer, bg=P["bg"])
            foot.pack(fill="x", pady=(8, 0))
            if downloading:
                status_text = f"Downloading {mt_model_spec(downloading)['file']}… (see log)"
            elif tts_downloading:
                status_text = f"Downloading {tts_model_spec(tts_downloading)['file']}… (see log)"
            elif whisper_downloading:
                status_text = f"Downloading Whisper {whisper_downloading}… (see log)"
            elif component_downloading:
                status_text = f"Downloading {component_downloading}… (see log)"
            else:
                status_text = (f"TTS: {tts_model_spec(tts_active)['label']} · "
                               f"Translator: {mt_model_spec(active)['label']} · "
                               f"Whisper: {whisper_active}")
            tk.Label(foot, text=status_text, bg=P["bg"], fg=P["fg"],
                     font=(UI_FAMILY, 8)).pack(side="left")
            ttk.Button(foot, text="Close", command=self._close_mt_manager).pack(side="right")
            bg_selected_ok = st.get("harmochrono" if bg_backend_harmo else "background")
            other_missing = any(not ok for k, ok in st.items() if k not in ("background", "harmochrono"))
            if (other_missing or not bg_selected_ok or not whisper_cached(whisper_active)
                    or not mt_model_ok(active) or not tts_ok):
                busy = any_downloading or setup_busy
                ttk.Button(foot, text="Download all missing models",
                           command=lambda: self._download_missing_components(confirm=True),
                           state=("disabled" if busy else "normal")).pack(side="right", padx=(0, 6))
            for w in old_children:
                try:
                    w.destroy()
                except Exception:
                    pass
            outer.pack(fill="both", expand=True)
            if active == "30B_A3B_Q4_K_M":
                try:
                    self._build_setup_moe_cache_section(top, P)
                except Exception as e:
                    self._ui_log(f"30B MoE cache section error: {_short_err(e)}")
            top.update_idletasks()
            w, h = top.winfo_reqwidth(), top.winfo_reqheight()
            top.minsize(w, h)
            top.geometry(f"{w}x{h}")
        except Exception as e:
            try:
                if outer is not None and not outer.winfo_ismapped():
                    outer.destroy()
            except Exception:
                pass
            self._ui_log(f"models manager error: {_short_err(e)}")

    def _setup_moe_cache_info(self):
        """Return (auto_default_mib, total_vram_mb, reserve_mb, full_gpu_fits, demucs_gpu_active)."""
        try:
            vram = self.hw[0] if getattr(self, "hw", None) else None
        except Exception:
            vram = None
        try:
            reserve = live_stack_peak_mib(self.v_model.get(), self._tts_quant_key())
        except Exception:
            reserve = 8286
        demucs_gpu = bool(self._bg_gpu_wanted() and self._bg_gpu_compatible())
        try:
            auto = moe_cache_mib(vram, reserve, demucs_gpu=demucs_gpu)
        except Exception:
            auto = 0
        try:
            fits = moe_full_gpu_fits(vram, reserve, "30B_A3B_Q4_K_M", demucs_gpu=demucs_gpu)
        except Exception:
            fits = False
        return int(auto), vram, int(reserve), bool(fits), demucs_gpu

    def _build_setup_moe_cache_section(self, parent, P):
        """Custom 30B-A3B MoE cache + full-GPU section shown below Setup / Models for 30B."""
        sec = tk.Frame(parent, bg=P["bg"], padx=14, pady=10)
        sec.pack(side="bottom", fill="x", pady=(6, 0))
        tk.Label(sec, text="30B-A3B MoE GPU cache customization", bg=P["bg"], fg=P["fg"],
                 font=(UI_FAMILY, 10, "bold"), anchor="w").pack(fill="x")
        auto, vram, reserve, full_fits, demucs_gpu = self._setup_moe_cache_info()
        cur = normalize_moe_cache_override(self.cfg.get("mt_moe_cache_mib"))
        full_on = bool(self.cfg.get("mt_30b_full_gpu", False)) and full_fits
        gpu_txt = (f"{vram} MiB VRAM" if vram else "VRAM unknown")
        default_txt = (f"Defaults: 12 GB uses the measured live budget ({auto} MiB here); "
                       "16 GB → 4096 MiB; 24 GB → 8192 MiB; 32 GB+ → 10240 MiB.")
        if demucs_gpu:
            default_txt += f" GPU Demucs reserve {GPU_DEMUCS_PEAK_MIB} MiB included."
        elif self._bg_gpu_wanted():
            default_txt += " GPU Demucs does not fit with this stack — CPU fallback active."
        tk.Label(sec, text=default_txt, bg=P["bg"], fg=P["dim"], font=(UI_FAMILY, 8),
                 justify="left", wraplength=640, anchor="w").pack(fill="x", pady=(2, 0))
        state_txt = ("Full GPU offload" if full_on else
                     ("Automatic" if cur is None else f"Manual {cur} MiB"))
        self.lbl_setup_moe_cache_state = tk.Label(
            sec, text=f"{state_txt} — current GPU: {gpu_txt}; automatic default {auto} MiB.",
            bg=P["bg"], fg=P["fg"], font=(UI_FAMILY, 8), anchor="w")
        self.lbl_setup_moe_cache_state.pack(fill="x", pady=(2, 4))
        row = tk.Frame(sec, bg=P["bg"])
        row.pack(fill="x")
        tk.Label(row, text="GPU expert cache (MiB):", bg=P["bg"], fg=P["fg"],
                 font=(UI_FAMILY, 9)).pack(side="left")
        self.v_setup_moe_cache = tk.StringVar(value=("" if cur is None else str(cur)))
        self.ent_setup_moe_cache = ttk.Entry(row, textvariable=self.v_setup_moe_cache, width=10,
                                             state=("disabled" if full_on else "normal"))
        self.ent_setup_moe_cache.pack(side="left", padx=(6, 0))
        self.ent_setup_moe_cache.bind("<Return>", lambda _e: self._apply_setup_moe_cache())
        enable = ("disabled" if full_on else "normal")
        self.btn_setup_moe_apply = ttk.Button(row, text="Apply", state=enable,
                                              command=self._apply_setup_moe_cache)
        self.btn_setup_moe_apply.pack(side="left", padx=(6, 0))
        self.btn_setup_moe_auto = ttk.Button(
            row, text="Use automatic", state=enable,
            command=lambda: self._apply_setup_moe_cache(reset=True))
        self.btn_setup_moe_auto.pack(side="left", padx=(4, 0))
        tk.Label(sec, text="Enter exact MiB (0 disables the GPU expert cache; max 16384). "
                           "Blank or 'auto' uses the default. Applies on next translator start.",
                 bg=P["bg"], fg=P["dim"], font=(UI_FAMILY, 8), justify="left",
                 wraplength=640, anchor="w").pack(fill="x", pady=(4, 0))
        self.v_setup_mt_full_gpu = tk.BooleanVar(value=full_on)
        self.chk_setup_mt_full_gpu = ttk.Checkbutton(
            sec, text="Offload everything to GPU (all 30B layers, no CPU experts)",
            variable=self.v_setup_mt_full_gpu, command=self._on_setup_moe_full_gpu_toggle,
            state=("normal" if full_fits else "disabled"))
        self.chk_setup_mt_full_gpu.pack(anchor="w", pady=(6, 0))
        req = moe_full_gpu_required_mib("30B_A3B_Q4_K_M", reserve, demucs_gpu=demucs_gpu)
        if full_fits:
            full_txt = (f"Fits on this GPU: full GPU needs ~{req} MiB + 512 MiB headroom; "
                        "ignores the cache field while checked.")
        else:
            full_txt = (f"Greyed out: full GPU needs ~{req} MiB + 512 MiB headroom for this stack; "
                        f"this GPU has {vram or 0} MiB.")
        tk.Label(sec, text=full_txt, bg=P["bg"], fg=P["dim"], font=(UI_FAMILY, 8),
                 justify="left", wraplength=640, anchor="w").pack(fill="x", pady=(2, 0))

    def _apply_setup_moe_cache(self, reset=False):
        raw = "" if reset else str(self.v_setup_moe_cache.get() or "").strip()
        if raw.lower() in ("", "auto"):
            val = None
        else:
            try:
                val = int(raw)
            except Exception:
                self._ui_log(f"30B MoE cache: enter a whole number of MiB (0–{MOE_CACHE_MAX_MIB}) "
                             "or leave blank for automatic")
                return
            if val < 0 or val > MOE_CACHE_MAX_MIB:
                self._ui_log(f"30B MoE cache: {val} out of range (0–{MOE_CACHE_MAX_MIB} MiB)")
                return
        self.cfg["mt_moe_cache_mib"] = val
        if self.engine is not None:
            try:
                self.engine.cfg["mt_moe_cache_mib"] = val
            except Exception:
                pass
        self._save_cfg()
        auto, _vram, _reserve, _fits, _demucs_gpu = self._setup_moe_cache_info()
        if val is None:
            self._ui_log(f"30B MoE cache: automatic default ({auto} MiB for this GPU) — "
                         "applies on next translator start")
        else:
            self._ui_log(f"30B MoE cache: {val} MiB manual — applies on next translator start")
        try:
            self._refresh_mt_manager()
        except Exception:
            pass

    def _on_setup_moe_full_gpu_toggle(self, *_):
        want = bool(self.v_setup_mt_full_gpu.get())
        _auto, vram, reserve, fits, demucs_gpu = self._setup_moe_cache_info()
        if want and not fits:
            self.v_setup_mt_full_gpu.set(False)
            req = moe_full_gpu_required_mib("30B_A3B_Q4_K_M", reserve, demucs_gpu=demucs_gpu)
            self._ui_log(f"30B full GPU offload unavailable: needs ~{req} MiB + 512 MiB headroom; "
                         f"GPU has {vram or 0} MiB — staying hybrid")
            return
        self.cfg["mt_30b_full_gpu"] = want
        if self.engine is not None:
            try:
                self.engine.cfg["mt_30b_full_gpu"] = want
            except Exception:
                pass
        self._save_cfg()
        if want:
            self._ui_log("30B full GPU offload: on — all layers on GPU, ignores cache; "
                         "applies on next translator start")
        else:
            self._ui_log("30B full GPU offload: off — hybrid CPU experts + GPU cache")
        self._enforce_bg_gpu_compat()
        try:
            self._refresh_mt_manager()
        except Exception:
            pass

    def _preview_voice(self):
        # snapshot Tk state on the UI thread (Tk calls from worker threads can hang)
        label = self.v_voice.get()
        ref_p = self.v_ref.get().strip()
        ref_t = self.v_reftext.get().strip()
        asset_p = self._voice_map.get(label)
        out_name = self.v_out.get().strip()          # "Play dub to" selection (device/sink description)
        prev_code = self._current_target_code()      # preview speaks the current target language
        eng_play = self.engine.playing if self.engine is not None else None
        ev = threading.Event()
        old_ev, self._preview_abort = self._preview_abort, ev
        if old_ev is not None:
            old_ev.set()                             # a new preview click aborts the previous one

        def run():
            try:
                if label in REALTIME_CLONE_LABELS:
                    self._ui_log("realtime clone has no clip to preview — it clones the live speaker while dubbing")
                    return
                if not self._ensure_server():
                    self._ui_log("TTS server not available")
                    return
                body = {"input": PREVIEW_TEXTS.get(prev_code, PREVIEW_TEXTS["en"]), "lang": prev_code}
                if label == CUSTOM_VOICE_LABEL:
                    if not ref_p or not os.path.isfile(ref_p):
                        self._ui_log("custom voice: pick a reference clip first")
                        return
                    body["speaker_ref_b64"] = base64.b64encode(open(ref_p, "rb").read()).decode("ascii")
                    if ref_t:
                        body["speaker_ref_text"] = ref_t
                elif asset_p and os.path.isfile(asset_p):
                    body["speaker_ref_b64"] = base64.b64encode(open(asset_p, "rb").read()).decode("ascii")
                elif resolve_default_ref() is not None:
                    body["speaker_ref_b64"] = base64.b64encode(resolve_default_ref().read_bytes()).decode("ascii")
                    body["speaker_ref_text"] = DEFAULT_REF_TEXT
                r = _http().post(TTS_URL + "/tts", json=body, timeout=120, headers=AUTH_HEADERS)
                if r.status_code != 200:
                    self._ui_log(f"preview failed: HTTP {r.status_code}")
                    return
                if ev.is_set():
                    return
                if IS_WIN:
                    self._play_preview_win(r.content, out_name, ev, eng_play)
                else:
                    import pulse
                    sink = next((s["name"] for s in pulse.list_sinks()
                                 if out_name in (s["description"], s["name"])), None)
                    f = TMP / f"preview-{os.getpid()}-{int(time.time() * 1000)}.wav"
                    f.write_bytes(r.content)
                    if eng_play is not None:
                        eng_play.set()               # loopback capture skips the preview (no self-dub)
                    try:
                        pulse.play_file(str(f), device=sink)
                    finally:
                        if eng_play is not None:
                            eng_play.clear()
                        try:
                            f.unlink()
                        except Exception:
                            pass
            except Exception as e:
                self._ui_log(f"preview error: {e}")

        threading.Thread(target=run, daemon=True, name="opendub-preview").start()

    def _play_preview_win(self, wav_content, out_name, ev, eng_play=None):
        """Play the preview WAV on the selected Windows output device (not winsound/default device) and
        hold the engine's `playing` flag while it sounds so a live dub does not re-capture it."""
        p = pa.PyAudio()
        st = None
        try:
            dev = DubEngine._output_device_info(self, p, out_name)
            if dev is None:
                raise RuntimeError("no output device found")
            sr = int(dev["defaultSampleRate"])
            ch = max(1, min(2, int(dev.get("maxOutputChannels") or 2)))
            au = wav_bytes_to_float(wav_content, sr)
            frames = np.repeat(au[:, None], ch, axis=1).astype(np.float32)
            old = getattr(self, "_preview_stream", None)
            if old is not None:
                try:
                    old.abort_stream()
                except Exception:
                    pass
            st = p.open(format=pa.paFloat32, channels=ch, rate=sr, output=True,
                        output_device_index=dev["index"], frames_per_buffer=1024)
            self._preview_stream = st
            if eng_play is not None:
                eng_play.set()
            for k in range(0, len(frames), 2048):
                if ev.is_set() or self._preview_abort is not ev:
                    break
                st.write(frames[k:k + 2048].tobytes())
        finally:
            try:
                if st is not None:
                    st.stop_stream()
            except Exception:
                pass
            try:
                if st is not None:
                    st.close()
            except Exception:
                pass
            if getattr(self, "_preview_stream", None) is st:
                self._preview_stream = None
            if eng_play is not None:
                eng_play.clear()
            try:
                p.terminate()
            except Exception:
                pass

    # ---------- start / stop ----------
    def _current_target_code(self):
        """Effective output-language code picked in the UI ('auto' already resolved)."""
        return resolve_target_code(target_ui_code(self.v_target.get()))

    def _current_uses_mt(self):
        """Whether the current UI selection requires Hy-MT3 (English default yes; direct fallback no)."""
        return target_uses_mt(self._current_target_code(), {"english_via_mt": bool(self.v_english_mt.get())})

    def _engine_uses_mt(self):
        """Whether the running engine's current route requires Hy-MT3."""
        try:
            eng = self.engine
            if eng is not None and hasattr(eng, "current_uses_mt"):
                return bool(eng.current_uses_mt())
            if eng is not None:
                return target_uses_mt(resolve_target_code(eng.cfg.get("target_lang")),
                                      {"english_via_mt": eng.cfg.get("english_via_mt", True)})
        except Exception:
            pass
        return target_uses_mt(self._engine_target_code(), {"english_via_mt": self.cfg.get("english_via_mt", True)})

    def _engine_target_code(self):
        """Effective target language code the live engine is actually running with."""
        try:
            eng = self.engine
            if eng is not None and hasattr(eng, "current_target_code"):
                return eng.current_target_code()
            return resolve_target_code(self.engine.cfg.get("target_lang"))
        except Exception:
            return "en"

    def _engine_target_label(self):
        code = self._engine_target_code()
        return next((l for c, l, _ in TARGET_LANGS if c == code), "English")

    def _revert_target_to_engine(self):
        lbl = self._engine_target_label()
        self.v_target.set(_ui_target_label(lbl))
        self._save_cfg()
        self._ui_log(f"target language kept at {lbl} (dubbing still running in it)")

    # ---------- capture target (mode / app / loopback device): applied live while dubbing ----------
    def _ui_capture_target(self):
        """Normalized capture target from the UI (same shape as DubEngine._norm_target)."""
        mode = (self.v_mode.get() or "loopback").lower()
        pid = int(self.app_map.get(self.v_app.get(), 0) or 0)
        return DubEngine._norm_target(mode, pid, self.v_cap.get(), self.v_mic.get())

    def _revert_capture_to_engine(self):
        have = self.engine.target() if self.engine is not None else {}
        if have.get("mode") == "app":
            self.v_mode.set("app")
            sel = next((k for k, v in self.app_map.items() if v == have.get("pid")), "")
            if sel:
                self.v_app.set(sel)
        elif have.get("mode") == "mic":
            self.v_mode.set("mic")
            self.v_mic.set(have.get("mic") or "")
        else:
            self.v_mode.set("loopback")
            if have.get("capture"):
                self.v_cap.set(have["capture"])
        self._update_capture_mode_ui()
        self._save_cfg()

    def _on_capture_change(self, *_):
        """Capture mode / app / device picked: save it, and if dubbing is live switch capture without restarting."""
        self._update_capture_mode_ui()
        self._save_cfg()
        self._sync_engine_capture()

    def _sync_engine_capture(self, quiet=False):
        if self.engine is None or self.engine_busy:
            return
        want = self._ui_capture_target()
        have = self.engine.target()
        if want == have:
            return
        if want["mode"] == "app" and not want["pid"]:
            if quiet:
                return
            self._dialog("OpenDub", "App mode: pick the stream app from the list (or use System loopback).")
            self._revert_capture_to_engine()
            return
        if want["mode"] == "app" and IS_WIN and find_silent_sink() is None:
            if quiet:
                return
            choice = self._dialog(
                "OpenDub — silent output device needed",
                "App mode (Mute and Dub Over) needs a free virtual output device to park the original audio:\n\n"
                "  • VB-CABLE (free, lightweight) or Voicemeeter — both from VB-Audio\n\n"
                "Open the download page, install it (run the setup as administrator, then reboot), "
                "click Refresh and try again.\n"
                "Or keep using System loopback: the original stays audible and the dub plays over it.",
                yesno=True, ok_text="Open download page", extra=("Keep System loopback", "loopback"))
            if choice == "loopback":
                self.v_mode.set("loopback")
                self._save_cfg()
            elif choice:
                try:
                    import webbrowser
                    webbrowser.open(VB_CABLE_PAGE)
                except Exception:
                    pass
            self._revert_capture_to_engine()
            return
        if want["mode"] == "mic" and not want["mic"]:
            if quiet:
                return
            self._dialog("OpenDub", "Microphone mode: pick an input device from the list (or click Refresh).")
            self._revert_capture_to_engine()
            return
        self.engine.retarget(want["mode"], want["pid"], want["capture"], want["mic"])

    def _on_target_change(self, *_):
        """Target language picked: save it, switch a live engine in place (no restart), manage Hy-MT3."""
        self._save_cfg()
        tl = self._current_target_code()
        tlbl = next((l for c, l, _ in TARGET_LANGS if c == tl), tl)
        need_mt = self._current_uses_mt()
        if self.engine is None or self.engine_busy:
            if tl == "en" and mt_healthy(0.5):
                threading.Thread(target=self._release_mt_server, args=("target language is English",),
                                 daemon=True).start()
            return
        if tl == self._engine_target_code() and need_mt == self._engine_uses_mt():
            return
        if getattr(self, "_restart_after_mt", False):
            return                                  # translator download already pending; uses latest selection
        if need_mt and not mt_model_ok(self._mt_model_key()):
            spec = mt_model_spec(self._mt_model_key())
            if tl == "en":
                msg = (f"English now uses the {spec['label']} translator (Apache-2.0, {spec['dl']}, "
                       "runs in the same llama.cpp runtime) by default, matching the other targets and "
                       "preserving the source transcript before translation.\n\n"
                       f"Download {spec['file']} into models\\ now? Dubbing restarts in the new route automatically when "
                       "the download finishes.\n\nTo use faster direct Whisper translate instead, uncheck "
                       "'Hy-MT3 for English'.")
            else:
                msg = (f"Target language '{tlbl}' uses the {spec['label']} translator (Apache-2.0, {spec['dl']}, "
                       "runs in the same llama.cpp runtime).\n\n"
                       f"Download {spec['file']} into models\\ now? Dubbing restarts in the new language automatically when "
                       "the download finishes.")
            if self._dialog("OpenDub — translator model needed", msg, yesno=True):
                self._ui_log(f"setup: downloading {spec['file']} ({spec['dl']})…")
                self._restart_after_mt = True
                threading.Thread(target=self._download_mt_worker, daemon=True).start()
            else:
                self._revert_target_to_engine()
            return
        self._apply_target_live(tl, tlbl)

    def _on_english_mt_toggle(self, *_):
        """English route checkbox: transcribe→Hy-MT3 (default) vs direct Whisper translate fallback."""
        self._save_cfg()
        if self._current_target_code() != "en":
            return                                  # other targets always use Hy-MT3
        want = bool(self.v_english_mt.get())
        if self.engine is None or self.engine_busy:
            if not want and mt_healthy(0.5):
                threading.Thread(target=self._release_mt_server, args=("English direct translate selected",),
                                 daemon=True).start()
            return
        if self._engine_uses_mt() == want:
            return
        if getattr(self, "_restart_after_mt", False):
            return
        if want and not mt_model_ok(self._mt_model_key()):
            spec = mt_model_spec(self._mt_model_key())
            if self._dialog(
                    "OpenDub — translator model needed",
                    f"Using Hy-MT3 for English requires the {spec['label']} translator (Apache-2.0, {spec['dl']}, "
                    "runs in the same llama.cpp runtime).\n\n"
                    f"Download {spec['file']} into models\\ now? English switches automatically when the download finishes.",
                    yesno=True):
                self._ui_log(f"setup: downloading {spec['file']} ({spec['dl']})…")
                self._restart_after_mt = True
                threading.Thread(target=self._download_mt_worker, daemon=True).start()
            else:
                self.v_english_mt.set(False)
                self._save_cfg()
            return
        self._apply_english_mt_live(want)

    def _on_mt_same_lang_bypass_toggle(self, *_):
        """Original checkbox: original-audio bypass + automatic transcript log on same language."""
        mode = "bypass" if bool(self.v_mt_same_lang_bypass.get()) else "off"
        self.cfg["mt_same_lang_bypass"] = mode
        if mode == "bypass":
            # Bypass must stay unlocked so Auto can detect a new language and resume dubbing.
            try:
                if getattr(self, "v_lang_lock", None) is not None and self.v_lang_lock.get():
                    self.v_lang_lock.set(False)
                self.cfg["lang_lock"] = False
                if self.engine is not None:
                    self.engine.cfg["lang_lock"] = False
            except Exception:
                pass
        if self.engine is not None:
            try:
                self.engine.cfg["mt_same_lang_bypass"] = mode
                if mode == "off":
                    self.engine.clear_mt_bypass()
            except Exception:
                pass
        try:
            self._update_lang_lock_state()
        except Exception:
            pass
        if mode == "off":
            self._ui_log("same-language bypass: off — normal dubbing resumed; Hy-MT3/TTS and Demucs background active")
        else:
            self._ui_log("same-language bypass: on — skip Hy-MT3/TTS, pass through only the selected app (Demucs muted), "
                         "log transcript; source Lock disabled (Auto follows language changes)")
        self._save_cfg()

    def _update_music_ramp_ui(self, *_):
        """Ramp controls follow Pass through music on the Demucs backend; HarmoChrono bed is already
        continuous/low-latency, so ramp holds restarting per gate entry would cause 10%-of-Bg dips."""
        try:
            passthrough = bool(self.v_music_passthrough.get())
            harmo = bool((getattr(self, "cfg", None) or {}).get("harmochrono_bed", True))
            allowed = passthrough and not harmo
            if allowed:
                pref = bool(getattr(self, "_music_ramp_pref",
                                    self.cfg.get("music_ramp_enabled", False)))
                try:
                    self.v_music_ramp.set(pref)
                except Exception:
                    pass
                self.chk_music_ramp.state(["!disabled"])
            else:
                if harmo and passthrough:
                    self._music_ramp_pref = bool(self.v_music_ramp.get())
                try:
                    self.v_music_ramp.set(False)
                except Exception:
                    pass
                self.chk_music_ramp.state(["disabled"])
            ramp_on = bool(self.v_music_ramp.get()) if allowed else False
            sub_state = ["!disabled"] if (allowed and ramp_on) else ["disabled"]
            for name in ("lbl_music_ramp_start_title", "sc_music_ramp_start", "lbl_music_ramp_start",
                         "lbl_music_ramp_hold_title", "sp_music_ramp_hold",
                         "lbl_music_ramp_seconds_title", "sp_music_ramp_seconds"):
                w = getattr(self, name, None)
                if w is not None:
                    w.state(sub_state)
        except Exception:
            pass

    def _on_music_passthrough_toggle(self, *_):
        """Live opt-in FireRedVAD pre-gate: pass original audio during clear non-vocal music."""
        want = bool(self.v_music_passthrough.get())
        self.cfg["music_passthrough"] = want
        if want:
            pref = bool(self.cfg.get("music_ramp_enabled", getattr(self, "_music_ramp_pref", False)))
            self._music_ramp_pref = pref
            try:
                self.v_music_ramp.set(pref)
            except Exception:
                pass
        else:
            self._music_ramp_pref = bool(self.cfg.get("music_ramp_enabled",
                                                      getattr(self, "_music_ramp_pref", False)))
            try:
                self.v_music_ramp.set(False)
            except Exception:
                pass
        if self.engine is not None:
            try:
                self.engine.cfg["music_passthrough"] = want
                self.engine.cfg["music_ramp_enabled"] = (bool(self._music_ramp_pref) if want else False)
                self.engine.set_music_passthrough(want)
            except Exception as e:
                self._log_swallowed("music passthrough toggle", e)
        upd = getattr(self, "_update_music_ramp_ui", None)
        if callable(upd):
            upd()
        if want:
            self._ui_log("music passthrough: on — FireRedVAD runs on CPU (1.5 s window / 0.25 s hop) in App mode; "
                         "the dub keeps playing continuously and original app music is layered underneath while "
                         "music is active (Demucs bed muted); it stays engaged through vocals until music really drops")
        else:
            self._ui_log("music passthrough: off — normal dubbing resumed")
        self._save_cfg()

    def _on_music_ramp_toggle(self, *_):
        vp = getattr(self, "v_music_passthrough", None)
        passthrough = bool(vp.get()) if vp is not None else bool(self.cfg.get("music_passthrough", True))
        if not passthrough:
            try:
                self.v_music_ramp.set(False)
            except Exception:
                pass
            upd = getattr(self, "_update_music_ramp_ui", None)
            if callable(upd):
                upd()
            return
        want = bool(self.v_music_ramp.get())
        self._music_ramp_pref = want
        self.cfg["music_ramp_enabled"] = want
        if self.engine is not None:
            try:
                self.engine.cfg["music_ramp_enabled"] = want
            except Exception:
                pass
        upd = getattr(self, "_update_music_ramp_ui", None)
        if callable(upd):
            upd()
        if want:
            pct = int(round(float(self.cfg.get("music_ramp_start_percent", 10))))
            hold = float(self.cfg.get("music_ramp_hold_seconds", 15.0))
            ramp_s = float(self.cfg.get("music_ramp_seconds", 2.0))
            self._ui_log(f"music ramp-up: on — each music entry fades in briefly to {pct}% of Bg, "
                         f"holds {hold:g} s, then ramps over {ramp_s:g} s to 100% of current Bg "
                         "(applies on next music entry)")
        else:
            self._ui_log("music ramp-up: off — music layer uses the normal 0.5 s fade to current Bg")
        self._save_cfg()

    def _on_music_ramp_start_change(self, *_):
        try:
            pct = int(round(max(0.0, min(100.0, float(self.v_music_ramp_start.get())))))
        except Exception:
            return
        try:
            self.lbl_music_ramp_start.config(text=f"{pct}%")
        except Exception:
            pass
        self.cfg["music_ramp_start_percent"] = pct
        if self.engine is not None:
            try:
                self.engine.cfg["music_ramp_start_percent"] = pct
            except Exception:
                pass

    def _on_music_ramp_hold_change(self, *_):
        try:
            hold = max(0.0, min(120.0, round(float(str(self.v_music_ramp_hold.get()).strip().replace(",", ".")), 2)))
        except Exception:
            hold = float(self.cfg.get("music_ramp_hold_seconds", 15.0))
        try:
            self.v_music_ramp_hold.set(f"{hold:g}")
        except Exception:
            pass
        self.cfg["music_ramp_hold_seconds"] = hold
        if self.engine is not None:
            try:
                self.engine.cfg["music_ramp_hold_seconds"] = hold
            except Exception:
                pass
        self._save_cfg()

    def _on_music_ramp_seconds_change(self, *_):
        try:
            sec = max(0.1, min(8.0, round(float(str(self.v_music_ramp_seconds.get()).strip().replace(",", ".")), 2)))
        except Exception:
            sec = float(self.cfg.get("music_ramp_seconds", 2.0))
        try:
            self.v_music_ramp_seconds.set(f"{sec:g}")
        except Exception:
            pass
        self.cfg["music_ramp_seconds"] = sec
        if self.engine is not None:
            try:
                self.engine.cfg["music_ramp_seconds"] = sec
            except Exception:
                pass
        self._save_cfg()

    def _apply_english_mt_live(self, want, why=None):
        """Switch the running engine between English transcribe→Hy-MT3 and direct translate."""
        eng = self.engine
        if eng is None or self.engine_busy:
            return
        if not eng.set_english_via_mt(bool(want)):
            return
        self._ui_log((why or ("English → Hy-MT3 (transcribe first)" if want
                              else "English → direct Whisper translate (fallback)")) + " — live")
        self._save_cfg()
        if want:
            self._cancel_mt_release()
            self._mt_starting = True
            threading.Thread(target=self._ensure_mt_for_engine, args=(eng,), daemon=True,
                             name="opendub-mt-start").start()
        else:
            self._schedule_mt_release("English direct translate selected", 1.5)

    def _apply_target_live(self, code, label=None, why=None):
        """Switch the live engine's target language/route in place (no whisper reload, no capture restart).
        Routes needing Hy-MT3 start it first (the worker waits); direct English schedules release."""
        eng = self.engine
        if eng is None or self.engine_busy:
            return
        code = resolve_target_code(code)
        label = label or TARGET_NAME_BY_CODE.get(code, "English")
        want_mt = target_uses_mt(code, {"english_via_mt": bool(self.v_english_mt.get())})
        changed = False
        if code != self._engine_target_code():
            eng.set_target_lang(code)
            changed = True
        if eng.set_english_via_mt(bool(self.v_english_mt.get())):
            changed = True
        if not changed:
            return
        self._ui_log(f"{why or ('target language → ' + label)} — switching live (no restart)")
        self._save_cfg()
        if want_mt:
            self._cancel_mt_release()
            self._mt_starting = True
            threading.Thread(target=self._ensure_mt_for_engine, args=(eng,), daemon=True,
                             name="opendub-mt-start").start()
        else:
            self._schedule_mt_release("English direct translate selected", 1.5)

    def _ensure_mt_for_engine(self, eng):
        """Bring Hy-MT3 up for a live route that needs it, then release the worker to translate."""
        try:
            self._ensure_mt_server()
        except Exception as e:
            self._ui_log(f"translator server error: {_short_err(e)}")
        finally:
            try:
                eng.mt_ready()          # on failure the worker's mt_translate logs the error per chunk
            except Exception:
                pass
            self._mt_starting = False

    def _cancel_mt_release(self):
        with self._mt_release_lock:
            self._mt_release_gen += 1

    def _schedule_mt_release(self, reason="", delay: float = 1.5):
        """Release Hy-MT3 after `delay` unless a newer target change needs it again (generation guard)."""
        with self._mt_release_lock:
            self._mt_release_gen += 1
            gen = self._mt_release_gen

        def work():
            time.sleep(max(0.0, delay))
            with self._mt_release_lock:
                if gen != self._mt_release_gen:
                    return
            self._release_mt_server(reason)

        threading.Thread(target=work, daemon=True, name="opendub-mt-release").start()

    def _release_mt_server(self, reason=""):
        """Stop the Hy-MT3 translator server once no live engine needs it (frees translator VRAM).
        Thread-safe: only reads self.cfg / engine.cfg (no Tk calls)."""
        try:
            if not mt_healthy(0.5):
                return False
            with self._mt_lock:
                if self.engine_busy:
                    return False
                if resolve_target_code(self.cfg.get("target_lang")) != "en":
                    return False
                if self.engine is not None and (self._engine_target_code() != "en" or self._engine_uses_mt()):
                    return False
                if not mt_healthy(0.5):
                    return False
                self._ui_log((f"{reason} — " if reason else "")
                             + "stopping translator server (Hy-MT3) to free VRAM…")
                ok = self.mt_server.stop(self._ui_log, own_only=True)
                self._ui_log("translator server stopped — VRAM freed" if ok
                             else "translator server stop failed")
                return ok
        except Exception as e:
            try:
                self._ui_log(f"translator server stop error: {_short_err(e)}")
            except Exception:
                pass
            return False

    def _toggle(self):
        if self.engine is not None:
            eng = self.engine
            self.engine = None
            self.btn_toggle.config(text=_t("▶  Start dubbing"))
            self.lbl_state.config(text=_t("idle"))
            try:
                self._stop_early_hear()
                self._output_recorder.stop("dubbing stopped")
            except Exception:
                pass
            self._save_cfg()
            t = threading.Thread(target=eng.stop, daemon=True)
            t.start()
            self._stop_thread = t
            if resolve_target_code(self.cfg.get("target_lang")) == "en" and mt_healthy(0.5):
                self._schedule_mt_release("dubbing stopped", 0.3)
            return
        if self.engine_busy:
            return
        self._enforce_bg_gpu_compat()
        cfg = self._collect_cfg()
        if cfg.get("capture_mode") == "app" and not cfg.get("app_pid"):
            self._dialog("OpenDub", "App mode: pick the stream app from the list (or use System loopback).")
            return
        if cfg.get("capture_mode") == "app" and IS_WIN and find_silent_sink() is None:
            choice = self._dialog(
                "OpenDub — silent output device needed",
                "App mode (Mute and Dub Over) needs a free virtual output device to park the original audio:\n\n"
                "  • VB-CABLE (free, lightweight) or Voicemeeter — both from VB-Audio\n\n"
                "Open the download page, install it (run the setup as administrator, then reboot), "
                "click Refresh and Start again.\n"
                "Or use System loopback instead: the original stays audible and the dub plays over it.",
                yesno=True, ok_text="Open download page", extra=("Use System loopback instead", "loopback"))
            if choice == "loopback":
                self.v_mode.set("loopback")
                self._save_cfg()
                self._toggle()
            elif choice:
                try:
                    import webbrowser
                    webbrowser.open(VB_CABLE_PAGE)
                except Exception:
                    pass
            return
        if cfg.get("capture_mode") == "mic" and not cfg.get("mic_device"):
            self._dialog("OpenDub", "Microphone mode: pick an input device from the list (or click Refresh).")
            return
        st = components_status(cfg["model"], tts_quant_key(cfg.get("tts_quant")))
        if not (st["llama"] and st["tts_model"] and st["tts_mmproj"]):
            self._dialog("OpenDub", "Models/runtime missing — click 'Setup / Models…' to download them.")
            return
        tl = resolve_target_code(cfg.get("target_lang"))
        if target_uses_mt(tl, cfg) and not mt_model_ok(mt_model_key(cfg.get("mt_model"))):
            spec = mt_model_spec(mt_model_key(cfg.get("mt_model")))
            tlbl = next((l for c, l, _ in TARGET_LANGS if c == tl), tl)
            if tl == "en":
                msg = (f"English now uses the {spec['label']} translator (Apache-2.0, {spec['dl']}, "
                       "runs in the same llama.cpp runtime) by default, preserving the source transcript "
                       "before translation.\n\n"
                       f"Download {spec['file']} into models\\ now? When it finishes, press Start dubbing again.\n\n"
                       "To use faster direct Whisper translate instead, uncheck 'Hy-MT3 for English'.")
            else:
                msg = (f"Target language '{tlbl}' uses the {spec['label']} translator (Apache-2.0, {spec['dl']}, "
                       "runs in the same llama.cpp runtime).\n\n"
                       f"Download {spec['file']} into models\\ now? When it finishes, press Start dubbing again.")
            if self._dialog("OpenDub — translator model needed", msg, yesno=True):
                self._ui_log(f"setup: downloading {spec['file']} ({spec['dl']})…")
                self._restart_after_mt = False
                threading.Thread(target=self._download_mt_worker, args=(spec["key"],), daemon=True).start()
            return
        label = cfg.get("voice_label") or ""
        if label == DEFAULT_VOICE_LABEL and not st["voice_ref"]:
            self._dialog("OpenDub", "Bundled voice reference missing — click 'Setup / Models…' or pick a custom clip.")
            return
        if label == CUSTOM_VOICE_LABEL:
            if not cfg["ref_path"] or not os.path.isfile(cfg["ref_path"]):
                self._dialog("OpenDub", "Custom voice: pick a reference clip file (or choose the bundled voice).")
                return
        elif label not in ((DEFAULT_VOICE_LABEL,) + REALTIME_CLONE_LABELS) and label not in self._voice_map:
            self._dialog("OpenDub", "Voice choice not found — pick a listed voice or a custom clip.")
            return
        self._save_cfg()
        self._start_early_hear(cfg)       # What you Hear begins immediately on Start (pre-dub source)
        self.engine_busy = True
        self.btn_toggle.config(text=_t("■  Stop"))
        self.lbl_state.config(text=_t("starting…"))
        threading.Thread(target=self._start_engine, args=(engine_cfg_for_live_mode(cfg),), daemon=True).start()

    def _start_engine(self, cfg):
        try:
            prev = getattr(self, "_stop_thread", None)
            if prev is not None and prev.is_alive():
                prev.join(timeout=35.0)      # let a slow TTS call finish: avoids two whisper models in RAM at once
            warm_state = None
            if bool(cfg.get("warmup_whisper", True)):
                warm_state = {"done": threading.Event(), "wm": None, "dev": "", "elapsed": 0.0,
                              "t0": time.time(), "model": cfg.get("model") or "large-v3", "error": ""}

                def _warm_whisper():
                    try:
                        wm, dev, elapsed = load_whisper_model(warm_state["model"], log=self._ui_log)
                        warm_whisper_model(wm)
                        warm_state["wm"], warm_state["dev"], warm_state["elapsed"] = wm, dev, elapsed
                    except Exception as e:
                        warm_state["error"] = str(e)
                    finally:
                        warm_state["done"].set()

                threading.Thread(target=_warm_whisper, daemon=True, name="opendub-whisper-warmup").start()
            # pressing "Start dubbing" brings the TTS server up and switches it to the selected quant if needed
            ok = self._ensure_server()
            if not ok:
                self._ui_log("TTS server could not be started — press 'Start TTS server'")
                self._stop_early_hear()
                try:
                    self._output_recorder.stop("start failed")
                except Exception:
                    pass
                self.ui_q.put(("state", "error: TTS server not running"))
                self.ui_q.put(("btn_idle", True))
                return
            if target_uses_mt(resolve_target_code(cfg.get("target_lang")), cfg):
                self._cancel_mt_release()
                if not self._ensure_mt_server():
                    mt_spec = mt_model_spec(mt_model_key(cfg.get("mt_model")))
                    self._ui_log(f"translator server not ready ({mt_spec['label']}) — target language unavailable")
                    self._stop_early_hear()
                    try:
                        self._output_recorder.stop("start failed")
                    except Exception:
                        pass
                    self.ui_q.put(("state", "error: translator not running"))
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
            elif resolve_default_ref() is not None:
                ref_b64 = base64.b64encode(resolve_default_ref().read_bytes()).decode("ascii")
                ref_text = DEFAULT_REF_TEXT
            preloaded = None
            if warm_state is not None:
                warm_state["done"].wait()
                if warm_state["wm"] is not None:
                    preloaded = (warm_state["wm"], warm_state["dev"],
                                 max(0.0, time.time() - warm_state["t0"]), warm_state["model"])
                elif warm_state["error"]:
                    self._ui_log(f"whisper warm-up failed ({_short_err(warm_state['error'])}); loading normally")
            eng = DubEngine(cfg, ref_b64,
                            log=lambda s: self.ui_q.put(("log", s)),
                            on_rms=lambda v: self.ui_q.put(("rms", v)),
                            ref_text=ref_text, preloaded_whisper=preloaded,
                            recorder=self._output_recorder)
            # The translator server was ensured above before constructing the engine; release the
            # worker's mt_ready wait now (covers all MT routes, including the new English default).
            if target_uses_mt(resolve_target_code(cfg.get("target_lang")), cfg):
                eng.mt_ready()
            self.engine = eng
            self._stop_early_hear()       # hand the already-running What you Hear stream to DubEngine
            eng.start()
            rec_mode = record_mode_value(cfg.get("record_mode", "output" if cfg.get("record_output") else "off"))
            if rec_mode != "off":
                try:
                    label = "what you hear" if rec_mode == "hear" else "record output"
                    res = self._output_recorder.start(meta=self._recording_meta(cfg), include_preroll=False,
                                                       label=label)
                    if res.get("pending"):
                        self.ui_q.put(("log", f"{label}: on — starts when first audio is captured"))
                except Exception as e:
                    self.ui_q.put(("log", f"recording failed to start: {_short_err(e)}"))
            self.ui_q.put(("state", "listening — dubbing live"))
        except Exception as e:
            self._ui_log(f"start failed: {e}")
            try:
                self._stop_early_hear()
                self._output_recorder.stop("start failed")
            except Exception:
                pass
            self.ui_q.put(("state", "error"))
            self.ui_q.put(("btn_idle", True))
        finally:
            self.engine_busy = False
            if self.engine is not None:
                self.ui_q.put(("check_target", None))
        # English direct fallback = whisper translate only: drop the translator server and its VRAM
        if self.engine is not None and not self.engine.current_uses_mt():
            self._schedule_mt_release("English direct translate active", 0.5)

    # ---------- lifecycle ----------
    def _on_close(self):
        """Close immediately from the UI's point of view: hide the window, stop engine + owned servers in
        a background thread, then destroy the Tk root (12 s cap). main() joins the teardown thread."""
        if getattr(self, "_closing", False):
            return
        self._closing = True
        try:
            self._stop_early_hear()
            self._output_recorder.stop("app closing")
        except Exception:
            pass
        try:
            self._info_hide()
        except Exception:
            pass
        try:
            self._save_cfg()
        except Exception:
            pass
        eng, self.engine = self.engine, None
        try:
            if self.winfo_exists():
                self.lbl_state.config(text=_t("closing…"))
                self.update_idletasks()
        except Exception:
            pass

        def teardown():
            try:
                if eng is not None:
                    eng.stop()
            except Exception:
                pass
            try:
                self.server.stop(lambda s: None, own_only=True)
            except Exception:
                pass
            try:
                self.mt_server.stop(lambda s: None, own_only=True)
            except Exception:
                pass

        t = threading.Thread(target=teardown, daemon=True, name="opendub-close")
        self._teardown_thread = t
        t.start()
        try:
            self.withdraw()
        except Exception:
            pass
        self.after(150, lambda: self._finish_close(t, 0))

    def _finish_close(self, t, n: int = 0):
        """Destroy the Tk root once the teardown thread finished (or after ~12 s)."""
        if t.is_alive() and n < 80:
            self.after(150, lambda: self._finish_close(t, n + 1))
            return
        with self._log_lock:
            if self._log_fh is not None:
                try:
                    self._log_fh.write(time.strftime("%H:%M:%S ") + "session ended\n")
                    self._log_fh.flush()
                    self._log_fh.close()
                except Exception:
                    pass
                self._log_fh = None
                self._log_path = ""
        try:
            self.destroy()
        except Exception:
            pass


def main():
    # Let audio/playback threads regain the GIL quickly during synchronous chunk/VAD work.
    try:
        sys.setswitchinterval(0.001)
    except Exception:
        pass
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    if tk is None:
        print(f"OpenDub GUI needs tkinter ({_TK_ERR}); on Linux: sudo apt install python3-tk", file=sys.stderr)
        return
    if _DEPS_ERR is not None:
        r = tk.Tk()
        r.withdraw()
        venv_dir = ROOT / ".venv"
        venv_py = venv_dir / ("Scripts/python.exe" if IS_WIN else "bin/python3")
        launcher = "OpenDub.cmd" if IS_WIN else "./opendub.sh"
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
                               check=False, creationflags=NO_WINDOW)
                messagebox.showinfo("OpenDub", f"Packages installed into .venv — {launcher} will use it automatically. Start OpenDub again.")
            else:
                subprocess.run([sys.executable, "-m", "pip", "install", "-r", str(ROOT / "requirements.txt")],
                               check=False, creationflags=NO_WINDOW)
                messagebox.showinfo("OpenDub", "Install finished. Start OpenDub again.")
        except Exception as e:
            messagebox.showerror("OpenDub", f"pip failed: {e}")
        r.destroy()
        return
    lock_fh, already = _acquire_instance_lock()
    if already:
        try:
            if not messagebox.askyesno(
                    "OpenDub — already running",
                    "OpenDub is already running.\n\nAnother instance shares the same config file, audio devices "
                    "and TTS server port, so only one should dub at a time.\n\nStart another instance anyway?"):
                return
        except Exception:
            pass
        lock_fh = None
    app = OpenDubApp()
    app._instance_lock = lock_fh
    import atexit
    atexit.register(lambda: _release_instance_lock(getattr(app, "_instance_lock", None)))
    atexit.register(lambda: app.server.stop(lambda s: None, own_only=True))
    atexit.register(lambda: app.mt_server.stop(lambda s: None, own_only=True))
    if not IS_WIN:
        import signal as _signal

        def _sig_term(signum, frame):
            try:
                app.after(0, app._on_close)      # Tk calls from signal context are unsafe: defer to the event loop
            except Exception:
                pass
        for _sig in (_signal.SIGINT, _signal.SIGTERM):
            try:
                _signal.signal(_sig, _sig_term)
            except Exception:
                pass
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
    t = getattr(app, "_teardown_thread", None)       # let engine/server shutdown finish before exiting
    if t is not None:
        t.join(timeout=20.0)


if __name__ == "__main__":
    main()
