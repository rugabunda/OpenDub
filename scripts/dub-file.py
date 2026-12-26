# dub-file.py - DEV TOOL (standalone CLI; not used by the OpenDub app)
# Local Arabic -> English audio-to-audio dubbing (file in -> dubbed wav out)
# stage 1: faster-whisper (task=translate)                    -> English text
# stage 2: Qwen3-TTS-1.7B-Base via llama-tts (zero-shot)      -> English speech in cloned voice
#
# usage:
#   python scripts/dub-file.py INPUT -o OUT.wav \
#       --ref REF_VOICE.wav --ref-text "exact transcript of the reference clip" \
#       [--model large-v3] [--device cpu|cuda] [--ngl 0|99] [--lang en]
#
# Resolves tools from the app folder (llama-cpp/llama-tts[.exe]) or PATH.
# Overrides: OPENDUB_LLAMA_TTS=/path/to/llama-tts, FFMPEG=/path/to/ffmpeg
#
# CPU: --device cpu --ngl 0          (works without a GPU)
# GPU: --device cuda --ngl 99        (needs free VRAM; faster-whisper CUDA needs cuDNN 9 libs)
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_LLAMA_NAME = "llama-tts.exe" if os.name == "nt" else "llama-tts"
LLAMA_BIN = (os.environ.get("OPENDUB_LLAMA_TTS") or shutil.which("llama-tts")
             or os.path.join(ROOT, "llama-cpp", _LLAMA_NAME))
TTS_MODEL = os.path.join(ROOT, "models", "Qwen3-TTS-12Hz-1.7B-Base-Q8_0.gguf")
TTS_MMPROJ = os.path.join(ROOT, "models", "mmproj-Qwen3-TTS-12Hz-1.7B-Base-Q8_0.gguf")
FFMPEG = os.environ.get("FFMPEG") or shutil.which("ffmpeg") or "ffmpeg"


def main() -> None:
    ap = argparse.ArgumentParser(description="Local Arabic->English audio dubbing (whisper + Qwen3-TTS clone)")
    ap.add_argument("input", help="source audio (any ffmpeg-readable format)")
    ap.add_argument("-o", "--output", default=None, help="dubbed wav (default: <input>.en-dub.wav)")
    ap.add_argument("--ref", required=True, help="reference voice clip (3-30 s, clean speech)")
    ap.add_argument("--ref-text", required=True, help="exact transcript of the reference clip")
    ap.add_argument("--model", default="large-v3", help="faster-whisper size (default large-v3)")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--compute-type", default=None, help="default: int8 (cpu) / float16 (cuda)")
    ap.add_argument("--ngl", type=int, default=0, help="llama-tts GPU layers (0=cpu, 99=full GPU)")
    ap.add_argument("--lang", default="en", help="TTS output language (ISO 639-1)")
    a = ap.parse_args()

    out = a.output or (os.path.splitext(a.input)[0] + ".en-dub.wav")
    compute = a.compute_type or ("int8" if a.device == "cpu" else "float16")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)

    # 1. decode/resample to 16 kHz mono wav for whisper
    tmp = tempfile.NamedTemporaryFile(suffix=".16k.wav", delete=False)
    tmp.close()
    t0 = time.time()
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", a.input,
                    "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", tmp.name], check=True)
    t_prep = time.time() - t0

    # 2. Arabic audio -> English text
    from faster_whisper import WhisperModel
    t0 = time.time()
    wm = WhisperModel(a.model, device=a.device, compute_type=compute)
    t_load = time.time() - t0
    t0 = time.time()
    segs, info = wm.transcribe(tmp.name, task="translate")
    text = " ".join(s.text.strip() for s in segs).strip()
    t_mt = time.time() - t0
    os.unlink(tmp.name)
    print(f"[stage1] whisper {a.model} ({a.device}/{compute}): load {t_load:.1f}s, "
          f"translate {t_mt:.1f}s (audio {info.duration:.1f}s, RTF {t_mt / info.duration:.2f}), "
          f"lang {info.language} p={info.language_probability:.2f}")
    print(f"[text] {text}")

    # 3. English text -> cloned-voice speech
    t0 = time.time()
    cmd = [LLAMA_BIN, "-m", TTS_MODEL, "-mm", TTS_MMPROJ, "-ngl", str(a.ngl),
           "--tts-lang", a.lang, "-p", text,
           "--tts-speaker-file", a.ref, "--tts-speaker-text", a.ref_text,
           "-o", out]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    t_tts = time.time() - t0
    if r.returncode != 0:
        print(r.stdout[-1500:])
        print(r.stderr[-1500:], file=sys.stderr)
        sys.exit(f"llama-tts failed: exit {r.returncode}")
    print(f"[stage2] Qwen3-TTS clone (ngl {a.ngl}): {t_tts:.1f}s -> {out} ({os.path.getsize(out):,} B)")
    print(f"[total] {t_prep + t_load + t_mt + t_tts:.1f}s")


if __name__ == "__main__":
    main()
