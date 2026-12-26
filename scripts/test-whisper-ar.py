# Small-stack stage-1 test: faster-whisper (MIT) — speech audio -> English text.
# Compare against the reference translation in your benchmark notes.
# CPU int8 by default; switch to device="cuda" / compute_type="float16" for GPU
# (needs cuDNN 9 + CUDA 12 libs via pip: nvidia-cudnn-cu12 nvidia-cublas-cu12).
# First run auto-downloads Systran/faster-whisper-small (~460 MB) to the HF cache.
#
# usage: python scripts/test-whisper-ar.py AUDIO_FILE
import sys
import time
from faster_whisper import WhisperModel

if len(sys.argv) != 2:
    sys.exit("Usage: python scripts/test-whisper-ar.py AUDIO_FILE")
WAV = sys.argv[1]

t0 = time.time()
model = WhisperModel("small", device="cpu", compute_type="int8")
print(f"load: {time.time() - t0:.1f}s")

t0 = time.time()
segments, info = model.transcribe(WAV, task="translate")  # translate task -> English
out = " ".join(s.text.strip() for s in segments)
dt = time.time() - t0

print(f"language: {info.language} p={info.language_probability:.2f}")
print(f"audio {info.duration:.1f}s -> {dt:.1f}s  (RTF {dt / info.duration:.2f})")
print("OUTPUT:", out)
print()
print("OPOD 30B reference output (README T2):")
print("  The Minister of Interior said that the city is witnessing an increase in")
print("  temperatures this week, and advised residents to drink plenty of water and")
print("  avoid going out in the sun.")