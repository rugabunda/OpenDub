# Quality comparison: faster-whisper small vs medium vs large-v3 — same audio clip.
# task=translate -> English. CPU int8; RTF measured per model.
# Ground truth = your benchmark reference translation (see bottom).
#
# usage: python scripts/test-whisper-quality.py AUDIO_FILE
import sys
import time
import gc
from faster_whisper import WhisperModel

if len(sys.argv) != 2:
    sys.exit("Usage: python scripts/test-whisper-quality.py AUDIO_FILE")
WAV = sys.argv[1]
MODELS = ["small", "medium", "large-v3"]

for name in MODELS:
    t0 = time.time()
    m = WhisperModel(name, device="cpu", compute_type="int8")
    load = time.time() - t0
    t0 = time.time()
    segs, info = m.transcribe(WAV, task="translate")
    out = " ".join(s.text.strip() for s in segs)
    dt = time.time() - t0
    print(f"== {name}: load {load:.1f}s | audio {info.duration:.1f}s -> {dt:.1f}s "
          f"(RTF {dt / info.duration:.2f}) | lang {info.language} p={info.language_probability:.2f}")
    print(f"   OUT: {out}")
    del m
    gc.collect()

print()
print("REFERENCE — OPOD 30B IQ2_XXS (CPU, T2): The Minister of Interior said that the city")
print("is witnessing an increase in temperatures this week, and advised residents to drink")
print("plenty of water and avoid going out in the sun.")
print("GROUND TRUTH (from ar-text.txt): The Minister of Interior said that the city is")
print("witnessing a rise in temperatures this week, and advised residents to drink plenty")
print("of water and avoid going out at midday.")