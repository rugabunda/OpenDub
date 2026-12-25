# OpenDub — future work notes (2026-12-25)

Ideas considered but not implemented. Figures (sizes, accuracy, licenses) are as reported by the
projects/vendor cards found during a web search on 2026-12-25 — **not independently benchmarked here**.
Verify links, license and accuracy before shipping.

## 1. Source-language re-detection while dubbing

Current behaviour (`opendub.pyw::DubEngine._worker`): with source language **AUTO**, the first confident
chunk (probability ≥ 0.80, chunk ≥ 1.5 s) sets `lang_arg = det` and logs
`auto language detected: X (…, locked for this session)`. "Session" = one Start → Stop run; `lang_arg` is a
worker-local variable and `lang` stays `auto` in the config, so the next Start detects again. Once locked,
`language=lang_arg` is passed explicitly, so faster-whisper does not re-detect — the existing
`auto language corrected` branch (`det != lang_arg`) can never fire and is effectively dead code.

Proposed UI: a checkbox beside the source-language dropdown — **"Lock source language (detect once)"**,
**default ON** (today's behaviour). OFF = per-chunk detection.

- Cost of OFF: `language=None` makes faster-whisper run `detect_language` (one extra encoder pass,
  `faster_whisper/transcribe.py:942`) before encoding again for transcribing (`:1190`) — roughly +0.1–0.3 s
  per chunk on GPU, more on CPU.
- Do not switch on every raw detection: short/music/mixed chunks mis-detect. Switch only when the new
  language's probability is ≥ ~0.95, the chunk is ≥ ~2.5 s, and preferably two consecutive chunks agree;
  log `source language switched: ar → en (0.98)`.
- Alternative without a checkbox: AUTO = follow the audio, an explicit language = locked.

## 2. Speaker gender detection (small offline classifier)

Goal: auto-pick a male/female default voice (the voice bank is already labelled `male_*` / `female_*`),
per chunk or per session. Nothing in the current stack (Whisper, Qwen3-TTS) exposes gender.

Candidates (ranked from the search; ONNX, CPU-only, Python):

| Model | ONNX size | Reported accuracy | License | Input | Notes |
|---|---:|---|---|---|---|
| `syntropicsignal-ai/gender-voice-classifier` (`gender_classifier_200k.onnx`, 166K params) | 0.64 MB | 94.4% LibriSpeech test-clean; 94.3% FLEURS EN/DE/FR/ES/IT; ~4.2 ms CPU | MIT | 16 kHz mono, 3 s clip, 40 MFCCs `(1, 40, T)` → `logits` (sigmoid p_female) | Best ship candidate. `librosa` is heavy for 40 MFCCs — compute with numpy/scipy; only `onnxruntime` extra. Card warns: accented English, tonal languages, heavy noise less reliable |
| `jonashaag/voice-gender-classifier` (`gender.onnx`) | 0.507 MB | ~95% Common Voice validation | **none declared** (all rights reserved) | 16 kHz mono, 2 s, complex STFT `(B, T, 257, 2)` | Do not ship without permission |
| `Alice-Sabrina-Ivy/voice-gender-classifier-onnx-q8` (ECAPA-TDNN INT8) | 15 MB | 95.8% Hillenbrand vowels; 96.0% FLEURS dev (reported) | MIT | 16 kHz mono **raw waveform** `(B, time)` → logits [male, female] | Strongest documented accuracy ≤ 20 MB |
| `ctatu/cnn-voice-classifier` | 4.61 MB | none published | Apache-2.0 | **22.05 kHz**, 1.5 s slices | Needs resampling + own benchmark |
| SpeechBrain ECAPA-TDNN + linear head | ~83 MB + 5.5 MB | 99.3% custom split | Apache-2.0-ish | 16 kHz | Too big |
| `audeering/wav2vec2-large-robust-6-ft-age-gender` | 209 MB INT8 | ~95.8% Common Voice | CC BY-NC-SA 4.0 | 16 kHz | Non-commercial, too big |
| `prithivMLmods/Common-Voice-Gender-Detection-ONNX` | 122–361 MB | 99.46% own split | Apache-2.0 | — | Too big |
| `inaSpeechSegmenter` | repo ~36.6 MB (not single ONNX) | French-trained | MIT | — | Segmentation toolkit, not a drop-in tiny classifier |

Suggested integration: run the 0.64 MB model on the first ~3 s of each accepted speech chunk (or the chunk
itself), average/median over the last few chunks for stability, and add a **"Match voice to speaker
gender"** option that selects a default male or female voice from `assets/voices/` (voices are cloned per
chunk, so switching is cheap). Caveats: music/noise/whispered speech mis-classify; treat as a soft default,
not a hard classification. A pure pitch (F0) heuristic (autocorrelation/YIN on the 16 kHz chunk; median
F0 ≈ 85–155 Hz male, 165–255 Hz female) needs no dependency but is noisier.

## 3. Speaker diarization ("Speaker 1, 2, 3 …")

Requires segmentation + speaker embeddings + clustering; speaker identity is globally consistent only if
embeddings are clustered over a growing history. Batch/turn-based models need a rolling buffer for live use.

| Option | Size | Reported accuracy | License | Notes |
|---|---:|---|---|---|
| **polyvoice** (`pip install polyvoice==1.0.0`) | ~8.4 MB neural pair + PLDA | DER 15.0% strict / 10.3% forgiving, VoxConverse-test (pyannote 3.1 ref 11.3% strict) | MIT, ungated | Simplest end-to-end; 16 kHz mono float32; Windows/Linux x86-64 wheels, CPython 3.12; auto speaker count (no `num_clusters`); hand-written INT8 kernels, not ONNX Runtime |
| **pyannote-onnx-extended** (`samson6460/pyannote-onnx-extended`) | ~30.6 MB FP32 (seg 5.6 MB + emb 25 MB; 6.4 MB INT8 emb exists → ~12 MB if compatible) | pyannote 3.1 reference ~11.3% DER strict | check repo; upstream pyannote MIT / WeSpeaker Apache-2.0–CC-BY-4.0 | One-call ONNX pipeline; needs `onnxruntime`, `numpy`, `soundfile`, `scikit-learn`; validate |
| **sherpa-onnx** (pyannote segmentation-3.0 + WeSpeaker ResNet34-LM) | ~27.5–31.7 MB (seg INT8 1.5 MB + emb 26 MB) | same pyannote-class recipe ~11.3% DER ref | seg MIT, WeSpeaker Apache-2.0, sherpa-onnx Apache-2.0 | Maintained; explicit `FastClusteringConfig(num_clusters=N, threshold=…)`; `pip install sherpa-onnx` |
| pyannote community-1 ONNX pair | seg 5.6 MB + emb 6.4 MB INT8 ≈ 12 MB | newer than 3.1 | weights CC-BY-4.0, HF-gated | DIY: 10 s sliding-window powerset decoding + per-turn embeddings + clustering |

Assessment: gender is the cheap win. Live speaker-labelled dubbing (map Speaker N → a distinct voice clip
from the bank) is a larger project — rolling audio buffer, periodic re-clustering, stable speaker-id
tracking across chunks, and handling the fact that a chunk can contain more than one speaker. Defer until
there is a concrete need; if tried, start with polyvoice on a rolling window in a background thread.

## 4. Related fixes to keep in mind (see `docs/FIX-PLAN-2026-12-25.md`)

- Whisper no-speech gate retry (`d1286a9`) + duplicate-guard false positives from short stored texts
  (`f7ad8ab`): the retry only accepts ≥ 2 alphanumeric characters, and substring duplicate matching needs
  both texts ≥ 12 characters. The running text-guard window (`recent`, last 3 accepted normalised texts)
  must never hold single-symbol junk.
