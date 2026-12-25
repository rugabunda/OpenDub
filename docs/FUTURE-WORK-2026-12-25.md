# OpenDub — future work notes (2026-12-25)

Ideas considered but not implemented. Sections 2 and 3 record the research findings shared on 2026-12-25
(two web-search responses: gender detection, 170 sources; speaker/person detection, 121 sources). Figures
(sizes, accuracy, licenses) are **as reported by the projects' own cards/benchmarks — not independently
benchmarked here**; accuracy numbers were measured on different datasets and protocols and are not directly
comparable. Verify links, license and accuracy before shipping.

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

## 2. Speaker gender detection (small offline classifier) — findings shared 2026-12-25 — IMPLEMENTED

> **Implemented 2026-12-25** (`scripts/speaker_gender.py`): numpy/scipy 40-MFCC front end replicating
> librosa's defaults (Hann STFT centre-padded, Slaney mel + area norm, power→dB ref=1/top_db=80, ortho
> DCT-II) + single-threaded ONNX Runtime; model `models/gender_classifier_200k.onnx` (0.64 MB) downloaded by
> Setup / Models…; Voice checkbox **"Match voice to speaker gender"** (`gender_match` in config, live toggle).
> Per chunk: classify the most energetic 3 s window, switch only when `p_female >= 0.65` or `<= 0.35`
> (hysteresis; uncertain chunks keep the previous voice), keep the user's chosen bank voice if its gender
> already matches, else first bank clip of that gender (`Female 03` / `Male 01`); log
> `speaker gender: female (p_female 0.95) → voice Female 03`. Measured: 20/20 correct on the 20 bank clips,
> ~5 ms/chunk after warm-up. Degrades gracefully (one log line) when the model/onnxruntime is missing.

Goal: auto-pick a male/female default voice (the voice bank is already labelled `male_*` / `female_*`),
per chunk or per session. Nothing in the current stack (Whisper, Qwen3-TTS) exposes gender.

Search bottom line — best single-file ONNX options (offline, CPU-only, Windows/Linux, Python):

| Rank | Model | ONNX size | Reported accuracy / benchmark | License | Input | Best for |
|---:|---|---:|---|---|---|---|
| 1 | `syntropicsignal-ai/gender-voice-classifier` | 0.64 MB | 94.4% LibriSpeech test-clean; 94.3% FLEURS 5 languages (EN/DE/FR/ES/IT) | MIT | 16 kHz mono, 3 s, MFCC | Best usable size/accuracy balance |
| 2 | `jonashaag/voice-gender-classifier` | 0.507 MB | ~95% validation (Common Voice) | **none declared** | 16 kHz mono, 2 s, complex STFT | Smallest; only if license risk acceptable |
| 3 | `Alice-Sabrina-Ivy/voice-gender-classifier-onnx-q8` | 15 MB | 95.8% Hillenbrand vowel corpus; 96.0% FLEURS dev (downstream, reported) | MIT | 16 kHz mono raw waveform | Highest accuracy ≤ 20 MB |

### 2.1 `syntropicsignal-ai/gender-voice-classifier` — 0.64 MB, MIT

- Model `gender_classifier_200k.onnx`: 670 kB ONNX file, 166K parameters, described as 0.64 MB.
- Accuracy: 94.4% LibriSpeech test-clean; 94.3% FLEURS test EN/DE/FR/ES/IT; ~4.2 ms CPU inference.
- License MIT. CPU-only ONNX Runtime at inference; pip deps `onnxruntime`, `numpy`, `librosa`.
- Input: 16 kHz mono, 3 s clip (pad to 48000 samples / truncate), 40 MFCCs → tensor `mfcc` `(1, 40, T)`,
  normalized per feature (mean/std); output `logits`; `p_female = sigmoid(logit)`.

```python
wav, _ = librosa.load("audio.wav", sr=16000, mono=True)
wav = np.pad(wav, (0, 48000 - len(wav))) if len(wav) < 48000 else wav[:48000]
mfcc = librosa.feature.mfcc(y=wav, sr=16000, n_mfcc=40, n_fft=512, hop_length=160, n_mels=80)
mfcc = (mfcc - mfcc.mean(axis=1, keepdims=True)) / (mfcc.std(axis=1, keepdims=True) + 1e-8)
logit = sess.run(["logits"], {"mfcc": mfcc[None, :, :].astype(np.float32)})[0][0, 0]
p_female = 1 / (1 + np.exp(-logit))
```

- Caveat: model card notes degraded accuracy on strongly accented international English and no testing on
  tonal languages or heavy noise / telephony compression. `librosa` is heavy for 40 MFCCs — computing them
  with numpy/scipy keeps the only extra dependency at `onnxruntime`.

### 2.2 `jonashaag/voice-gender-classifier` — 0.507 MB, NO LICENSE

- Model `gender.onnx` = 506,850 bytes (~0.507 MB). "Around 95% validation accuracy" on a Common Voice split.
- License: **none declared** (`"license": null`) → all rights reserved; **not legally safe to redistribute
  or ship** without permission.
- Input: 16 kHz mono, 2 s, **complex STFT** `(batch, T, 257, 2)`; mel filterbank is inside the ONNX graph.
  512-point STFT, hop 512, Hann window, real/imag stacked last. 2021 research-style repo; repo splits audio
  into 2 s windows and averages predictions weighted by clip length.
- Deps for ONNX inference: `onnxruntime`, `numpy`, `soundfile`, `scipy` (repo's own loader also uses `julius`
  for resampling).

### 2.3 `Alice-Sabrina-Ivy/voice-gender-classifier-onnx-q8` — 15 MB, MIT

- ECAPA-TDNN voice-gender classifier exported to ONNX with dynamic INT8 weight-only quantization; **15 MB**
  single ONNX file vs ~62 MB FP32 safetensors.
- Accuracy: 95.8% female / 95.6% male on the Hillenbrand 1995 vowel corpus (93 speakers); a downstream
  production-selection note reports 96.0% on FLEURS dev for the v2 INT8 model.
- License MIT. CPU-only ONNX Runtime; deps `onnxruntime`, `numpy`, `soundfile`, optionally `scipy`.
- Input: **raw waveform** mono float32 16 kHz, shape `(batch, time)`; model contains its own log-mel/STFT
  preprocessing; outputs pre-softmax logits with **0 = male, 1 = female**. (Model card: if using the
  Transformers.js pipeline set `do_normalize: false` to avoid double-normalising; feeding raw 16 kHz mono
  directly avoids that.)
- Caveat: trained on VoxCeleb2 (demographically imbalanced); degraded accuracy outside that distribution;
  binary-only classification.

### 2.4 Other candidates evaluated (not top 3)

| Candidate | Size | Accuracy | License | Why not top 3 |
|---|---:|---|---|---|
| `ctatu/cnn-voice-classifier` | 4.61 MB ONNX | none published (author claims robust) | Apache-2.0 | no documented benchmark; expects **22.05 kHz**, 1.5 s slices (needs resampling) — good honest mention if benchmarked |
| SpeechBrain ECAPA-TDNN + linear head | ~83 MB embedding + 5.5 MB classifier | 99.3% on custom multilingual EN/HI/TA split | Apache-2.0 / MIT-ish | backbone far above 20 MB; not single-file ONNX out of the box (needs SpeechBrain/PyTorch or ~80 MB ONNX export) |
| `inaSpeechSegmenter` | repo ~36.6 MB (not single ONNX) | designed for French; no small single-file gender benchmark | MIT | full segmentation toolkit, heavier deps, French-trained |
| `audeering/wav2vec2-large-robust-6-ft-age-gender` | 209 MB INT8 ONNX | ~95.8% Common Voice (one comparison) | **CC BY-NC-SA 4.0 — non-commercial** | too large + non-commercial |
| `prithivMLmods/Common-Voice-Gender-Detection-ONNX` | ~361 MB FP32 / 122 MB INT8 | 99.46% own split | Apache-2.0 | too large for 10–20 MB target |
| `Xenova/wav2vec2-large-xlsr-53-gender-recognition-librispeech` | large wav2vec2 ONNX, >> 20 MB | not competitive for this size | — | far too big |

Search recommendation: ship **syntropic** (0.64 MB, MIT, 94.4%); smallest with license ambiguity =
jonashaag (0.507 MB, no license — do not ship without permission); if 15 MB is acceptable and documented
accuracy matters most = **Alice-Sabrina-Ivy** (MIT, ~95.8–96%); if Apache-2.0 is mandatory and you can
benchmark it yourself = **ctatu** (4.6 MB, no published accuracy, 22.05 kHz).

### 2.5 Suggested integration for OpenDub

Run the 0.64 MB model on the first ~3 s of each accepted speech chunk (or the chunk itself), average/median
over the last few chunks for stability, and add a **"Match voice to speaker gender"** option that selects a
default male or female voice from `assets/voices/` (voices are cloned per chunk, so switching is cheap).
Caveats: music/noise/whispered speech mis-classify; treat as a soft default, not a hard classification. A
pure pitch (F0) heuristic (autocorrelation/YIN on the 16 kHz chunk; median F0 ≈ 85–155 Hz male,
165–255 Hz female) needs no dependency but is noisier.

## 3. Speaker / person detection (diarization — "Speaker 1, 2, 3, 4, 5 …") — findings shared 2026-12-25 — IMPLEMENTED

> **Implemented 2026-12-25** (`scripts/speaker_diarize.py`, `polyvoice==1.0.0`): `Pipeline.balanced(
> models_cache=models/polyvoice)`; the ~8.5 MB model files are downloaded by Setup / Models…; Voice checkbox
> **"Different voice per speaker (diarization)"** (`speaker_voices` in config, live toggle). polyvoice 1.0.0
> wheels are CPython 3.12 only → requirements marker `python_version >= "3.12"`, feature logs
> `polyvoice unavailable (needs Python 3.12)` and stays off on 3.11.
>
> Design — `SpeakerTracker`, in-memory per dubbing session (Start → Stop): polyvoice exposes no embeddings,
> so each `assign(chunk)` builds `probe = anchor_0 + 0.4 s silence + anchor_1 + … + chunk`, where each anchor
> is a ≤ 2 s clip from a known session speaker's first turn; one `run(probe)` clusters anchors with the chunk
> and every local label covering an anchor maps back to that anchor's session speaker id. Chunk labels with
> no anchor mapping become new session speakers (anchor = their longest turn, ≤ 2 s; max 8 speakers, overflow
> folds into speaker 1); the chunk's dominant speaker selects the voice. A new speaker's anchor goes through
> the gender classifier (confident only) and receives an unused bank voice of that gender; chunks log
> `→ spk N`, new speakers log `speaker N detected (male|female) → voice <label>`. If diarization fails,
> gender-only matching applies when enabled, else the fixed voice. Measured: 0.4–0.6 s CPU per 4 s chunk /
> 7–9 s probe on the 12-core dev box (probe grows ~2 s per extra speaker); real-model worker test: male,
> male, female, male chunks → speaker 1 = Male 01, speaker 2 = Female 03, speaker 1 again.

Short answer from the search: the gender classifier does **not** do speaker identity. Full speaker labels
need **segmentation + speaker embeddings + clustering**; speaker IDs are globally consistent only if
embeddings are clustered over a growing history. No small single ONNX file reliably outputs globally
consistent speaker IDs. Batch/turn-based models need a rolling buffer for live use.

| Rank | Option | Model size | Accuracy / benchmark | License | Input | Pip deps |
|---:|---|---:|---|---|---|---|
| 1 | **polyvoice** — end-to-end Rust/Python diarizer | ~8.4 MB neural pair + PLDA | **DER 15.0% strict / 10.3% forgiving** on VoxConverse-test (pyannote 3.1 reference 11.3% strict) | **MIT**, ungated | 16 kHz mono PCM WAV | `polyvoice` only |
| 2 | **pyannote-onnx-extended** — pure ONNX pyannote 3.1 pipeline | ~30.6 MB FP32; ~12 MB with the 6.4 MB INT8 embedding export | pyannote 3.1 reference ~11.3% DER strict VoxConverse | check repo code license; upstream pyannote 3.1 MIT, WeSpeaker weights Apache-2.0/CC-BY-4.0 | 16 kHz mono WAV/array | `onnxruntime`, `numpy`, `soundfile`, `scikit-learn`; install repo |
| 3 | **sherpa-onnx**: pyannote segmentation-3.0 + WeSpeaker ResNet34-LM | ~27.5–31.7 MB total: seg INT8 1.5 MB or FP32 5.7 MB + embedding 26 MB | same pyannote 3.1 recipe class: ~11.3% DER strict reference | Segmentation MIT; WeSpeaker Apache-2.0; sherpa-onnx Apache-2.0 | 16 kHz mono `float32` | `sherpa-onnx`, `numpy`, `soundfile`, optional `scipy` |

### 3.1 polyvoice — 8.4 MB, MIT, simplest end-to-end

- Best if one Python call is enough and a small accuracy trade-off vs pyannote is acceptable.
- ~8.4 MB INT8 neural pair + PLDA; the Python wheel includes the runtime.
- VoxConverse-test DER: 15.0% strict (collar 0), 10.3% forgiving (0.25 s); pyannote 3.1 reported at 11.3%
  strict on the same benchmark.
- MIT (code and neural weights), no HF token. 16 kHz mono PCM WAV, normalized float32 samples.
- Windows x86-64 and Linux x86-64 wheels for CPython 3.12 (Linux needs glibc 2.34+).
- `pip install polyvoice==1.0.0`; `pipeline = polyvoice.Pipeline.balanced()` auto-downloads ~8.4 MB models;
  `result = pipeline.run(samples, sample_rate=16000)` → `result["num_speakers"]`, `result["turns"]`
  (`speaker` 0-based, `start`, `end`).
- Caveats: polyvoice 1.0 uses hand-written INT8 kernels, **not ONNX Runtime** (earlier versions were
  ONNX-based); it estimates the speaker count automatically — no documented "force exactly N speakers"
  argument in the Python API.

### 3.2 pyannote-onnx-extended (`samson6460/pyannote-onnx-extended`) — ~30.6 MB FP32, pure ONNX

- Best if ONNX Runtime is required and a one-call pyannote-style pipeline (returns speaker turns) is wanted.
- ~5.6 MB segmentation ONNX + ~25 MB FP32 embedding ONNX = ~30.6 MB; a 6.4 MB INT8 embedding file exists
  (~12 MB payload) but the repo default is FP32 — verify INT8 compatibility before assuming 12 MB.
- Reproduces the pyannote 3.1 pipeline (~11.3% DER strict reference on VoxConverse).
- Deps: `pip install onnxruntime numpy soundfile scikit-learn` + installing the repo (no PyTorch at
  inference). Usage: `ONNXSpeakerDiarization(model_name="speaker-diarization-3.1",
  providers=["CPUExecutionProvider"])`, `annotation = pipeline("meeting.wav")`,
  `annotation.itertracks(yield_label=True)`.
- Caveats: less mainstream than sherpa-onnx / pyannote.audio; validate on your audio; over the 20 MB target
  at FP32 unless INT8 embedding is confirmed.

### 3.3 sherpa-onnx (pyannote segmentation-3.0 + WeSpeaker ResNet34-LM) — ~27.5–31.7 MB

- Best if there are **exactly N speakers** known and explicit clustering control is wanted.
- Total ~27.5 MB with segmentation INT8 1.5 MB + embedding 26 MB (~31.7 MB with FP32 segmentation).
- Same pyannote 3.1 recipe class (~11.3% DER strict reference); exact WeSpeaker/INT8 combination should be
  validated on your data.
- Licenses: segmentation MIT, WeSpeaker Apache-2.0, sherpa-onnx Apache-2.0. Deps `sherpa-onnx`, `numpy`,
  `soundfile`, optional `scipy` for resampling.
- Config: `OfflineSpeakerDiarizationConfig(segmentation=OfflineSpeakerSegmentationModelConfig(
  pyannote=OfflineSpeakerSegmentationPyannoteModelConfig(model=...)), embedding=SpeakerEmbeddingExtractorConfig(
  model="wespeaker_en_voxceleb_resnet34_LM.onnx"), clustering=FastClusteringConfig(num_clusters=3,
  threshold=0.5), min_duration_on=0.3, min_duration_off=0.5)`; `sd.process(wav).sort_by_start_time()` →
  `seg.speaker` / `seg.start` / `seg.end`.
- Caveat: not an 8 MB solution once a decent speaker embedding is added — polyvoice is the practical
  choice under 20 MB.

### 3.4 Honorable mention — pyannote community-1 ONNX pair (~12 MB, DIY)

Segmentation 5.6 MB FP32 + embedding 6.4 MB INT8 ≈ 12 MB; upstream pyannote community-1 is newer than 3.1
and the best offline quality tier, but its weights are **CC-BY-4.0 and Hugging Face-gated** (check the
export's own license). Not a one-call package: you must implement 10 s sliding-window powerset decoding,
per-turn embedding extraction and clustering yourself.

Search recommendation: simplest/smallest/MIT end-to-end = **polyvoice** (8.4 MB, 15% strict DER);
must use ONNX Runtime with a one-call API = **pyannote-onnx-extended** (~30.6 MB FP32); known speaker count
and explicit control = **sherpa-onnx** with `num_clusters=N` (~27.5–31.7 MB); smallest pure-ONNX payload =
investigate the **pyannote community-1 ONNX INT8 pair** (~12 MB), budget engineering time and verify license.

### 3.5 Assessment for OpenDub

Gender is the cheap win. Live speaker-labelled dubbing (map Speaker N → a distinct voice clip from the
bank) is a larger project — rolling audio buffer, periodic re-clustering, stable speaker-id tracking across
chunks, and handling the fact that a chunk can contain more than one speaker. Defer until there is a
concrete need; if tried, start with polyvoice on a rolling window in a background thread.

## 4. Related fixes to keep in mind (see `docs/FIX-PLAN-2026-12-25.md`)

- Whisper no-speech gate retry (`d1286a9`) + duplicate-guard false positives from short stored texts
  (`f7ad8ab`): the retry only accepts ≥ 2 alphanumeric characters, and substring duplicate matching needs
  both texts ≥ 12 characters. The running text-guard window (`recent`, last 3 accepted normalised texts)
  must never hold single-symbol junk.
