# OpenDub — future work notes (2026-12-25)

Ideas considered but not implemented. Sections 2, 3 and 5 record the research findings shared on 2026-12-25
(three web-search responses: gender detection, 170 sources; speaker/person detection, 121 sources; vocal
removal / instrumental extraction, 46 sources). Figures (sizes, accuracy, latency, licenses) are **as reported
by the projects' own cards/benchmarks (or by the shared research summaries) — not independently benchmarked
here**; accuracy numbers were measured on different datasets and protocols and are not directly comparable.
Verify links, license and accuracy before shipping.

## 1. Source-language re-detection while dubbing — IMPLEMENTED

> **Implemented 2026-12-25** (`opendub.pyw`): Engine **Lock** checkbox right beside Source language
> (`lang_lock` config, default true; disabled/dimmed unless Source language = Auto). ON = first
> confident chunk (p ≥ 0.80, chunk ≥ 1.5 s) sets `lang_arg` and logs
> `auto language detected: X (…, locked for this session)`; `language=lang_arg` stops re-detection.
> OFF = worker calls `wm.detect_language(audio=audio)` before each transcribe (extra encoder pass);
> switches only when p ≥ 0.95 and chunk ≥ 2.5 s, or when two consecutive chunks agree at p ≥ 0.90 and
> ≥ 2.0 s; logs `source language switched: ar → en (0.98)`. Toggle applies live (ON locks the current
> language). Click-only themed **(i)** buttons beside settings open wordwrapped info cards (the 2 s
> hover popup idea was dropped per user preference); strings live in `scripts/ui_i18n.py`
> (`_INFO_EN` / `_INFO_T`, merged into `UI_STRINGS`).

Measured 2026-12-25 (RTX 3080 Ti 12 GB, faster-whisper 1.2.1 / CTranslate2 4.9.5, `large-v3`
CUDA `float16`, warm; real Arabic/English clips sliced to 2.2–9 s; compare `language=ar/en` vs
`language=None` per chunk, `reps=5` medians, `condition_on_previous_text=False`):
- Detection is Whisper itself: `detect_language` encodes the 30 s-padded chunk (~99–102 ms GPU);
  `transcribe(language=None)` encodes again, so auto-detect totals **0.32–0.84 s** vs locked
  **0.23–0.70 s** → **+63–145 ms/chunk** (median ~+95 ms). 25/25 per language detected correctly
  (p ≥ 0.99 on clean clips). The slow first detection after Start is model load + process-wide
  CUDA/cuDNN warmup, not per-chunk.
- CPU (`int8`, 5 s chunk, locked → auto): `small` 1.21 s → 2.10 s (**+0.88 s**; detect-only 0.90 s);
  `large-v3` 5.84 s → 10.14 s (**+4.25 s**; detect-only 4.21 s). Unlocked per-chunk is GPU-only.
- Mixed 4.2 s Arabic + 4.2 s English chunk with `language=None` → detected `ar` at 0.98 and dropped
  the English half: per-chunk auto switches only at chunk boundaries; keep the confidence gate.
- Model footprints (CTranslate2 `model.bin`): `large-v3` 3.087 GB (fp16, 1.55 B params),
  `medium` 1.528 GB, `small` 0.484 GB; `bfloat16` same size as fp16, no `bf32`, `float32` ~6.2 GB.
  App runs CUDA `float16`, CPU `int8`. `float32`/`bfloat16` not benchmarked (VRAM limit in this
  environment); speed is machine-dependent — a user report claims ~2× `float32` speed on an unlocked
  card, so note that when advising other hardware. English target still uses Whisper translate en→en
  → TTS; no source==target passthrough (leave as-is).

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

## 5. Vocal removal / instrumental extraction (background music & noise layer) — findings shared 2026-12-25 — IMPLEMENTED (demucs, CPU)

> **Implemented 2026-12-25** (`scripts/background_sep.py`, model `models/demucs/htdemucs_ft_vocals_fp16weights.onnx`,
> 165,612,636 B = 158 MB, MIT — StemSplitio export of Meta's HT-Demucs FT vocals specialist, downloaded by
> Setup / Models… as optional component `background`; no new pip deps — onnxruntime + scipy/numpy only).
>
> - `BackgroundSeparator(model_path, threads=8, device="cpu"|"cuda")`: 16 kHz mono → 44.1 kHz (`resample_poly`),
>   one ONNX run per 7.8 s fixed-shape segment (343,980 samples, stereo), instrumental = `mix − vocals`
>   (output row 3), back to 16 kHz mono; `device="cuda"` uses `CUDAExecutionProvider` (HEURISTIC cuDNN search)
>   when available and falls back to CPU, reporting `sep.device`. Default CPU (8 threads).
> - `BedStreamer`: streaming overlap-add (window 7.8 s, hop 5.85 s = 25 % overlap, triangular window, same
>   scheme as demucs-onnx chunked inference), feeds 16 kHz blocks → emits 5.85 s bed segments; first segment
>   after 7.8 s of captured audio + one model run (~1.4–1.8 s), then one per 5.85 s of audio.
> - Bed volume: **Bg** slider right below **Vol** (0–100 %, live via `DubEngine.set_bed_volume`, config
>   `background_volume` default 100); independent of the dub volume.
> - Engine (`DubEngine`): capture tap `_bg_feed` (app-mode capture paths only) → `_bed_worker` thread (loads
>   the model lazily, logs `background separator ready (demucs vocals, cpu) in 5.6s`; missing model logs
>   `background separator model missing — click 'Setup / Models…' (background layer off)` once and retries) →
>   `bed_q` → `_bed_player` thread (second output stream on the selected device, Windows PortAudio / Linux pacat,
>   0.1 s blocks for fast live toggle-off), mixed by the OS with the dub player. Config `keep_background`
>   (default False) + hidden option `keep_background_device: "cpu"|"cuda"`. App (Mute and Dub Over) mode only;
>   System loopback logs `background layer: needs App (Mute and Dub Over) mode — inactive in system loopback`.
> - UI: Audio panel checkbox **"Keep background music/noise (voices removed — App mode)"**, live toggle
>   (`background layer: on …` / `background layer: off`). (Default window after later additions: 820×930.)
> - Verified: `tmp/background_sep_test.py` ALL PASS (speech attenuation −16.8 dB, music preservation
>   +17.5 dB, no OLA seam dropouts, 20 s streamed in 5.1–6.4 s); `tmp/background_engine_test.py` ALL PASS
>   (missing→present reload, 3 segments from 20 s stream, loopback hint + drain, live off/on); GUI test
>   `tmp/background_gui_test.py` ALL PASS. Model copied to `models\demucs\` here; Setup download path uses the
>   same `_download_file` resume path as the other optional models (not re-exercised end-to-end for this file).

Goal: an audio layer that **suppresses speech while preserving background music and ambient noise**, so the
original voices can be hidden while the dub plays over the music/noise bed. In the literature this is
**vocal removal / instrumental extraction** — not "voice isolation", which normally means the opposite
(keep speech, remove background). Most open-source real-time models are built to isolate speech; for this
use case take the **instrumental / accompaniment stem** they produce (or, for target-speaker isolators, the
residual `original − enhanced`). Nothing below was installed or benchmarked here.

Provenance: third web-search response shared 2026-12-25 (**46 sources**). The shared summary carried **no
URLs**; project names, figures and licenses are as reported there and were not independently verified —
settle repository, license and latency by searching each project name before use.

### 5.1 Comparison (as reported)

| Project | Approach | Latency / real-time | CPU / GPU | License | Python / ONNX |
|---|---|---|---|---|---|
| **HarmoChrono** `sep_base_48k` / `sep_pro_48k` | Causal stereo music separation | **52.67–72.67 ms** algorithmic delay; RTF **0.59** on 4 CPU threads | CPU-only viable; WebGPU/WASM optional | **Weights: CC-BY-NC-SA-4.0** (non-commercial); code Apache-2.0 | ONNX, pure CPU / WebGPU |
| **open-voicefilter-lite** | Target-speaker mask + d-vector; streaming PCM in/out | **10 ms hop**, chunk-by-chunk | CPU via ONNX Runtime | Not stated in package metadata — check package / source repo | ONNX bundled; no PyTorch at runtime |
| **realtime-vocal-separation** (Yunqi) | Causal Conv-TasNet, 512-sample blocks | **11.6 ms** algorithmic latency; RTF **0.44** on one CPU thread | Single CPU thread | Not explicitly declared in inspected metadata — check GitHub repo | ONNX Runtime streaming |
| **python-audio-separator-live** | Wraps MDX-Net / RoFormer in a low-latency streaming loop | **~1.7 s** latency on GPU; CPU depends on model | GPU recommended for low latency; CPU possible but slower | Inherits upstream model licenses | MDX `.onnx`, RoFormer `.ckpt` |
| **VoxLock** | Causal voice isolator (keeps one speaker, removes others) | **24 ms** algorithmic latency | CPU streaming | **Apache-2.0** | Python / ONNX |
| **demucs-onnx** (HT-Demucs FT) | Offline-quality 4-stem separation via ONNX | **Not low-latency**; RTF ~0.20 CPU, ~5 s per 3-min song on GPU | CPU / CoreML / CUDA / DirectML | **MIT** | ONNX, no PyTorch at inference |
| **turbo-roformer** | BS-RoFormer vocal separation on CPU | RTF **0.73** on 8-core CPU; near real-time, not low-latency | CPU (AVX512-BF16 fast path), GPU optional | **MIT** | PyTorch; not pure ONNX by default |

Direction clarification (from the summary): HarmoChrono, demucs-onnx and turbo-roformer are music-separation
models — take the instrumental / accompaniment / "other" stem to suppress speech. open-voicefilter-lite and
VoxLock are target-speaker isolators — useful to mute one specific voice, not to remove all speech.

### 5.2 Per-project notes

**HarmoChrono** — lowest-latency stereo music separation on CPU (live karaoke, music-vs-vocals with the
instrumental mix preserved).
- Causal streaming models, 11.5M–25.8M parameters; `sep_base_48k` / `sep_pro_48k` at 48 kHz, algorithmic
  delay 52.67 / 72.67 ms; RTF 0.59 on 4 CPU threads with INT8 (`sep_base_48k`, 15.7 MB).
- MUSDB18-HQ test set: 7.30–7.41 dB median cSDR, 7.62–7.83 dB median uSDR (as reported).
- License: pre-trained weights **CC-BY-NC-SA-4.0 (non-commercial)**; code and SDK Apache-2.0. Not suitable
  for a permissively licensed product without separate permission.
- Hardware: local CPU with 0 GPU; WebGPU/WASM and CUDA optional.
- Usage: the repo ships its own ONNX runtime wrapper; feed stereo float32 PCM chunks, receive instrumental
  and vocal streams (~53 ms algorithmic delay). Conceptual snippet from the summary (API may change by
  version — verify against the README):

```python
from harmochrono import StreamingSeparator

sep = StreamingSeparator(preset="sep_base_48k", precision="int8", threads=4)
for chunk in stereo_chunks_48k:          # shape (2, n_samples)
    instrumental, vocals = sep.step(chunk)
    # preserve instrumental; discard or attenuate vocals
```

**open-voicefilter-lite** — 10 ms-hop streaming ONNX, no PyTorch at runtime.
- Two ONNX models bundled in the wheel (mask predictor + d-vector speaker encoder); **no checkpoint
  download**, no PyTorch/torchaudio at runtime; deps `onnxruntime`, `numpy`, `librosa`, `soundfile`,
  `PyYAML`; hop length 160 samples at 16 kHz = 10 ms; PCM chunks in, enhanced PCM chunks out.
- License: check PyPI page / source repo (not stated in inspected metadata).
- Usage: `StreamingVoiceFilter()` → `set_enrollment(wav_16k)` → `step(pcm)` per 10 ms hop.
- For "suppress all speech": this is a target-speaker separator (remove one enrolled speaker, keep other
  voices and background). The residual `original − enhanced` preserves background but is not optimised for
  removing every voice.

**realtime-vocal-separation** (Yunqi) — 11.6 ms algorithmic latency on one CPU thread.
- Causal Conv-TasNet streaming in 512-sample blocks on one CPU thread; ONNX Runtime streaming, no PyTorch
  required for the streaming path.
- MUSDB18-HQ: **F12** (512/128 window/hop) → 11.6 ms algorithmic latency, 4.90 dB vocals SDR, RTF 0.44;
  F6 (256/64) → 5.8 ms, 4.92 dB SDR, RTF 0.56.
- License: not declared in inspected metadata — check the GitHub repo. Research-grade, low star count;
  validate quality and licensing.

**python-audio-separator-live** — MDX-Net / RoFormer live loop, GPU-friendly (~1.7 s latency on GPU; CPU
slower and may not be real-time for large models).
- Wraps `audio-separator` models in a streaming loop adapted from Facebook's `denoiser`; supports MDX-NET
  `.onnx` and BS/MelBand RoFormer `.ckpt`; default `vocals_mel_band_roformer.ckpt`; e.g.
  `UVR-MDX-NET-Inst_HQ_3.onnx` for the instrumental stem.
- License: inherits each downloaded model's license; wrapper is a separate repo.
- Usage: `python live.py -l` to list devices, then `python live.py -i "<input>" -o "<output>" -m
  UVR-MDX-NET-Inst_HQ_3.onnx`; file/batch path via `audio_separator.separator.Separator` (`load_model(...)`,
  `separate("song.mp3")`).
- Latency is not suitable for live stage monitoring but acceptable for karaoke-style dubbing.

**VoxLock** — 24 ms CPU streaming voice isolator, Apache-2.0.
- Causal voice isolator: keeps one speaker, removes other voices and background; 24 ms algorithmic latency;
  CPU streaming, no GPU. Model downloaded from Hugging Face on first use (~75 MB; 8-bit quantized version
  available). Reported on the Krisp Voice Isolation Benchmark: 4.95% WER, 0.11 background words
  leaked/min.
- Usage: `vl = voxlock.VoxLock(); caller = vl.isolate(call)`; to remove speech instead, use residual
  `original − caller` (not explicitly optimised for music preservation).
- Not a music separator.

**demucs-onnx** (HT-Demucs FT) — offline-quality, MIT, not low-latency.
- HT-Demucs FT reported as the #1 open-source vocal separator on MUSDB18-HQ with 9.19 dB median vocals
  SDR; ONNX export MIT, pure `onnxruntime` + `numpy` + `soundfile`, no PyTorch at inference.
- Performance: ~22 s per 3-min song on Apple M4 Pro CPU (one specialist), ~60–88 s for the full 4-stem bag;
  ~5–6 s per 3-min song on NVIDIA L4; RTF ~0.20 on CPU (not real-time on CPU, fast enough for near-real-time
  batch).
- Usage: `stems = separate("song.mp3", stems=["vocals", "other"])` → `stems["other"]` is the
  speech-suppressed / music-preserved mix.

**turbo-roformer** — MIT, CPU-friendly BS-RoFormer.
- RTF 0.73 on an 8-core laptop CPU; 6.7× faster than `python-audio-separator` on the same machine; quality
  equal to the stock PyTorch model; MIT. Not pure ONNX (PyTorch + custom CPU kernels); model download
  204 MB.
- Usage: `Separator(model="resurrection", precision="bf16", threads=8).separate(mix, sr=44100,
  overlap=2.0)` → instrumental; `vocals = mix − inst`.

### 5.3 Recommendation by use case (as reported)

| Scenario | Best choice | Why |
|---|---|---|
| Live karaoke / stage monitoring, < ~60 ms | **HarmoChrono** `sep_base_48k` | 52.67 ms algorithmic delay, RTF 0.59 on CPU, exact stereo complement |
| Absolute lowest latency (music vs vocals, research-friendly) | **realtime-vocal-separation** F12 | 11.6 ms algorithmic latency, RTF 0.44 on one CPU thread |
| Remove one specific speaker (call / voice agent) | **open-voicefilter-lite** or **VoxLock** | 10 ms hop / 24 ms latency, ONNX or Apache-2.0 |
| Permissive license required for production | **demucs-onnx** (MIT) or **turbo-roformer** (MIT) | MIT weights, ONNX or CPU-fast; near-real-time, not low-latency |
| GPU available, ~1.7 s latency acceptable | **python-audio-separator-live** | Largest model zoo, MDX-Net / RoFormer, live device loop |

**Most important caveat (from the summary):** the strictest low-latency music separators (HarmoChrono,
realtime-vocal-separation) are either **non-commercial** or **research-grade**. A permissive license for a
shipped product likely means **near-real-time** rather than millisecond latency — **demucs-onnx** or
**turbo-roformer** (both MIT).

### 5.4 Assessment for OpenDub (analysis, not yet decided)

- **Pipeline fit:** a background layer would sit on the captured audio: the vocal-removed instrumental is
  kept as the bed, while speech detection / Whisper still runs on the original mix (the dub text must come
  from the speech that is being removed); the dub TTS then plays over the instrumental. `DubEngine._worker`
  consumes **16 kHz mono float32 chunks**; HarmoChrono is stereo 48 kHz and demucs-onnx / turbo-roformer
  are stereo 44.1 kHz music models — resampling, stereo handling and CPU/GPU budget must be checked.
- **Latency:** the current pipeline already buffers 0.6 s silence gap up to 9 s max chunk plus ASR + MT +
  TTS, so a ~50 ms separator delay is negligible **if** the instrumental bed is delayed with the dub.
  Playing the instrumental immediately while the dub arrives seconds later would desync music and dub.
- **Licensing:** HarmoChrono's non-commercial weights and the undeclared licenses of
  realtime-vocal-separation / open-voicefilter-lite rule them out for a permissive release unless clarified;
  VoxLock (Apache-2.0) removes the wrong direction (keeps the voice); MIT options are demucs-onnx and
  turbo-roformer (near-real-time, not true streaming).
- **Size:** 15.7 MB INT8 (HarmoChrono `sep_base_48k`) is small enough for the Setup / Models… downloader;
  demucs-onnx / turbo-roformer are larger (204 MB model for turbo-roformer; exact demucs ONNX weights not
  stated in the summary).
- No implementation planned; recorded for future work.

### 5.5 Feasibility / efficiency / size chart for OpenDub (analysis)

Derived figures assume a **5 s chunk** and the dev box (RTX 3080 Ti 12 GB shared by Whisper + TTS + MT,
12-core CPU). Per-chunk cost = RTF × 5 s. Sizes marked n/s = not stated in the shared summary.

| Option | License OK for MIT app | Latency / mode | CPU or GPU load | Est. cost per 5 s chunk | Size | Speech-removal quality (reported) | Feasibility |
|---|---|---|---|---|---|---|---|
| **demucs-onnx** (HT-Demucs FT) | **Yes — MIT** | offline per chunk | CPU RTF ~0.20; GPU RTF ~0.03 | ~1.0 s CPU (1 core), ~0.15 s GPU | n/s (likely hundreds of MB) | **9.19 dB vocals SDR** | **Best overall** — fits per-chunk bed, no GPU contention |
| **turbo-roformer** | **Yes — MIT** | offline per chunk (PyTorch) | CPU RTF 0.73 (8 cores); GPU optional | ~3.6 s on 8 cores (tight) | 204 MB + PyTorch | RoFormer-level (stock quality) | Good #2 — heavier CPU + PyTorch dep |
| **HarmoChrono** `sep_base_48k` | **No — weights CC-BY-NC-SA-4.0** | streaming, 52.7 ms | CPU RTF 0.59 (4 threads INT8) | ~3.0 s CPU (4 threads) | **15.7 MB** | 7.3–7.4 dB cSDR / 7.6–7.8 dB uSDR | Technically best, **blocked by non-commercial weights** + stereo 48 kHz |
| **realtime-vocal-separation** F12 | Unknown (no declared license) | streaming, 11.6 ms | CPU RTF 0.44 (1 thread) | ~2.2 s (1 core) | n/s (small) | 4.90 dB vocals SDR (modest) | Research only — license + quality risk |
| **python-audio-separator-live** | Per-model (inherits) | ~1.7 s GPU streaming loop | GPU recommended; CPU slow | ~1.7 s latency; GPU shared | n/s (100s MB) | high with RoFormer | Medium — GPU contention with Whisper/TTS |
| **VoxLock** | Yes — Apache-2.0 | streaming, 24 ms | CPU, 75 MB | low | 75 MB | wrong direction (keeps caller, removes background) | Not suitable |
| **open-voicefilter-lite** | Unclear | streaming, 10 ms hop | CPU, ONNX | low | n/s (bundled) | one enrolled speaker only | Not suitable |

**Summary**

- **Feasible:** yes. A speech-suppressing, music-preserving layer is a normal vocal-separation task; the
  existing chunked pipeline means a per-chunk (non-streaming) separator adds no latency beyond what
  dubbing already buffers, provided the **instrumental bed is delayed/played together with the dub**.
- **Real constraint is licensing, not compute:** the true-streaming, tiny, low-CPU options (HarmoChrono
  15.7 MB; realtime-vocal-separation) are non-commercial or unlicensed; the permissively licensed ones are
  offline-quality (MIT: demucs-onnx, turbo-roformer).
- **Best options in order:** (1) **demucs-onnx (HT-Demucs FT)** — MIT, best reported quality, RTF ~0.20
  CPU so it runs alongside Whisper/TTS without touching the 12 GB GPU; (2) **turbo-roformer** — MIT, BS-
  RoFormer quality, 204 MB, CPU RTF 0.73 is tight on long chunks; (3) **HarmoChrono** — ideal streaming
  numbers (52.7 ms, 15.7 MB, CPU-only) if the non-commercial license is acceptable or permission is
  obtained.
- **OpenDub integration shape:** a Voice-panel checkbox ("Keep background music/noise (remove voices)"),
  separator on the captured chunk in a background thread → instrumental bed queued and played with the dub;
  speech detection / Whisper keeps running on the original mix. Works naturally in **App (Mute and Dub
  Over)** mode, where the original app audio is already muted; for system-loopback overlay modes the
  original would need muting/ducking too. Model download would go into Setup / Models… while keeping core
  startup unaffected. A spike test on real music+speech and noise+speech clips is needed before committing
  to a model (est. 2–3 days for the simplest demucs-onnx path). Not scheduled.

### 5.6 Initial demucs-onnx benchmark notes (2026-12-25, dev box, RTX 3080 Ti 12 GB / 24 logical cores)

Picked for the first implementation: **`demucs-onnx` 0.3.5** (MIT), **vocals specialist** (`htdemucs_ft_vocals`,
`separate_stem`-style single specialist) with instrumental = `mix − vocals` — keeps drums/bass/other/noise in
the bed, only one specialist run per segment (cheapest quality option). Models downloaded: `fp32`
`htdemucs_ft_vocals.onnx` 301.8 MB, `fp16weights` `htdemucs_ft_vocals_fp16weights.onnx` 157.9 MB (weights
fp16, compute fp32, same runtime/RAM/latency, ~6e-5 max abs diff). The package pins the ONNX graph to
7.8 s / 44.1 kHz stereo segments (`N_SAMPLES = 343980`) and resamples mono/16 kHz in and out via `soxr`.

Synthetic test mix (synthesized chords+bass+drums / room noise + real Arabic speech at 16 kHz mono,
resampled 44.1 kHz stereo, 9 s) — metrics: speech attenuation in the instrumental bed (`err = bed − music`,
lower = more speech removed) and music preservation (`music vs err`, higher = cleaner bed).

| Config (ORT) | Load | 7.8 s segment | 5 s chunk | 9 s chunk | Quality (music mix) | Quality (noise mix) |
|---|---:|---:|---:|---:|---|---|
| CPU fp32, default threads (24) | 3.6 s | 1.33 s (RTF 0.17) | 1.25 s | 2.57 s | speech −16.7 dB, music +16.1 dB | speech −12.1 dB, bg +12.1 dB |
| CPU fp16weights, default threads | 3.8 s | 1.40 s (RTF 0.18) | 1.28 s | 2.58 s | identical (−16.7 / +16.1) | — |
| CPU fp32, 4 threads | 4.1 s | 1.93 s (RTF 0.25) | 1.75 s | 3.47 s | identical | — |
| CPU fp32, 8 threads | 4.0 s | 1.42 s (RTF 0.18) | 1.77 s | 2.73 s | identical | — |

Conclusions so far: **CPU-only is comfortably real-time for per-chunk separation** (5 s chunk ~1.25 s,
9 s chunk ~2.6 s, ~3 s model load), so demucs does not need the GPU that Whisper/TTS/MT already share.
fp16weights == fp32 in quality and speed here, at half the download → use `fp16weights`.
GPU (CUDA EP) results (onnxruntime-gpu 1.22 staged in `tmp/ortgpu122` + CUDA 12.9 DLLs, app stopped, idle
928 MB VRAM; fp16weights model also tested on CPU 1.22: 1.45 s / 7.8 s seg, 5 s chunk 1.42 s, 9 s 2.79 s):

| Config | Load | 7.8 s seg | 5 s chunk | 9 s chunk | Quality | Peak GPU mem |
|---|---:|---:|---:|---:|---|---:|
| CUDA fp32 (HEURISTIC cuDNN) | 8.1 s | 0.10 s (RTF 0.01) | 0.10 s | 0.21 s | identical (−16.7 / +16.1; noise −12.1 / +12.1) | 8369 MB (+7.4 GB) |
| CUDA fp16weights (HEURISTIC) | 6.4 s | 0.10 s (RTF 0.01) | 0.10 s | 0.21 s | identical | 8339 MB (+7.4 GB) |

CUDA is ~12× faster but peaks at **+7.4 GB VRAM** — does not fit beside Whisper+TTS+MT (8.4 GB on the 12 GB
RTX 3080 Ti). Leaner CUDA configs were tried and rejected: `cudnn_conv_algo_search=DEFAULT` makes conv ops
run in "Fallback mode. May be extremely slow." (minute-long runs, 333 W), and `gpu_mem_limit` caps + disabled
memory pattern also stalled. So the layer is **CPU by default** on this machine, with the code path kept for
bigger GPUs: `keep_background_device: "cuda"` in the config (+ onnxruntime-gpu + ~8 GB free VRAM), falling
back to CPU when CUDA is unavailable.

Quant options checked: GGUF `thepatch/htdemucs-GGUF` publishes only F16/F32 (no q4; `demucs.cpp` uses GGML,
not GGUF, and llama.cpp has no Demucs runtime); fp8 is not available on Ampere/ORT (no FP8 hardware on
RTX 3080 Ti); fp16weights ONNX is the practical low-precision variant, int8 dynamic quant (cross-transformer
only, per sevagh's demucs.onnx write-up) is a possible CPU-only experiment.

## 6. Field notes from live testing (2026-12-25) — recorded for later

### 6.1 Gender matching is flaky (user observation)

Live: the same person can be detected as female on one chunk and as male on the next; it only works well
when chunks are long and solid. Cause: gender mode classifies **each chunk independently** on the most
energetic 3 s window with thresholds `p_female ≥ 0.65 / ≤ 0.35`; short/noisy/music-bedded chunks swing
across the threshold. Ideas (not implemented, deferred): per-speaker rolling audio buffer re-classified over
accumulating ~6 s with lock at `p ≥ 0.8 / ≤ 0.2` and voice swap only on a confident flip; gender-only mode
median of the last 2–3 chunk probabilities; and/or a stronger classifier model (e.g. ECAPA-TDNN / wav2vec2
based gender models — larger than the 0.64 MB syntropic ONNX, ~15 MB+; see §2 for candidates).

### 6.2 Voice bank loudness varies widely (user observation)

Some bank voices are much quieter than others (TTS output level follows the reference clip / voice).
Options: measure rendered loudness per bank voice and either drop the quiet outliers from `assets/voices/`
or normalize — e.g. per-voice gain table (from RMS of a fixed preview phrase per voice) applied after TTS
decode, or generic post-TTS RMS normalization/limiter. Also applies to custom reference clips. Not implemented.

## 7. Adaptive dub speed-up when the dub falls behind (idea, 2026-12-25)

Suggested after live dubbing: when the dub starts lagging behind the source, slightly modulate the voice
speed (e.g. 1.0 → up to 1.15–1.2×, pitch-preserving) so it catches up instead of drifting further or dropping
chunks. Current behaviour: the chunk queue keeps at most 3 waiting chunks (drops oldest and logs
`processing slower than realtime: dropped N stale waiting chunk(s)`), but `audio_q` (TTS audio waiting for
the player) is unbounded and playback never shortens.

Possible approach: estimate backlog (sum of queued TTS durations / arrival time vs playback position); when
it exceeds ~5–8 s, apply pitch-preserving time-stretch (WSOLA / phase vocoder / light OLA; NOT plain
resampling, which changes pitch) at a modest ratio capped ~1.15–1.2× (briefly up to ~1.3× for big drifts,
rushed/artifacty beyond that), easing back to 1.0× once caught up; also trim inter-utterance silence padding
first (cheap). Log e.g. `dub speed 1.12× (catching up N s)`. No documented speed parameter on llama-server
`/tts`, so it would be client-side post-processing of the decoded TTS audio in the player (or after
`wav_bytes_to_float`). Not implemented.
