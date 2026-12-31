# OpenDub

<p align="center">
  <img src="assets/splash.gif" width="520" alt="OpenDub splash screen"><br>
  <sub><a href="assets/opendub-demo.mp4">open the demo video</a></sub>
</p>

<p align="center">
  <strong>Hear any app in your language. Live, on your machine, in a voice you choose.</strong><br>
  Real-time audio capture → faster-whisper → translation → Qwen3-TTS voice cloning<br>
  Windows &amp; Linux · 100 source languages · 10 spoken targets · no cloud APIs
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#capture-modes">Capture modes</a> ·
  <a href="#voices-and-background-audio">Voices</a> ·
  <a href="#performance-and-hardware">Performance</a> ·
  <a href="#updating-and-syncing-an-installed-copy">Updating</a> ·
  <a href="#troubleshooting">Troubleshooting</a>
</p>

OpenDub listens to audio playing on your computer, recognizes the speech, translates it, and speaks the result through your speakers or headphones. It is a desktop GUI application built on **faster-whisper**, **llama.cpp** (Qwen3-TTS and Hy-MT3, 1.8B default with optional 7B/30B-A3B builds) and **ONNX Runtime**.

After the initial runtime and model downloads, speech processing stays on your machine: no cloud transcription, no cloud translation, no hosted TTS, no accounts, and no third-party API keys.

<p align="center">
  <img src="assets/opendub-main-window.jpg" width="760" alt="OpenDub main window showing the Voice, Audio, and Engine panels"><br>
  <sub>Test it live here: <a href="https://english.almayadeen.net/live">https://english.almayadeen.net/live</a></sub>
</p>

## What OpenDub does

- **Dubs applications, not just files.** Capture one specific process, system loopback, or your microphone, then listen to the dubbed speech on the output device you pick **in realtime.**
- **Understands Whisper's 100 languages.** Use **Auto** source language, or choose from 34 explicit language presets in the dropdown.
- **Speaks 10 target languages.** English, Spanish, French, German, Italian, Portuguese, Russian, Japanese, Korean, and Chinese — plus **Auto**, which follows your PC's language when supported and otherwise falls back to English.
- **Clones voices across languages.** By default, **Realtime clone (unlimited live speakers)** clones a fresh voice from every chunk's live speech; **Realtime clone (up to 8 live speakers)** locks one ~8 s profile per tracked speaker (selecting it automatically enables diarization; unchecking diarization switches to **Realtime clone (1 live speaker)** with one shared profile). You can also use the bundled voice, 20 included reference clips, or your own 3–30 s clip. The reference supplies the timbre; **Target language** determines what language it speaks.
- **Adapts to multiple speakers.** Optional CPU voice gender matching and session speaker diarization can choose different preset voices as speakers change.
- **Keeps the atmosphere.** In App mode, an optional HT-Demucs vocals separator removes original speech and plays the remaining background music/noise bed underneath the dub. Note: Demucs removes **all** vocals, including sung vocals/lyrics in songs — only instrumental music/noise remains in the background bed.
- **Changes most things live.** Retarget capture, change the dub language or English translation route, adjust volumes, toggle source-language lock or speaker modes, and turn the background layer on or off without restarting the session.
- **Fits your desktop.** Dark or light frameless interface in **11 UI languages**: all 10 dub languages plus Arabic. Every setting has a click-only **(i)** card explaining what it does — no hover popups.

> **What OpenDub is not:** it is a chunk-based dubbing pipeline, not a word-by-word simultaneous interpreter or lip-sync system. It finishes an audio segment, transcribes/translates it, synthesizes speech, and plays it. Expect phrase-level delay shaped by speech pauses, chunk length, and synthesis speed. Same-language passthrough is also not implemented: English audio with an English target still runs Whisper → Qwen3-TTS. There is no source separation: overlapping speakers in one chunk are dubbed with a single TTS voice in every voice mode.

## Language support

There are three independent language settings, which is worth keeping straight:

| Layer | Supported languages | Notes |
|---|---|---|
| **Source speech** (`Source language`) | **Auto** (all 100 faster-whisper languages) or 34 named presets | Explicit selection skips language detection. Auto can lock to one language per session or follow language changes. |
| **Dubbed speech** (`Target language`) | **Auto** + English, Spanish, French, German, Italian, Portuguese, Russian, Japanese, Korean, Chinese | Qwen3-TTS speaks these 10 languages. All targets default to Whisper **transcribe → Hy-MT3-1.8B** (including English); uncheck **Hy-MT3 for English** for the faster/lower-VRAM direct Whisper `translate` fallback. |
| **Application interface** (title-bar selector) | English, Español, Français, Deutsch, Italiano, Português, Русский, 日本語, 한국어, 中文, العربية | Rebuilds the window live without changing the dub language, stopping capture, or clearing the log. Engine log lines, dialog bodies, and device names remain in their original form. |

## How the pipeline works

```text
Audio source (16 kHz mono)
  Windows: WASAPI process loopback (App), endpoint loopback (System), or microphone input
  Linux:   PulseAudio / PipeWire monitor via parec, or an input source
        │
        ▼
Adaptive 20 ms voice-activity chunker
  threshold = max(user floor, 0.22 × recent speech envelope)
  2 s silence gap · 9 s maximum chunk (defaults)
        │
        ▼
Bounded queue → fragment merge · stale-work dropping when behind · repetition / duplicate guards
        │
        ▼
faster-whisper (large-v3 by default; CUDA float16, CPU int8 fallback)
  ├─ All targets default:  Whisper transcribe → Hy-MT3-1.8B ────────┤
  └─ English fallback:     Whisper task="translate" (unchecked) ────┤
                                                                   ▼
                                      Qwen3-TTS-12Hz-1.7B-Base Q8_0 (llama-server /tts)
                                      zero-shot timbre cloning from selected reference clip
                                                                   │
                                                                   ▼
                                      Selected playback device (+ optional HT-Demucs bed in App mode)
```

Engineering details that keep long sessions usable:

- **Context and hallucination guards.** Whisper runs with `condition_on_previous_text=False` and VAD filtering (`vad_filter=True`) through versioned policies in `scripts/transcribe_policy.py` (`B0` legacy, `B1`–`B7` superseded/frozen, `B8` current; used by both the app and offline benchmarks). B8 builds on B4–B7: it first checks Silero VAD speech in the chunk's base audio before boundary-overlap prepend and skips chunks with <1.0 s speech, preventing overlap- or music-induced hallucinations. Segments are dropped when Whisper's own confidence is poor, using **independent per-model profiles** in `scripts/text_guard.py` (`WHISPER_CONFIDENCE_PROFILES`, B4–B8): reject when `avg_logprob <= logprob_floor` (`small` -1.65, `medium` -1.40, `large-v3` -1.35) or (`no_speech_prob >= 0.90` and `avg_logprob <= logprob_cut`: `-0.9` small, `-1.0` medium/large-v3). A repetition filter collapses phrase/sentence loops and repeated word runs before translation; B6 also collapses short 2–3-word phrase loops with ≥4 units, preserves 4–5-word double phrasing (natural poems/songs), and discards degenerate loops that leave only a tiny fragment. Near-duplicate/fuzzy transcript variants within the last 3 emitted chunks are skipped; B5 adds a modest-extension guard (coverage ≥50% requires fuzzy similarity ≥0.80) preserving genuine continuations such as “with my hair”; B7 also remembers skipped duplicate texts for 15 minutes (last 8) so orphan repeats after a long gap are suppressed. B8 adds a narrow **whole-string source-label guard**: after repeat collapse and overlap strip, a chunk whose entire normalized text is just a known non-speech/credit/CTA label (`موسيقى`, `ترجمة نانسي قنقر`, `اشتركوا في القناة`, or the same label repeated) is skipped before MT/TTS, while ordinary sentences containing those words are never dropped. Boundary-overlap audio is committed only with the accepted source text that produced it (`OverlapState`), so skipped chunks never leak unanchored tail audio into the next chunk; duplicate history clears on overload gaps.
- **No-speech recovery.** Every chunk is padded by Whisper to its 30 s window, which can trip Whisper's no-speech gate on quiet, short, or dialect speech. An empty first result triggers one retry with VAD filtering and the gate open; retries require duration-scaled text evidence (`>= max(3, min(16, round(1.2 × chunk seconds)))` alphanumeric chars) plus the same confidence gate, and genuinely non-speech chunks are logged and skipped. No phrase/keyword lists are used.
- **Graceful overload behavior.** If recognition and synthesis cannot keep up with the source, OpenDub drops stale waiting chunks instead of building an ever-growing multi-minute backlog. This keeps it following live audio, at the cost of skipping speech under sustained overload.
- **Local server lifecycle.** OpenDub manages `llama-server` for TTS on port **8081** by default and, when needed, a second `llama-server` for Hy-MT3 on port **8082**. The translator starts whenever the active target route needs Hy-MT3 (all targets by default, including English) and is stopped after a short delay when switching to the direct-English fallback (or stopping dubbing while English is the target) to free memory/VRAM.

## Requirements

### Operating systems and audio tools

- **Windows 10 2004+ / Windows 11, x64** (WASAPI loopback, process loopback, and `pycaw` device control).
  - **App mode on Windows also requires an active virtual playback device**: **VB-CABLE** (`CABLE Input`) or **Voicemeeter** (`Voicemeeter Input`). VB-CABLE is free from [vb-audio.com/Cable](https://vb-audio.com/Cable/). Install its setup program **as administrator**, then **reboot**. System loopback does not need it.
  - **Microphone mode on Windows** needs microphone access allowed for desktop apps (Windows Settings → Privacy & security → Microphone).
- **Linux** with PulseAudio or PipeWire's PulseAudio compatibility layer and the CLI tools `pactl`, `pacat`, and `parec` (typically the `pulseaudio-utils` package), plus `python3-tk` for the GUI.
  - Linux support was exercised in **WSL2 (Ubuntu 24.04)**; real hardware sinks, microphones, browser stream routing, and A/V sync on a native Linux desktop still need broader testing. See [docs/LINUX-WSL-TESTING.md](docs/LINUX-WSL-TESTING.md).
  - **WSL cannot capture audio from Windows-host applications.** Audio must play inside the Linux PulseAudio/PipeWire server that OpenDub is talking to.

### Compute, Python, and storage

| Component | Recommendation | Notes |
|---|---|---|
| **GPU** | NVIDIA GPU recommended | Setup auto-selects a prebuilt llama.cpp `b13705` runtime: **CUDA 13.5** (Turing+, compute capability ≥ 7.5, driver supporting CUDA ≥ 13.5), **CUDA 12.x** build (older NVIDIA GPUs or older drivers), **Vulkan** (AMD, Intel, older GPUs), or **CPU**. |
| **VRAM** | **12 GB** comfortable; **8 GB** practical baseline | `large-v3` + Qwen3-TTS + Hy-MT3-1.8B fits comfortably on a 12 GB card. Optional larger translators: **30B-A3B Q4_K_M** runs live within a ~90–94% VRAM budget on 12 GB via CUDA CPU experts + an automatic GPU cache (~1.3–1.6 s/chunk); **7B Q4_K_M** needs ~5.6 GB: on 12 GB it works with **Whisper medium** + Q8 TTS (~93.8% VRAM measured live); with `large-v3` on 12 GB it peaks ~98.7% and is too tight, so 16 GB+ with `large-v3` remains the recommended 7B setup. On 4–6 GB cards prefer `medium`/`small`, and uncheck **Hy-MT3 for English** (direct translate) if VRAM is tight. |
| **AMD / Intel GPUs** | llama.cpp can use **Vulkan**; Whisper is the constraint | faster-whisper uses CTranslate2 (`cuda` then CPU fallback). CTranslate2 ROCm wheels expose AMD GPUs through the `"cuda"` device API, but AMD Whisper execution is **untested** in this project. Without a compatible Whisper GPU backend, Whisper runs on CPU. |
| **CPU-only** | Works, but is not true real-time with `large-v3` | Use `small` (`int8` on CPU), lock the source language, and for English consider unchecking **Hy-MT3 for English** (direct translate avoids Hy-MT3 CPU overhead). The bounded queue prevents unlimited lag. |
| **RAM / disk** | **16 GB+ RAM** (32–64 GB comfortable) · **10–12 GB free disk** | Core models and llama.cpp need roughly 6–8 GB installed; add ~1.9 GB for Hy-MT3-1.8B and headroom for archives and the Hugging Face cache. Optional larger translators add ~4.8 GiB (7B) or ~18.2 GiB (30B-A3B); the 30B keeps experts in RAM, so 32–64 GB RAM is recommended (64 GB tested). |
| **Python** | **3.12** recommended (**3.11** also runs the app) with Tk | Python 3.12 is required for **speaker diarization** (`polyvoice==1.0.0`). Standard Windows Python includes Tk; on Debian/Ubuntu install `python3-tk`. |
| **Git** | Optional, for updates and checkout sync | Needed only for `git fetch`/`pull` updates and git-aware file sync. |

## Quick start

### 1. Get the app and Python dependencies

Run OpenDub either directly from a git checkout or from a plain copied app folder. It stores its models, runtimes, config, and temporary files relative to the folder containing `opendub.pyw`.

**Recommended — isolated `.venv`:**

```bat
:: Windows (Command Prompt)
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

```bash
# Linux (Ubuntu/Debian: sudo apt install python3-tk pulseaudio-utils)
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

`requirements.txt` uses platform markers for Windows audio packages, Linux NVIDIA CUDA/cuDNN libraries for CTranslate2, and Python ≥ 3.12 for `polyvoice`.

Launch the GUI:

- **Windows:** double-click **`OpenDub.vbs`** (silent `pythonw` start, no console flash) or **`OpenDub.cmd`**. Both resolve, in order: bundled `runtime\python\pythonw.exe` (portable builds), `.venv\Scripts\pythonw.exe`, `OPENDUB_PYTHONW`, standard 64-bit Python installs (3.12/3.13/3.14/3.11 in per-user, `%SystemDrive%`, or Program Files locations), `pyw.exe` / `py.exe -3.12`, then `pythonw.exe` on PATH (ignoring WindowsApps Store stubs). If no usable Python exists, they show install instructions. Get 64-bit Python 3.12 from [python.org](https://www.python.org/downloads/windows/) if needed.
- **Linux:** run `chmod +x opendub.sh` once, then `./opendub.sh`.

If core Python packages are missing when the app starts, OpenDub offers to create `.venv` and install `requirements.txt` into it (or install into the current interpreter), then asks you to relaunch.

### 2. Prepare Windows App mode (if you want original audio muted)

If you plan to use **App (Mute and Dub Over)** on Windows:

1. Install [VB-CABLE](https://vb-audio.com/Cable/) (or Voicemeeter) using an administrator account, then reboot.
2. Confirm an output named **CABLE Input** or **Voicemeeter Input** is active in Windows sound devices.
3. In OpenDub, click **Refresh** in the Audio panel.

You can skip this and choose **System loopback** immediately, understanding that the original audio stays audible and capture pauses while the dub plays.

### 3. Download models and runtimes

On a fresh install, OpenDub presents two choices:

- **Recommended defaults** — applies hardware-aware recommendations and downloads that setup: on 12 GB-class GPUs Whisper medium + Qwen3-TTS Q8_0 + Hy-MT3 Q8_0 (+ optional features); on 8 GB/no-NVIDIA systems Whisper small + Qwen3-TTS IQ4_XS (Q4_K_M instead on Blackwell sm_120) + Hy-MT3 Q4_K_M, core models only (optional features download on demand).
- **Customize** — opens **Setup / Models** so you can choose the Whisper size, Qwen3-TTS quant, Hy-MT3 quant, and download only the items you want.

You can reopen Setup / Models any time. Click **Setup / Models…** to open a compact **one-line-per-item inventory** of all components — llama.cpp runtime, Qwen3-TTS backbone/mmproj, default voice reference, Whisper model, Hy-MT3 translator, gender classifier, diarization models, background voice remover, and FireRedVAD music/speech detector — each with ✓/✗ status. The **Background voice remover** row has a backend selector **HarmoChrono (default) / Demucs** with a combined `(i)` card; when the selected backend is missing the row shows **Install** (HarmoChrono: installs the tiny `harmochrono` package + downloads `sep_base_48k` FP16+INT8 weights ~46 MB; weights CC-BY-NC-SA-4.0 non-commercial) or **Download** (Demucs ~158 MB), and when installed shows **Delete** (removes the selected backend's model files). **Use GPU** / **Remove GPU runtime** appear only when Demucs is selected. Every row has a small **(i)** info card explaining what it does; the Whisper and Hy-MT3 cards include pros/cons for each size/quant. The **Whisper** row is a **dropdown** with **small / medium / large-v3**, each marked installed or download; selecting changes the Whisper model and **Download/Delete** acts on the selected model's Hugging Face cache. The **Qwen3-TTS** row is a **dropdown** with **Q8_0** (default, highest quality), **IQ4_XS** (recommended low-VRAM, ~886 MiB, quality near/above Q4_K_M; avoid on Blackwell sm_120/RTX 50-series), and **Q4_K_M** (compatibility fallback especially for Blackwell), each marked installed or download; selection is saved as `tts_quant` and applies on the next Start. The **Hy-MT3 translator** row is a **dropdown** with **Q8_0** (1.8B default, highest quality), **Q4_K_M** (1.8B near-Q8 quality, faster, ~0.5 GB less VRAM), **7B_Q4_K_M** (optional larger 7B, ~4.79 GiB, best on 16 GB+), and **30B_A3B_Q4_K_M** (optional 30B MoE, ~18.17 GiB, CUDA CPU experts + automatic GPU cache: 12 GB measured live budget; defaults 16 GB → 4096 MiB, 24 GB → 8192 MiB, 32 GB+ → 10240 MiB), each marked installed or download, with **Download** if the selected model is missing or **Delete** if installed; selection is saved as `mt_model` and applies on the next Start. When **30B_A3B_Q4_K_M** is selected, a **30B-A3B MoE GPU cache customization** section appears below the inventory: enter exact cache MiB (blank/auto = default; 0 disables; 0–16384) or tick **Offload everything to GPU** to put all layers on GPU when VRAM fits (greyed out otherwise; ignores cache field). When anything is missing, **Download all missing models** appears at the bottom and downloads all missing core/optional components plus the selected translator quant and Whisper model (retries with backoff, resumes where supported, cancellable). If you enable a model-backed option when its model is missing — **Match voice to speaker gender** (0.64 MB), **Different voice per speaker (diarization)** or **Realtime clone (up to 8 live speakers)** (~8.5 MB), or **Keep background music/noise** (~158 MB) — OpenDub asks “model not downloaded (size). Download now?”; **Yes** downloads it in the background and keeps the option enabled, **No** leaves the option off.

| Component | Approximate download | Location | Required? |
|---|---:|---|---|
| llama.cpp `b13705` runtime (auto-detected CUDA / Vulkan / CPU build) | ~27–374 MB on Windows; up to ~0.65 GB download / ~0.8 GB extracted on Linux CUDA | `llama-cpp/` (Windows), `llama-cpp-linux/` (Linux, matching `cudart` included) | Yes |
| Qwen3-TTS-12Hz-1.7B-Base `Q8_0` backbone + `mmproj` | ~2.1 GiB combined | `models/` | Yes |
| Hy-MT3 translator (selected in Setup / Models) | ~1.9 GB 1.8B Q8_0 (default) · ~1.3 GB 1.8B Q4_K_M · ~4.8 GiB 7B · ~18.2 GiB 30B-A3B | `models/` | Yes — one model (optional larger builds) |
| faster-whisper model for the selected Whisper size (`large-v3`, `medium`, or `small`) | ~3.1 GB / ~1.5 GB / ~0.5 GB | Hugging Face cache (`HF_HOME` respected) | Yes — one model |
| Bundled voice reference | Bundled in `assets/`, copied to `models/` if needed | `assets/zen-default-voice-ref.wav` | Bundled |
| Gender classifier (`syntropicsignal-ai/gender-voice-classifier`) | ~0.64 MB | `models/gender_classifier_200k.onnx` | Optional (gender matching) |
| polyvoice speaker-diarization models | ~8.5 MB | `models/polyvoice/` | Optional (diarization; Python 3.12) |
| HT-Demucs FT vocals ONNX (background separator) | ~158 MB | `models/demucs/` | Optional (Keep background) |
| HarmoChrono splitter (`sep_base_48k` FP16+INT8 + `harmochrono` package) | ~46 MB weights + ~0.06 MB package | `models/.cache/harmochrono-hf/` + app `.venv` | Optional experimental (weights CC-BY-NC-SA-4.0, non-commercial) |

**Translator quant management:** the core Setup / Models flow does not silently download a translator model; use the **Hy-MT3 translator** dropdown in **Setup / Models…** to pick **Hy-MT3-1.8B Q8_0** (~1.9 GB; default), **1.8B Q4_K_M** (~1.3 GB), optional **7B_Q4_K_M** (~4.79 GiB; works on 12 GB with Whisper medium + Q8 TTS at ~93.8% VRAM measured live; best on 16 GB+ with `large-v3` — with `large-v3` on 12 GB it peaks ~98.7% and is too tight), or optional **30B_A3B_Q4_K_M** (~18.17 GiB MoE; on CUDA runs CPU experts with an automatic GPU expert cache targeting 90–94% VRAM — tested live on 12 GB at ~91.4% peak, ~1.3–1.6 s/chunk, and faster on 24 GB+), download the selected model, or delete installed models (also shown one line per component with Delete buttons for other downloaded items). All targets — including English by default — use transcribe → Hy-MT3; if a route needs MT and the selected model is missing, pressing **Start dubbing** also offers to download that file into `models/`. After downloading, press **Start dubbing** again. To skip Hy-MT3 on English, uncheck **Hy-MT3 for English** (direct Whisper translate fallback). Deleting the selected model switches to another installed translator model when available (or requires downloading one first). Selecting a Whisper size that is not in the Hugging Face cache yet also downloads that model when Whisper is first loaded; running Setup with that size selected first avoids surprises. Full larger-model measurements, VRAM scaling for other GPUs, and community-tip triage: [docs/HY-MT3-LARGE-MODELS.md](docs/HY-MT3-LARGE-MODELS.md).

**Optional terminology glossary:** create `models/mt_glossary.txt` with one `source term = target term` per line (`=>`, `->`, and `→` also accepted; lines starting with `#` are comments). Matching ignores Arabic diacritics/tatweel and permits attached Arabic prefixes (`و/ف/ب/ل/ك`, plus optional `ال`, e.g. `بمسيرات`, `والمسيرات`) while rejecting matches inside longer stems/suffixes. Entries are matched longest-source-first and overlapping matches are suppressed, so more specific terms win; only matching entries (up to 12, 400 chars) are added to the Hy-MT3 prompt as terminology preferences, and no file/no match leaves the prompt unchanged. It is re-read on each translation (no restart needed) and applies to whichever target language you are using, so write the target term in that language. Example: `مسيرات = drones`, `العنوين = headlines`. Validated in `docs/MT-BENCHMARKS.md`; fixed drones and headlines on both Q8_0 and Q4_K_M, while generic prompt/context changes did not.

### 4. Choose input, output, and language

1. **Audio → Capture mode:** choose **App (Mute and Dub Over)** and pick the browser/player that is currently producing audio, or choose **System loopback**. For voice input, choose **Microphone** and pick your input device — use headphones or a virtual output in **Play dub to** to avoid feedback.
2. **Play dub to:** explicitly select your real headphones or speakers. Do **not** select the silent virtual cable here.
3. **Engine → Target language:** pick a target (or leave **Auto** for your PC's language). Leave **Source language = Auto**; **Lock** defaults **off on NVIDIA GPU** (re-detects every chunk) and **on for CPU** (keeps the first detection). Turn it on/off as needed.
4. Click **▶ Start dubbing**. Press **■ Stop** or close the window cleanly to restore routing and release devices.

## Capture modes

Understanding where audio comes from — and where the original goes — prevents most first-run surprises.

| | **App (Mute and Dub Over)** — default | **System loopback** — fallback | **Microphone** |
|---|---|---|---|
| What is captured | **Windows:** per-process WASAPI loopback of the chosen process tree.<br>**Linux:** monitor of a private `OpenDub` null sink fed by the chosen PID's streams. | **Windows:** WASAPI loopback of the selected output endpoint.<br>**Linux:** monitor source of the selected PulseAudio sink. | **Windows:** WASAPI input stream of the chosen microphone/device (channels downmixed to mono, resampled to 16 kHz).<br>**Linux:** a non-monitor PulseAudio/PipeWire input source via `parec`. |
| What happens to the source | **Windows:** default playback across all three Windows audio roles moves to `Voicemeeter Input` or `CABLE Input`, so the original stream plays into a silent sink. The dub is rendered directly to **Play dub to**.<br>**Linux:** only the target app's streams move into the `OpenDub` null sink; other apps keep their sinks. | The original audio continues to play normally. The dub plays alongside it (or to a separate output device selected in **Play dub to**). | Nothing is muted and Windows default devices are untouched: your voice is recognized and the dub plays through **Play dub to**. Pick a virtual cable there to send the dub into a call or OBS. |
| Feedback handling | Process/null-sink capture does not listen to the dub's real output endpoint, so it does not transcribe its own dub. | OpenDub deliberately resets capture while its own dub is playing (`playing` guard). It avoids dubbing itself, but speech in the source during dub playback is not captured in this mode. | **Mute mic while dub plays** (default off) pauses microphone capture during playback. Headphones or a virtual output are the clean setup; speakers without the guard can feed the dub back into the mic. |
| Side effects & limits | On Windows, other apps that follow the system default output also become silent until Stop. The source app must follow default-device changes, and DRM, exclusive-mode, or elevated audio can refuse process capture. | Original speech is audible under the dub, capture is post-volume, and phrases spoken while the dub is playing are skipped. Choose headphones in **Play dub to** if you want the dub separate from room audio. | Best for spoken phrases rather than continuous overlapping conversation; chunk timing adds phrase-level delay. On Windows, desktop microphone access must be allowed in Settings → Privacy & security → Microphone. |
| Cleanup | Restores saved default devices (Windows) or moves streams back and unloads the null sink (Linux) on Stop / clean close. On Windows, startup also repairs a stuck silent-sink default using the remembered `last_out_id`. | No device switching required. | No device switching required. |

**Rules of thumb:**

- Want to *replace* the original voice in your headphones? Use **App mode**.
- Want zero virtual-cable setup or want to monitor speakers while dubbing to headphones? Use **System loopback**.
- App mode selected a PID but OpenDub detects no audio? Click **Refresh** and pick the current PID; if the meter stays flat while media is playing, **relaunch the target program**, start playback, and reselect it.
- Want to dub your own voice for a call or stream? Use **Microphone** with headphones or a virtual cable selected in **Play dub to**. Enable **Mute mic while dub plays** only when speakers are unavoidable.
- On Linux, click **Refresh** and start playing audio in the target app before selecting it — App mode lists active PulseAudio sink inputs, not installed programs. Microphone mode lists input sources and filters out monitor sources.

## Voices and background audio

### Voices and cloning

- **Realtime clone — two Voice options:**
  - **Realtime clone (unlimited live speakers) — default:** every chunk gets a fresh voice reference built from that chunk's live speech-active audio (VAD-trimmed pauses, whole utterances joined with short fades and gaps, level-normalized, capped at 10 seconds). Voices follow whoever is speaking in each chunk — unlimited speakers. Very short chunks reuse the previous live reference, falling back to the bundled reference until usable live speech arrives. No voice profile is locked. **Match voice to speaker gender**, **Different voice per speaker (diarization)**, **Auto-reset voices every**, and **Graceful reset** are disabled for this option; their saved settings are kept and restored when you switch back to the locked-profile clone option.
  - **Realtime clone (up to 8 live speakers):** always listed in the Voice dropdown; selecting it automatically checks **Different voice per speaker (diarization)**. Each tracked speaker gets their own ~8 seconds locked profile built from speech-active live audio (VAD silence trimmed, whole utterances joined with short fades and gaps, level-normalized, frozen at ~8 seconds; 10 seconds speech hard cap; up to 8 speakers, extra speakers fold into speaker 1); uncertain chunks reuse the previous live voice without updating a speaker profile. Unchecking diarization switches the option to **Realtime clone (1 live speaker)**: one shared ~8 seconds profile reused for the whole capture (listed alongside Up to 8 while active). Profiles grow during the first chunks and fall back to the bundled reference until usable live speech is captured.
  - **Preview voice** explains that there is no clip to preview for either realtime-clone option (it synthesizes nothing). Live references inherit capture quality (music/noise, mic distance).
- **Bundled voice (reference clip):** clones the bundled reference clip with its known transcript — a fixed, consistent fallback instead of live cloning. Configs that saved the old `Default voice (bundled)` or `Realtime clone (live speaker)` selections migrate to **Realtime clone (unlimited live speakers)** on first load; the bundled clip remains selectable here.
- **20 preset clips (`assets/voices/`):** ready-to-use references, listed in the dropdown by readable names such as `Female 03` or `Male 06 · Australian`. Drop your own 3–30 s `*.wav` files into that folder to extend the bank.
- **Level-matched references:** all bundled clips — the bundled voice reference and 20 presets — are normalized to **-18 LUFS-I** with true peak below **-1.5 dBTP** (linear gain, plus a light lookahead limiter only where peaks need headroom). Custom clips are used as supplied.
- **Custom reference clip:** choose **Custom reference clip…**, browse to a clean 3–30 s recording (file picker accepts WAV, MP3, FLAC, M4A, OGG), and optionally enter its exact transcript. A matching transcript improves cloning fidelity; presets work without one.
- **Clear voices:** button beside **Preview voice** (enabled with Realtime clone). It live-clears live voice profiles/references and resets diarization speaker IDs/anchors, so the next chunks rebuild from fresh speech without restarting dubbing. Use it when a wrong voice gets locked.
- **Auto-reset voices every:** checkbox + seconds spinner (1–3600 s, default 240, off by default) to the right of the diarization option, enabled with the locked-profile Realtime clone options (**1 live speaker** / **up to 8 live speakers**) (disabled in unlimited mode, with settings remembered). While dubbing it runs the same reset automatically on the chosen interval so a locked wrong voice cannot persist; changes save and apply live. Logs `realtime clone: voices reset (auto-reset every 240s) — rebuilding live profiles`.
- **Graceful reset:** checkbox directly below Auto-reset voices every, checked by default and enabled with the locked-profile Realtime clone options (**1 live speaker** / **up to 8 live speakers**) once auto-reset is on (disabled in unlimited mode, settings remembered). With diarization, an expired auto-reset waits for the tracked speaker to change before resetting, so the current speaker keeps their voice until someone else starts; manual Clear voices stays immediate. Without diarization there is no speaker-change signal, so it falls back to the timed reset.
- **Realtime clone cost:** the default unlimited mode builds and encodes a small reference per chunk; locked mode caches its reference once the ~8 seconds profile locks. Gender classification is skipped (saving roughly 5 ms/chunk), and `/tts` already receives a similarly sized reference clip for preset voices, so synthesis cost is unchanged. With **Different voice per speaker** on, polyvoice diarization adds about **0.4–0.6 s CPU per 4-second chunk** on the critical path before TTS (measured on a 12-core desktop); without diarization the unlimited mode is the lowest-latency voice mode. Memory for up to 8 locked profiles is about **4 MB**.
- **Realtime clone — unlimited vs 1–8 live speakers:**

  | | Unlimited live speakers (default) | 1 live speaker (up to 8 with diarization) |
  |---|---|---|
  | Speakers | Unlimited | Diarization off: one shared profile; on: up to 8 tracked speakers (extra speakers fold into speaker 1) |
  | Profiles | Fresh reference from each chunk's speech-active audio | Locked ~8 seconds profile; with diarization on, one per tracked speaker |
  | Voice behavior | Follows whoever is speaking in each chunk | Grows to ~8 seconds then freezes; with diarization on, voice switches to the saved tracked profile as the speaker changes |
  | Uncertain speaker | n/a | With diarization on: reuses the previous live voice without updating any profile |
  | Wrong-voice risk | No speaker IDs to misassign; follows each chunk's actual voice | Correct when tracking is right; a bad merge/split or first match can lock the wrong voice for the session |
  | Cost | Low per-chunk clone encoding; no diarization needed | Encoding cached after lock; diarization adds ~0.4–0.6 s CPU per 4-second chunk |
  | Logs | `→ live voice (7.8s)` (speech in this chunk) | `→ live voice (8.1s)` / `→ live spk N (6.2s)` |

  **Match voice to speaker gender** is ignored/disabled in both modes while realtime clone is selected (overlapping-speaker behavior is covered in the general limitations above).
- **Preview voice** synthesizes a short sample in the currently selected **Target language**. Every voice can speak every target language: Qwen3-TTS transfers timbre, not the spoken language.
- **Changing the Voice dropdown or reference clip applies on the next dub** (Stop → Start). Live speaker/gender controls below can override the per-chunk voice during a running session.

### Speaker-aware voice selection (CPU, live-toggleable)

- **Match voice to speaker gender:** classifies each chunk with a tiny 40-MFCC ONNX classifier and selects an appropriate male/female preset-bank voice, keeping your chosen voice when its gender already fits. Low-confidence classifications do not force a change.
- **Different voice per speaker (diarization):** `polyvoice` tracks speakers across the session and assigns a persistent bank voice to each speaker, choosing a gender-compatible voice on first detection when confident. It labels anonymous speakers within the session (`speaker 2 detected … → voice …`, `→ spk 2`); it does not identify real people. Selecting **Realtime clone (up to 8 live speakers)** automatically enables diarization and gives each tracked speaker their own ~8 seconds locked profile (up to 8; beyond 8, extra speakers fold into speaker 1 (`sid 0`)); unchecking diarization switches to **Realtime clone (1 live speaker)** with one shared profile; no gender classification is run. Diarization is disabled with **Realtime clone (unlimited live speakers)** (the saved setting returns when you switch back). Requires Python 3.12 and the polyvoice models.

> **Known limitation — speaker voices can wobble:** neither gender matching nor diarization is flawless yet. Both make decisions from short, independently processed chunks rather than a continuous speaker stream, so quiet speech, overlapping voices, background music, unusual pitch, or very brief utterances can confuse them. Gender matching may occasionally pick the wrong bank voice for a chunk, and diarization may briefly split one person into multiple anonymous speakers or reassign a voice — which can look like the voice switching sporadically in the middle of a stream. Treat both modes as best-effort enhancements rather than guarantees, and turn them off when you want one consistent voice. Improving speaker-tracking stability and moving to stronger models over time is ongoing work.

### Keep background music/noise (voices removed)

Available when **Keep background music/noise** is on and capture is in **App mode**. Choose the backend in **Setup / Models → Background voice remover**: **HarmoChrono (default)** or **Demucs**. The checkbox label and its `(i)` card update to the selected backend (both remove voices, including sung vocals/lyrics).

- **HarmoChrono (default):** near-real-time 48 kHz stereo splitter (`sep_base_48k`, 10 ms hops, calibrated ~53 ms lag, continuous aligned Stem Bus v2, ~4–5 ms GPU/hop). Stage 3 scene routing: `speech_only`/phone plays the accompaniment stem under the dub with a held duck; `speech_over_music` plays the original aligned stereo bed deeply hold-ducked under the dub; `music_performance` plays original music alone with spoken TTS suppressed. Demucs is paused/not loaded. Prefers GPU FP16 + CUDA Graph (via the app-local onnxruntime overlay), CPU INT8 fallback. Weights CC-BY-NC-SA-4.0 (non-commercial, optional/local testing); **Install/Delete** in Setup / Models. Live listening feedback: sounds near-real-time and much more natural than the older Demucs bed.
- **Demucs:** uses the **HT-Demucs FT vocals specialist ONNX** model to estimate vocals and computes an instrumental/residual bed (`mix − vocals`) so music, room tone, and ambience remain under the translated speech. **It removes all vocals, including sung vocals/lyrics in songs** — only instrumental music/noise remains under the dub.
- Runs **on CPU by default** (8 ONNX threads) with streaming overlap-add (7.8 s analysis windows, 5.85 s hops). Expect the first bed segment after roughly **9–15 s** (longer on first model load), then a continuous stream.
- **Bg** controls bed playback volume live; **Vol** controls dub volume independently. Both are 0–100%.
- **Memory use:** CPU mode (default, 8 threads) uses no GPU VRAM but needs roughly **5 GB of system RAM** for the Demucs session (measured ~4.9 GiB working set, up to ~9.3 GiB private commit after the first window), so low-RAM machines (e.g. 8 GB total) may not be able to run background separation. GPU mode uses ~**8.4 GB VRAM** instead of that system RAM (plus onnxruntime-gpu).
- **Optional GPU mode:** tick **Use GPU** on the **Background voice remover** row in **Setup / Models** (saved as `"keep_background_device": "cuda"`; applies live on the next bed restart). OpenDub then automatically downloads and installs `onnxruntime-gpu` (~250–300 MB download / **~230 MiB installed**) into an app-local overlay `.venv\Lib\site-packages\opendub_ort_gpu` — CPU `onnxruntime` in the venv/base is never modified. If CUDA 13/cuDNN 9 DLLs are missing on a fresh machine, it also fetches NVIDIA runtime wheel packages (`nvidia-cudnn-cu13` first, then CUDA 13 runtime/cuBLAS/cuFFT/cuRAND/NVRTC; measured **~1.2 GiB** for `nvidia-cudnn-cu13` on a clean Windows venv, plus up to ~1 GiB more for CUDA 13 runtime wheels if no CUDA 13 runtime is on PATH) into the same overlay. After installing, click **Remove GPU runtime** on that row to delete the overlay and return to CPU (refused while dubbing). If background separation is already running on CPU in the current session, restart OpenDub first. GPU mode needs about **8 GB of free VRAM** (measured ~8.1 GiB peak and ~0.12 s per 7.8 s window for Demucs GPU vs ~1.4 s CPU on RTX 3080 Ti; not feasible alongside large-v3 + 30B on a 12 GB card) and falls back to CPU when unavailable.
- Separation is source-dependent: heavy reverb, overlapping vocals, or speech-like sound effects can leave artifacts. Toggle it off live if a stream sounds better without it.

### Playback speed

- **Speed** (below **Bg** in the controls bar; shows derived percentage like `107.5%` for `1.075×`): dubbed voice playback speed, **1.000–2.000×** in **0.025** steps, default **1.000×**. The label/percentage column is aligned with Vol/Bg so Speed **(i)** sits under Bg **(i)**.
- Uses pitch-preserving time-stretch (WSOLA): tempo changes while pitch and timbre stay unchanged; **1.000×** passes audio through untouched.
- Applies live from the next dubbed chunk (saved as `playback_speed`) and is included in recorded output; background bed stays at normal speed.

## Settings reference

### What applies live vs. on the next dub

**Applies live while dubbing (no Whisper reload or capture restart):**

- Capture mode, App to capture, Loopback device, Microphone, and Mute mic while dub plays (re-targets capture in place; the guard applies immediately)
- Target language and **Hy-MT3 for English** (reuse the loaded Whisper model; start/stop Hy-MT3 as needed)
- Lock (when Source language is Auto)
- VAD floor (applies live from the next block)
- Max chunk (applies live from the next cut; current speech may be cut at the new limit)
- Silence gap (applies live from the next block; shorter gap can end current speech immediately)
- Overlap checkbox and seconds (applies live from the next boundary; changing clears the pending overlap tail)
- Vol, Bg, Speed (next chunk), Keep background music/noise, Match voice to speaker gender, Different voice per speaker, Collapse repeated text

**Applies to the next dub (Stop → Start):**

- Voice dropdown, custom clip/transcript, Whisper model size, explicit Source language

### Mouse and keyboard controls

- **Click any slider once** (VAD floor, Vol, Bg) to select it, then use **Left/Down** to decrease and **Right/Up** to increase by its smallest step: VAD floor **0.001** (Shift: **0.005**), Vol/Bg **1%** (Shift: **5%**).
- **Clicking empty interior background** (frames/labels, not controls or the log text) closes an open dropdown, clears focus and selection from comboboxes/text fields/number spinboxes, and removes log text selection. Clicking inside the log still lets you select/copy text.

### Engine controls

| Control | Default | How it works |
|---|---|---|
| **Whisper** | `large-v3` | `large-v3` (best quality), `medium` (balanced), or `small` (fastest, CPU-friendly). OpenDub tries CUDA `float16` first and falls back to CPU `int8` if CUDA initialization fails. Changing size applies on the next dub. |
| **Source language** | `Auto` | Auto uses Whisper's full 100-language capability; the dropdown also lists 34 explicit language presets. Picking an explicit language avoids per-chunk detection and passes that language directly to Whisper. |
| **Lock** | Off on NVIDIA GPU; On for CPU (Auto only) | **On:** once Auto gets a confident detection (`p ≥ 0.80`, chunk ≥ 1.5 s), it keeps that language for the session and skips further language-detection passes. **Off:** runs `detect_language` before every chunk and switches only on strong evidence (`p ≥ 0.95` and ≥ 2.5 s) or two consecutive agreeing chunks (`p ≥ 0.90` and ≥ 2.0 s). Switching is only possible at chunk boundaries. Logs only the first detection and actual language switches — same-language re-detection runs silently every chunk. Disabled when Source is an explicit language. |
| **Target language** | `Auto` | Auto resolves to the PC's UI language when it is one of the 10 targets, otherwise English. All targets default to Whisper transcribe → Hy-MT3-1.8B → Qwen3-TTS; English direct `translate` is the optional faster/lower-VRAM fallback (uncheck **Hy-MT3 for English**). |
| **Hy-MT3 for English** | On | English uses transcribe → Hy-MT3 → Qwen3-TTS (source-preserving). Uncheck for direct Whisper `translate` (no Hy-MT3 server; lower latency/VRAM, but moderately less accurate; only recommended on low-VRAM/RAM setups). Switches live when Hy-MT3 is running/available. Located in the bottom Engine options row, leftmost beneath Target language; the Target-language hint stays on one line and wraps only when the window is narrow. |
| **Bypass on target language** | Off | Checkbox. Off keeps the translation routes unchanged (always Hy-MT3). On, when the detected/fixed source language matches the target (e.g. English → English): skips Hy-MT3 and TTS, mutes the Demucs background bed, keeps the silent sink active (other audio stays muted), and plays only the selected app's 48 kHz stereo passthrough. The accepted Whisper transcript is logged automatically (`bypass transcript \| …`) since Whisper already transcribes for language detection — no extra ASR pass and no TTS/voice clone. Normal dubbing resumes automatically when a new source language is detected. Applies live and keeps the translator server lifecycle unchanged. |
| **Pass through music** | Off | Experimental opt-in FireRedVAD AED pre-gate (CPU; App mode; `models/fireredvad_aed.onnx` + `models/firered_cmvn.ark`, downloadable/deletable in **Setup / Models** as **FireRedVAD music/speech detector**). Every 0.25 s it scores the last 1.5 s of captured 16 kHz audio. **Music** (music frames ≥60%, speech ≤3%; five consecutive windows, ~1.25 s sustained) adds the selected app's original 48 kHz stereo audio as a layer under the **continuous dub** (the dub never mutes or stops; Demucs bed is muted while the original music layer is active). The layered original-music volume follows the **Bg** slider live (same-language bypass still plays full original programme). While dubbed audio is playing over the music layer, the layer automatically ducks to **25%** of its current ramp/Bg gain (0.2 s attack, 0.6 s release when the dub stops); Ramp up music stages continue independently underneath and the duck simply multiplies their gain. Once engaged, it stays on through singing/vocals, isolated speech-head spikes inside music, and brief music gaps/silence (no timeout exit). When music is below 50% and six consecutive speech windows (~1.5 s sustained speech) appear, the original-music layer exits while dubbing continues, so brief false speech dips don't flap it. In App mode the selected-app passthrough stream stays pre-warmed (continuously draining while idle) so enabling/disabling the layer does not open devices at the transition; layer transitions use a **1.5 s exponential gain ramp/crossfade from the start** (floor −80 dB), while live **Bg** changes apply immediately. On leaving music mode, the original layer is held briefly while stale delayed Demucs bed segments from before the handoff are discarded/trimmed by capture timestamp (independent of hardware/model lag); once fresh bed audio starts, the original layer fades out over **1.5 s** while the bed fades in over **1.5 s** (max hold 7.5 s; re-entering music cancels the handoff with no gap). Applies live; servers stay loaded. |
| **Ramp up music** | Off | Optional companion to Pass through music **on the Demucs backend** (disabled/greyed when HarmoChrono is selected — the continuous near-real-time HarmoChrono bed uses direct fades and repeated ramp holds caused volume dips on gate re-entry; applies on the next music entry; does not touch the continuous dub). Requires **Pass through music**: when that is off, Ramp up music (plus Start % and Hold) is disabled/greyed; the saved ramp preference is restored when Pass through music is turned back on. On each music entry: an ~80 ms exponential fade-in to **Start % of the live Bg level** (Start % 0–100%, default **10%**; e.g. Bg 40% + Start 10% → hold at **4%** output), hold there for **Hold (s)** (default **15 s**, 0–120 s), then a curved/exponential ramp over the **Ramp (s)** duration (default **2 s**, **0.1–8 s**) to **100% of the current Bg volume** (Bg 40% → ramps to 40%; Bg 10% + Start 5% → 0.5% hold → 10%; Start 100% = steady Bg). Bg changes track live; start level is capped at current Bg; leaving music mode uses the 1.5 s exponential fade-out/handoff crossfade. |
| **VAD floor** | `0.003` (UI 0.001–0.03) | Minimum RMS voice-activity threshold. Lower catches quieter speech; higher rejects more music and background noise. Changes apply **live** from the next 20 ms block without restarting the dub. The threshold automatically rises with louder recent speech, so there is no separate "Auto" mode. |
| **Max chunk (s)** | `9` (UI 2–15) | Maximum length before a chunk is flushed even without silence. Larger gives fuller context but higher worst-case latency; smaller gives quicker turns but more fragmented sentences. Changes apply **live** from the next cut without restarting the dub; Ramp up limits are recomputed for the new value. **Ramp up** (checkbox beside Max chunk, on by default) adapts a fresh-start max-cut ramp to Max chunk and Silence gap: starts around **30% of Max chunk** (respecting silence/merge floors), grows by **×1.5** for at most 3 short chunks, then uses Max chunk; **12 s and 15 s add one extra ~80% step** for a smoother approach — e.g. 9 s / 2 s gives **2.7 → 4.1 → 6.1 → 9.0 s**, 12 s gives **3.6 → 5.4 → 8.1 → 9.6 → 12.0 s**, and 15 s gives **4.0 → 6.0 → 9.0 → 12.0 → 15.0 s** (logged `chunk 2.7s (ramp 1/4)` …). **Post Silence** (checkbox beside Ramp up, on by default; requires Ramp up) controls restarting the ramp after **≥5 s without detected speech** (silence or music-only period) or after a chunk is skipped as no-speech, so speech resuming after music/silence starts with short fresh chunks; turn it off to keep the current chunk limit across music/no-speech gaps (applies live). The ramp also restarts after **Clear voices** and auto-resets. Max-cut chunks carry the last **Overlap (s)** of audio (checkbox + spinbox beside Silence gap: checked by default; **0.1–0.85 s**, default **0.3 s**, applies **live from the next boundary**; unchecking disables overlap and the spinner) into the next chunk so words split at the boundary can complete; repeated boundary words are stripped from the next transcript before translation (`overlap: removed repeated boundary text`). Pause-ended chunks are unchanged. |
| **Silence gap (s)** | `2.0` (UI 0.2–2.0) | Quiet duration that ends a speech chunk. Smaller values respond sooner after a pause but split clauses more often; 2.0 s favors coherent phrases. Changes apply **live** from the next 20 ms block without restarting the dub (a shorter value can end the current speech immediately). Older saved defaults of 0.5 s or 0.6 s migrate to 2.0 s on load; custom values are preserved. |
| **Collapse repeated text** | On | Collapses Whisper loop hallucinations (e.g. `X. X. X.` → `X.`, periodic sentence patterns, and repeated word runs; a single repeated word needs ≥ 4 repetitions so emphasis like “no no” survives). |
| **Warm up Whisper** | On | While the TTS (and translator) servers start, loads Whisper and runs a short dummy transcription in parallel, hiding model load and cold first-inference cost behind server startup. Off loads Whisper only after the servers are ready. Applies on the next Start. |
| **Reset to defaults** | — | Bottom-right button in the Engine panel, with a Yes/No confirmation: resets all settings to the installation defaults (`DEFAULTS`) while keeping update wiring (`update_repo`/`update_target`/`update_manifest_url`) and window geometry. Models and custom reference files are not deleted; the running dub keeps its current engine settings until stopped/started. |

Whisper transcription uses base-audio VAD prechecking (<1.0 s speech skipped; B8/B4), VAD filtering (`vad_filter=True`), and per-model confidence profiles (B4–B8): reject segments when `avg_logprob <= logprob_floor` (`small` -1.65, `medium` -1.40, `large-v3` -1.35) or (`no_speech_prob >= 0.90` and `avg_logprob <= logprob_cut`: `-0.9` small, `-1.0` medium/large-v3); no-speech-gate retries require duration-scaled text evidence and use the same VAD/confidence checks. B5's duplicate guard requires fuzzy similarity for modest extensions of a recent sentence; B6's repetition filter handles short-block loops, preserves natural 4–5-word double phrasing, and discards degenerate loops; B7 remembers skipped duplicate texts for 15 minutes to catch orphan outro repeats; B8 skips whole-string source labels (music/credit/subscribe CTA) before translation, but if FireRedVAD recently reports strong speech (≥30%) it vetoes the label skip and retries Whisper once without VAD filtering to recover clipped speech. This reduces music/noise hallucinations without phrase lists.

### Output recording

- **Bypass** checkbox (between the Start/Stop status row and the recording menu, with an **(i)** card): App mode only. While checked, you hear the selected app's original audio directly at **Vol %** — no dubbing, translation, TTS, Demucs bed, music gate, or other effects in the output. Whisper/Hy-MT3/TTS/Demucs stay loaded and **dubbing continues in the background while muted** — chunks produced during Bypass are not dropped. The current dub is **muted in place** (keeps its cue position, timers/timeline continue) and resumes where it would have been when unchecked; queued dub audio is kept, not dropped. Unchecking resumes normal dubbing live. Greyed/disabled in loopback/microphone modes.
- **Recording drop menu** (below the Bypass checkbox, with an **(i)** card): **Record off**, **Record output**, or **What you Hear**.
  - **Record output:** records only the dubbed playback voice (mono 48 kHz 16-bit WAV, after **Vol**) to `recordings/OpenDub-output-YYYYMMDD-HHMMSS.wav`. The recording timeline is continuous realtime (silence gaps included); the background music/noise bed and original-music pass-through layer are not included.
  - **What you Hear:** records the final mixed output of the selected playback device — pre-dub source, dub voice, original-music pass-through layer, HarmoChrono accompaniment bed / Demucs bed, and **Bypass** toggles — exactly as heard, via Windows WASAPI loopback (mono 48 kHz 16-bit WAV, same `OpenDub-output-YYYYMMDD-HHMMSS` name and JSON/SRT/VTT sidecars). Recording starts **immediately when Start is clicked**, so the pre-dub source stream and its balance are captured before servers finish loading; the same recording/timeline continues seamlessly into dubbing. 15 s pre-roll is included only when available from the current session (continuous dub pre-roll is preserved for **Record output**).
- Choosing a recording mode while dubbing starts/stops recording immediately; stopping dubbing or switching off finalizes the file and logs its path.
- Sidecars share the recording name: `.json` (settings metadata + cue timestamps), `.srt`, and `.vtt` with chunk-level transcript timing aligned to the WAV timeline.
- The mode persists via `record_mode` (`"off"` / `"output"` / `"hear"`, default `"off"`; legacy `record_output` bool remains supported and migrates to `"output"`). Playback speed is applied to recorded audio (the `.json` metadata includes `playback_speed` and `record_mode`).

### Window, theme, and server options

- **UI selector (title bar):** switches among 11 languages immediately, preserving the log and any running dub. Target-language names in the dropdown are localized too.
- **Dark mode:** switches the full Tk palette, including **(i)** info cards and buttons. Click an **(i)** to open its card; click the same **(i)**, click anywhere else, press **Esc**, or move/resize the window to close it.
- **auto-start server:** starts the local Qwen3-TTS server automatically at launch once runtime/model files are present and keeps it healthy in the background. You can also use **Start TTS server** manually. While the server is loading or running, the same button reads **Stop TTS Server**; clicking it cancels startup or stops the server and suppresses watchdog auto-restarts until you press **Start TTS server** again or re-enable **auto-start server**.
- **Window and instance behavior:** frameless custom title bar (drag header, double-click to maximize), bottom-right resize grip, position/size memory, and screen-safe sizing: the default window (up to 820×930, minimum 780×620) opens centered inside the monitor’s usable work area, and saved geometry is clamped above the taskbar so the footer and resize grip stay reachable on 1080p screens at 100–150% scaling. Atomic config writes and a single-instance lock per app folder; starting a second instance warns and asks before continuing.

## Performance and hardware

### What source-language detection costs

faster-whisper's language detector **is Whisper**: it runs the audio encoder on a 30 s-padded window and reads language-token probabilities. In locked mode, subsequent chunks pass an explicit language to `transcribe` and avoid detection. With **Lock off**, OpenDub calls `detect_language` and then transcribes, paying an extra encoder pass per chunk.

Measured warm on an **RTX 3080 Ti 12 GB**, `large-v3` CUDA `float16`, 2.2–9 s real chunks:

- **Locked:** ~0.23–0.70 s Whisper step per chunk.
- **Unlocked Auto:** ~0.32–0.84 s per chunk — **~0.06–0.15 s (about 0.1 s) extra encoder work per chunk** (standalone warm detection ~99–102 ms regardless of chunk length).
- **Accuracy on clean test clips:** 25/25 Arabic/English detections correct at `p ≥ 0.99`.
- **CPU cost per 5 s chunk is much higher:** `small` `int8` went from ~1.21 s to ~2.10 s (**+0.88 s**); `large-v3` went from ~5.84 s to ~10.14 s (**+4.25 s**). Keep **Lock ON** on CPU.

The slow *first* transcription after launch is model loading plus CUDA/cuDNN warm-up, not recurring detection cost. Unlocked Auto still makes only one language decision per chunk: a 4.2 s Arabic + 4.2 s English segment was detected as Arabic (`p = 0.98`) and its English half was not translated. Use locked Auto for single-language streams and expect language switching to lag or miss brief code-switching inside one chunk.

### Whisper model sizes

App inference precision is fixed to CUDA `float16` with CPU `int8` fallback. Figures below are model-weight footprints (`model.bin` / parameter count), not total process VRAM once activations, TTS, and MT models are loaded.

| Model | Parameters | `float16` / `bfloat16` weights | `int8` weights (CPU) | Character |
|---|---:|---:|---:|---|
| `large-v3` (default) | 1.55 B | 3.09 GB | ~1.6 GB | Best accuracy; heavy for CPU real-time |
| `medium` | 769 M | 1.53 GB | ~0.8 GB | Balanced for 4–6 GB GPUs |
| `small` | 244 M | 0.48 GB | ~0.25 GB | Fastest; first-run auto-pick when no NVIDIA GPU is reported and `large-v3` is not yet cached |

CTranslate2 supports `bfloat16` at the same weight size as `float16` and `float32` at roughly double (~6.2 GB for `large-v3`); there is no `bf32` mode. `float32` and `bfloat16` were **not benchmarked here** (VRAM limits on the 12 GB test GPU). An anecdotal report of ~2× `float32` throughput on an unlocked GPU is unverified and hardware-specific — treat `float16` as the tested default and benchmark on your own card if you experiment.

### Choosing settings for your machine

| Hardware situation | Whisper setting | Practical advice |
|---|---|---|
| **NVIDIA GPU ≥ 8 GB VRAM** (12 GB ideal) | `large-v3` (`float16` on CUDA) | Source **Lock** defaults off on GPU; turn it on if the stream stays in one language. All targets (including English) add Hy-MT3-1.8B (~2 GB plus KV cache/context) by default; close other GPU-heavy apps if you hit OOM. For English on tight cards, uncheck **Hy-MT3 for English** to use direct Whisper translate without Hy-MT3. Optional **30B-A3B** fits live on 12 GB via CUDA CPU experts + automatic GPU cache (~91.4% peak, ~1.4 s/chunk); optional **7B** works on 12 GB with Q8 TTS + **Whisper medium** (~93.8% VRAM measured live) and is best on 16 GB+ with `large-v3` (with `large-v3` on 12 GB it peaks ~98.7%). |
| **NVIDIA GPU 4–6 GB VRAM** | `medium`, else `small` (`float16`) | On tight cards prefer **English with Hy-MT3 for English unchecked** (direct translate, no Hy-MT3) or `small`; otherwise the default transcribe→Hy-MT3 route needs about 2 GB extra VRAM. Consider `cpu` or `vulkan` llama.cpp build only if you understand the latency trade-off; faster-whisper still prefers CUDA when it can initialize. |
| **CPU-only machine** | `small` (`int8`) | Source **Lock** defaults on for CPU; prefer **English with Hy-MT3 for English unchecked** (direct translate skips Hy-MT3 CPU overhead) or accept slower two-stage translation, and consider lowering Silence gap for more responsive but shorter segments. `large-v3` on CPU is slower than live speech. |
| **AMD GPU (untested here)** | Try `small` / `medium`, source locked | llama.cpp TTS/MT can use **Vulkan** even when Whisper falls back to CPU. Whisper GPU offload requires a ROCm-capable CTranslate2 build (`device="cuda"`); timings are unverified. |

**Keeping TTS memory bounded:** OpenDub launches `llama-server` with one parallel slot (`-np 1`) and context `-c 4096` (2048 for the CPU build), rather than llama.cpp's multi-slot default that can multiply KV-cache memory and starve Whisper.

## Privacy and local networking

- **Audio and transcripts — including live microphone input — never leave the machine** for recognition, translation, separation, or speech synthesis. Those run in local processes.
- **Network access happens only for setup and updates:** downloading model/runtime files from GitHub or Hugging Face, and checking/pulling updates if a git `origin` remote is configured.
- **Auto-update is off by default, but update *checks* still run** ~3 s after launch and every 4 hours. With Auto-update off they only report status; with Auto-update on they apply available updates. A check runs `git fetch` only when the resolved source checkout has an `origin` remote. Remove `origin` or run from a non-git folder if you want strictly local-only startup.
- **Local HTTP servers use a random per-install bearer key** stored in `tmp/api_key` (permissions `0600` on Linux), passed to `llama-server` via `--api-key`. It is *not* a cloud API key and does not incur charges.
- By default `llama-server` binds to `127.0.0.1`. On WSL with mirrored networking it binds `0.0.0.0` so cross-boundary loopback clients work (and the bearer key protects it). Do not expose ports 8081/8082 directly to an untrusted network.

## Configuration

Settings live in **`opendub-config.json`** next to `opendub.pyw` (git-ignored) and are written atomically. Set environment variable **`OPENDUB_CONFIG`** to use a different config path — useful when sharing one app folder between Windows and WSL.

Edit `opendub-config.json` by hand **only while OpenDub is closed**; a running instance writes its in-memory settings on change and exit.

| Key | Default | Meaning |
|---|---|---|
| `target_lang` | `"auto"` | `"auto"` or one of `"en"`, `"es"`, `"fr"`, `"de"`, `"it"`, `"pt"`, `"ru"`, `"ja"`, `"ko"`, `"zh"` |
| `english_via_mt` | `true` | English route: `true` = Whisper transcribe → Hy-MT3 → Qwen3-TTS (source-preserving default); `false` = direct Whisper translate fallback (faster, no Hy-MT3 server, ~2 GB less VRAM, moderately less accurate; only recommended on low-VRAM/RAM setups) |
| `mt_same_lang_bypass` | `"off"` | Same-language bypass mode: `"off"` (normal dubbing) or `"bypass"` (selected-app 48 kHz stereo passthrough; TTS/Hy-MT3 and Demucs bed muted; silent sink stays active; `bypass transcript \| …` logged automatically). Legacy booleans migrate: `true` → `"bypass"`, `false` → `"off"`. Re-evaluates when the active source language changes. |
| `raw_bypass` | `false` | **Bypass** checkbox (App mode only): selected-app original audio through passthrough at `Vol %` only, with dubbing/translation/TTS/Demucs/music-gate muted; servers stay loaded; current dub is muted in place and resumes from its position if unchecked, queued dub kept; applies live. Disabled/cleared outside App mode |
| `harmochrono_bed` | `true` | Background bed backend selected in **Setup / Models → Background voice remover**: `true` = **HarmoChrono (default)** `sep_base_48k` accompaniment bed, `false` = **Demucs**. Used by the single **Keep background music/noise** toggle; applies live. HarmoChrono weights CC-BY-NC-SA-4.0 (non-commercial), near-real-time ~53 ms algorithmic delay + normal buffering; Demucs paused when HarmoChrono selected. |
| `harmo_stem_bus_v2` | `false` | Internal Stage 2 output path (disabled by default until the v2 + live gate path passes listening tests; legacy worker is default): continuous sample-aligned HarmoChrono Stem Bus (calibrated ~53 ms lag, 0.30 s prefill, no separator reset on scene changes, aligned crossfades, underrun fade/count, no stale playback). Set `false` to force the legacy streaming worker; no UI checkbox. |
| `music_gate_early_speech_exit` | `false` | When `false` (default), once the FireRed music layer is active it stays through singing/speech spikes while `music_frac >= 0.50` and exits only on sustained speech after music drops below 50%. Set `true` for the old HarmoChrono early handoff to stem bed. |
| `music_gate_speech_exit_windows` | `10` | Consecutive FireRed speech windows (0.25 s hop, ~2.5 s at 10) with `music_frac < 0.50` required to leave the original music layer into dubbing; reduces brief music-drop hiccups. Clamped 1–40. |
| `harmo_scene_router` | `false` | Stage 3 two-axis scene routing (needs HarmoChrono + Stem Bus v2 + Pass through music + App mode): `music_performance` plays original stereo alone with spoken TTS suppressed; `speech_over_music` plays original aligned stereo under the dub held deeply ducked (16%) while speech is playing/queued with 1 s release; `speech_only`/phone plays the accompaniment stem only (no raw original). Set `false` for legacy FireRed gate behavior; no UI checkbox. |
| `music_passthrough` | `false` | Experimental live FireRedVAD AED pre-gate (App mode only): `true` keeps the dub playing continuously and layers the selected app's original 48 kHz stereo audio under it while music is active (Demucs bed muted; 0.5 s exponential gain ramp on layer start/end, Bg volume applies live). Entry requires music frames ≥60% with speech ≤3% for five consecutive windows (~1.25 s); while active, the layer ducks automatically to 25% of its ramp/Bg gain whenever dubbed speech is playing (0.2 s attack, 0.6 s release), and Ramp up music timing continues independently. Stays engaged through music/vocals and brief gaps/silence; exits when music is below 50% and six consecutive speech windows (~1.5 s) appear (no timeout or brief-dip flap). Uses `models/fireredvad_aed.onnx` and `models/firered_cmvn.ark` (download/delete in Setup / Models as FireRedVAD music/speech detector). Applies live. |
| `music_ramp_enabled` / `music_ramp_start_percent` / `music_ramp_hold_seconds` / `music_ramp_seconds` | `false` / `10` / `15.0` / `2.0` | Ramp up music option for the layered original-music passthrough: Start % is a fraction of the live Bg level (0–100%, e.g. Bg 40% × Start 10% = 4% hold; Start 100% = Bg; Bg 10% × Start 5% = 0.5% → 10%), hold for the specified seconds (0–120), then ramp over the Ramp (s) duration (0.1–8.0 s, default 2.0) to 100% of live Bg. Applies on next music entry; Bg remains live. |
| `mt_model` | `"Q8_0"` | Translator model to use: `"Q8_0"` (1.8B default, ~1.9 GB), `"Q4_K_M"` (1.8B, ~1.3 GB; near-Q8 quality, faster/less VRAM), `"7B_Q4_K_M"` (optional 7B, ~4.8 GiB; works on 12 GB with Whisper medium ~93.8% VRAM; 16 GB+ recommended with large-v3), or `"30B_A3B_Q4_K_M"` (optional 30B MoE, ~18.2 GiB; CUDA CPU experts + automatic GPU cache targeting 90–94% VRAM). Choose/download/delete from **Setup / Models… → Translator models**; applies on next Start |
| `mt_moe_cache_mib` | `null` | Optional manual GPU expert-cache size (MiB) for the 30B-A3B CUDA MoE model: `null` or `"auto"` uses automatic sizing (12 GB measured live budget; 16 GB → 4096 MiB; 24 GB → 8192 MiB; 32 GB+ → 10240 MiB, each capped by the remaining VRAM budget); a whole number sets the **exact** cache MiB (clamped 0–16384; `0` disables the GPU expert cache). When background separation uses **GPU Demucs**, its measured ~8.4 GB CUDA peak (`GPU_DEMUCS_PEAK_MIB=8394`) is added to the live reserve for auto cache/full-GPU checks and GPU Demucs is greyed/auto-fallen back to CPU if it cannot coexist (e.g. 30B on 12/16 GB). Editable in the **30B-A3B MoE GPU cache customization** section below Setup / Models when 30B is selected, or in `opendub-config.json` while closed; applies on next translator start. 12 GB is measured; 16/24/32 GB defaults are unverified safe defaults — if you tune for your GPU, please report success/failure with GPU, VRAM, cache MiB, peak VRAM and latency at [GitHub Issues](https://github.com/rugabunda/OpenDub/issues) |
| `mt_30b_full_gpu` | `false` | 30B-A3B only: offload all layers/experts to GPU when VRAM fits. Checkbox in the 30B Setup section; greyed out/disabled on cards without enough VRAM (approximately needs 30B file + ~1 GB runtime + TTS/Whisper reserve + 512 MiB headroom; ~28.4 GB total on 32 GB with Q8 TTS + large-v3). Falls back to hybrid CPU experts + GPU cache if not enough VRAM. Applies on next translator start |
| `tts_live_catchup` | `true` | Live playback catch-up: before starting a TTS cue, drop expired ready cues and, if several fresh cues are queued at once, play only the newest so old lines do not play late after skips/long English utterances. Never touches `None` stop sentinels; currently playing cue is not interrupted. Set `false` for strict FIFO playback. |
| `tts_live_catchup_max_age_s` | `20.0` | Max age in seconds since TTS generation before a waiting cue is treated as expired and skipped (clamped 3–120 s). |
| `tts_level_match` | `true` | Match generated dub active RMS to the captured source chunk's active RMS (20 ms frames above 25% of loudest frame, gain clamped 0.005–4× and peak-limited). Prevents TTS from sitting 20–30 dB above a quiet default stream; Vol/Bg remain relative trims. Set `false` to disable. |
| `speech_guided_vad` | `true` | Use FireRedVAD speech probabilities to guide App-mode chunk boundaries (original PCM still goes to Whisper): lowers the amplitude floor to ~0.0005 only while FireRed confirms speech, retains pre-roll for quiet onsets, and keeps exact segment speech/singing/music metrics. Falls back to the legacy amplitude threshold when FireRed is unavailable. |
| `incident_bundles` | `true` | Auto-save rate-limited evidence bundles to `recordings/incidents/<timestamp>-<reason>/` (`source_stereo.wav`, `source_mono16k.wav`, `events.jsonl`, `metadata.json`) on speech-without-chunks, raw-layer-without-music, or unexpected raw-layer/dub overlap. `incident_ring_seconds` (60), `incident_min_interval_s` (180), `incident_keep` (10). |
| `tts_quant` | `"Q8_0"` | Qwen3-TTS quant: `"Q8_0"` (default ~1.72 GB), `"IQ4_XS"` (~886 MiB low-VRAM pick; not recommended on Blackwell sm_120), `"Q4_K_M"` (~988 MiB safe fallback). Choose/download/delete in Setup / Models; applies on next Start |
| `lang` / `lang_lock` | `"AUTO"` / `false` on NVIDIA GPU, `true` on CPU | Source language code (uppercase, e.g. `"AR"`, `"EN"`) or Auto; whether Auto locks after first detection (saved choice is preserved) |
| `model` | `"large-v3"` | `"large-v3"`, `"medium"`, or `"small"` |
| `capture_mode` / `mic_device` / `mic_bleed_guard` | `"app"` / `""` / `false` | Capture source (`"app"`, `"loopback"`, `"mic"`), selected input device for Microphone mode, and pause mic capture while the dub plays |
| `threshold` / `silence` / `maxseg` | `0.003` / `2.0` / `9.0` | VAD floor (live next block), silence gap (s; live next block), and maximum chunk length (s; live next cut) |
| `use_overlap` | `true` | Enable max-cut boundary overlap (checkbox left of the Overlap (s) spinbox; live from next boundary; unchecking disables the spinner) |
| `chunk_overlap` | `0.3` | Max-cut boundary overlap in seconds (0.1–0.85; spinbox beside Silence gap; live from next boundary) |
| `ramp_up` | `true` | Fresh-start max-cut ramp adapted to `maxseg` + `silence` (e.g. 2.7 → 4.1 → 6.1 → 9.0 s); footer/engine checkbox applies on next dub |
| `ramp_up_after_music` | `true` | Requires `ramp_up`: restart chunk ramp after ≥5 s without detected speech or a no-speech/music skip; applies live |
| `warmup_whisper` | `true` | Preload and warm Whisper in parallel with TTS/translator server startup; checkbox in Engine panel applies next Start |
| `volume` / `background_volume` | `100` / `100` | Dub and background-bed playback volume (0–100); **Bg** also controls the original-music layer while FireRed music passthrough is active (live; same-language bypass plays full original programme) |
| `playback_speed` | `1.0` | Dubbed voice playback speed (1.000–2.000×, 0.025 steps; pitch-preserving WSOLA; applies next chunk and to recorded output) |
| `voice_label`, `ref_path`, `ref_text` | `Realtime clone (unlimited live speakers)` / empty | Selected voice label (`Realtime clone (unlimited live speakers)`, `Realtime clone (up to 8 live speakers)`, `Realtime clone (1 live speaker)` while diarization is off, `Bundled voice (reference clip)`, a preset, or custom), custom reference file, and optional custom transcript |
| `gender_match` / `speaker_voices` | `false` / `false` | Per-chunk gender voice matching / session speaker voice assignment |
| `collapse_repeats` | `true` | Whisper repetition-loop guard |
| `keep_background` / `keep_background_device` | `false` / `"cpu"` | Music/noise bed in App mode; device `"cuda"` opts into GPU separation (also toggle **Use GPU** in Setup / Models; requires onnxruntime-gpu, ~8 GB free VRAM, CPU fallback) |
| `verbose_log` | `false` | **Verbose** footer checkbox: controls whether stored diagnostics (such as sub-threshold Auto language-change candidates, `auto language candidate: …`; music-gate `music gate window: speech … / music …` score lines; `music gate duck: on/off` transitions) are shown in the visible log. Diagnostics are always recorded in the session buffer / **Log to file** even when hidden; enabling Verbose reveals older events too. No separate debug toggle is needed |
| `ui_lang` / `dark` | `"auto"` / `true` | UI code (`"en"`, `"es"`, `"fr"`, `"de"`, `"it"`, `"pt"`, `"ru"`, `"ja"`, `"ko"`, `"zh"`, `"ar"`, or `"auto"`) and dark theme |
| `auto_server` | `true` | Auto-start and watch the local TTS server |
| `auto_update` | `false` | Automatically install updates found by the periodic checker |
| `log_to_file` | `false` | Write the session log to `logs/OpenDub-v<version>-YYYYMMDD-HHMMSS.log` (latest 30 kept); footer **Log to file** toggle saves the current session when turned on |
| `record_mode` / `record_output` | `"off"` / `false` | Recording drop menu: `"off"`, `"output"` (dub voice only; mono WAV + 15 s pre-roll + `.json`/`.srt`/`.vtt`), or `"hear"` (**What you Hear**: final mixed output of the selected playback device via Windows WASAPI loopback, including pre-dub source, music pass-through, HarmoChrono/Demucs bed, Bypass toggles, and dub; starts as soon as Start is clicked and continues seamlessly into dubbing). `record_output` is the legacy bool (`record_mode != "off"`; `true` migrates to `"output"`) |
| `update_repo` / `update_target` | `""` / `""` | Optional explicit source git checkout and installed folder for git/sync updates |
| `update_manifest_url` | `""` | Portable-install release manifest URL override (default: GitHub `latest.json`; non-portable installs use git updates instead) |

Useful environment overrides:

| Variable | Purpose |
|---|---|
| `OPENDUB_CONFIG` | Alternate `opendub-config.json` path |
| `OPENDUB_PYTHONW` | Explicit Python executable for the Windows launchers (tested after `.venv`) |
| `OPENDUB_LLAMA_DIR` | Additional/preferred folder containing `llama-server` |
| `OPENDUB_TTS_PORT` / `OPENDUB_MT_PORT` | Override local TTS (default 8081) and translator (default TTS port + 1) ports |
| `OPENDUB_LLAMA_BUILD` | Force llama.cpp build family (`cuda-13.5`, `cuda-12.4`, `vulkan`, `cpu`) for selection/download parameters |
| `HF_HOME` | Hugging Face cache directory (WSL auto-detects the Windows user cache when possible) |
| `OPENDUB_INSTALL_DIR` | Default target folder for `scripts/sync_installed.py` and update target resolution |
| `OPENDUB_UPDATE_REPO` | Alternate source git checkout for update checks |
| `OPENDUB_UPDATE_MANIFEST` | Alternate portable release manifest URL (`latest.json`) |
| `OPENDUB_PULSE_ROOT` | Linux root containing user-extracted `usr/bin/pactl`, `pacat`, `parec` and libraries |

## Updating and syncing an installed copy

OpenDub can run **directly from a git checkout** (common for development) or from a **plain installed folder** that holds models, config, and outputs while code comes from a separate git checkout (useful so git operations never touch gigabytes of local models).

### 1. Sync files from a source checkout to an installed folder

`scripts/sync_installed.py` copies only git-tracked or non-ignored app files (falling back to known app paths if git is unavailable) and skips unchanged files. It uses atomic file replacement and **never copies or deletes your models, runtimes, outputs, temp files, or local config**. It is additive — files removed from the source are not deleted from the target.

The target folder must already be an OpenDub folder (it must contain `opendub.pyw`); source and target must not be the same or nested inside one another.

```bash
# Preview first (recommended)
python scripts/sync_installed.py /path/to/installed --dry-run

# Sync to an explicit installed folder
python scripts/sync_installed.py /path/to/installed
```

If you omit `target`, the script uses `OPENDUB_INSTALL_DIR`; if neither is provided it exits with an error. Logs go to `tmp/sync-installed.log` in the source checkout. A successful sync writes **`.opendub-build.json`** into the target with `source_repo`, short commit, branch, tracked-dirty flag, and timestamp so the installed copy can find its source checkout later.

> A local, git-ignored convenience launcher (for example `Sync-Installed.vbs`) can run `scripts/sync_installed.py` with an explicit target. The repo ships no machine-specific paths; pass the target or set `OPENDUB_INSTALL_DIR`.

### 2. In-app update controls (bottom footer)

The footer shows status, **Check for updates** / **Install update**, **Changelog**, **Auto-update**, **Log to file**, and **(i)** cards. A **Clear** button under the log box clears the visible log window and in-memory session buffer (an open log file keeps prior lines). The updater chooses one of two paths automatically. **Changelog** opens the release notes from the manifest (`notes_url`), or for git sources a GitHub compare/releases page derived from `origin` (falling back to the upstream releases page). **Log to file** (off by default on fresh installs) writes the session log plus startup/build info to `logs/OpenDub-v<version>-YYYYMMDD-HHMMSS.log` in the app folder, keeps the latest 30 logs, and flushes the current session log when enabled mid-session; no audio or API keys are written. The app version and a clickable **GitHub ↗** link to the repository are shown at the right of the footer.

**Automatic checks:** ~3 s after launch and every 4 hours. With **Auto-update off** (default) they only check; with **Auto-update on** they run the install path automatically. Turning Auto-update on also triggers an immediate update pass. **Restart required:** Python code is loaded at process start. After an update applies, OpenDub asks **Restart Now?** (Yes / No); **No** leaves a **Restart now** footer button so you can restart later. Yes closes cleanly (stopping dubbing/servers) and relaunches through the launcher, picking up any new runtime.

#### Path A — source git checkout / synced install

Used when a git source checkout is found.

- **Source checkout resolution:** `update_repo` in config → `OPENDUB_UPDATE_REPO` → the app's own folder if it is a git checkout → `source_repo` from `.opendub-build.json`.
- **Target resolution:** `update_target` / `OPENDUB_INSTALL_DIR` (when it points at a valid separate install) → the running folder when the app runs from a plain install (not its source checkout) → otherwise no target (a source checkout updates itself; set `update_target` or `OPENDUB_INSTALL_DIR` to also sync to a separate install).
- **What a check does:** dry-runs a file sync to count local source files that differ from the installed copy; if the source checkout has an `origin` remote and an attached branch, runs `git fetch --quiet --no-tags origin <branch>` and counts commits behind/ahead. Without an `origin` remote it checks local file differences only. Changes limited to docs, notes, and dev-only helper scripts (`.gitignore`, `README.md`, `docs/`, test/helper scripts) are synced with an app update but do not trigger **Update available** by themselves.
- **What Install does:** if behind on `origin/<branch>`, runs `git pull --ff-only --no-edit` **only if tracked source files are clean and HEAD is not detached**; then syncs changed app files into the target folder (if resolved), leaving models, runtimes, and config untouched. Source updates are incremental git deltas, so they are smaller/faster than the portable archive path.
- Any local edits to tracked app files in the installed target can be overwritten by a sync — make code changes in the source checkout instead.

#### Path B — portable installs (Windows portable ZIP and future portable builds)

Used when no git source checkout is found and the folder has a `runtime/` folder. Portable installs check the published release manifest (`latest.json`) instead of git.

- **Manifest URL resolution:** `update_manifest_url` config → `OPENDUB_UPDATE_MANIFEST` → `https://github.com/rugabunda/OpenDub/releases/latest/download/latest.json`.
- **Manifest (`schema: 1`, `channel: "stable"`):** non-stable manifests are rejected. Example:

  ```json
  {
    "schema": 1,
    "channel": "stable",
    "published_at": "2026-12-26T00:00:00Z",
    "app": {
      "version": "0.1.2",
      "archive_url": "https://github.com/rugabunda/OpenDub/releases/download/v0.1.2/OpenDub-0.1.2-patch-only.zip",
      "sha256": "<64 hex>",
      "size": 123456,
      "notes_url": "https://github.com/rugabunda/OpenDub/releases/tag/v0.1.2",
      "requirements_sha256": "<64 hex: sha256 of requirements.txt>"
    },
    "assets": {
      "digest": "<64 hex: assets/ tree digest>",
      "archive_url": "https://github.com/rugabunda/OpenDub/releases/download/v0.1.2/OpenDub-0.1.2-assets-only.zip",
      "sha256": "<64 hex>",
      "size": 8123456
    },
    "runtime": {
      "id": "cpython-3.12.16-win64",
      "python": "3.12.16",
      "platform": "win64",
      "archive_url": "https://github.com/rugabunda/OpenDub/releases/download/v0.1.2/OpenDub-0.1.2-runtime-only.zip",
      "sha256": "<64 hex>",
      "size": 209484071,
      "requirements_sha256": "<64 hex: must match app.requirements_sha256>"
    }
  }
  ```

- **What a check does:** reads `VERSION`, fetches and validates the manifest, compares app versions, compares the manifest runtime `id` with the active runtime (`runtime/active.txt`) when the `platform` matches (`win64`), verifies the active runtime's `runtime.json` requirements hash when present, and compares the `assets/` tree digest with the optional manifest `assets.digest`. It reports app, assets, and runtime updates separately. Version ordering follows SemVer (`+build` ignored; dotted numeric prereleases compared numerically); non-stable manifests and app/runtime requirements mismatches are rejected.
- **What Install does:**
  - downloads archives to `tmp/updates/` via resumable `.part` files (valid leftover `.part` promoted without network; HTTP 416 restarts a clean download), verifies **SHA-256 and size**, and only then writes anything;
  - stages the patch-only archive (`OpenDub-<version>-patch-only.zip`), rejects unsafe paths (zip-slip/symlinks) and reserved paths (`runtime/`, `models/`, `llama-cpp*`, `outputs/`, `_clips/`, `tmp/`, `.git`, `.venv`, config, sync marker), then atomically copies changed app files with `VERSION` last;
  - optionally downloads/stages an assets-only archive (`OpenDub-<version>-assets-only.zip`) only when its digest differs (so static voice clips/demo media are not re-downloaded on code-only updates; omitted when unchanged); patch-only archives built for split updates exclude `assets/`;
  - installs a changed runtime into **`runtime/runtimes/<runtime-id>/python/`** (never over the running runtime; archive must contain `runtime.json` with matching `id`/`requirements_sha256` and `python/`), writes `runtime/active.txt`, keeps the old runtime as `runtime/previous.txt` for fallback, and prunes older runtime directories;
  - never modifies models, llama.cpp runtimes, `opendub-config.json`, outputs, or user files. App updates are additive (files removed from newer releases stay harmlessly until manually cleaned).
  - if a copy fails midway, the result reports the partial application and the footer prompts a restart + retry; check-only network failures keep the last status while logging the error.
- **Launcher resolution:** `runtime/active.txt` → `runtime/previous.txt` → legacy `runtime/python/` → `.venv` → environment/system Python. A new runtime is used on the next launch through the normal launcher.
- **First migration:** `v0.1.1` portable ZIP predates the manifest updater and cannot read it — one manual replacement with a new portable ZIP is required. From that build onward, updates are in-app (a full manual ZIP stays available for offline installs).
- **Release assets:** the only manual download is `OpenDub-<version>-win64-portable.zip`. Updater payloads are named for what they are: `OpenDub-<version>-patch-only.zip` (code files at archive root without `assets/`), optional `OpenDub-<version>-assets-only.zip` (top-level `assets/`), optional `OpenDub-<version>-runtime-only.zip` (`runtime.json` + top-level `python/`), plus `latest.json` and `SHA256SUMS.txt`. Split a full `git archive` and build the manifest (the builder preflight-validates archive contents, paths, `VERSION`, requirements hashes, and `runtime.json`):

  ```bash
  git archive --format=zip -o outputs/OpenDub-full.zip v0.1.2
  python scripts/release_manifest.py --split-archive outputs/OpenDub-full.zip \
    --app-out outputs/OpenDub-0.1.2-patch-only.zip --assets-out outputs/OpenDub-0.1.2-assets-only.zip
  python scripts/release_manifest.py --tag v0.1.2 \
    --app-archive outputs/OpenDub-0.1.2-patch-only.zip \
    --assets-archive outputs/OpenDub-0.1.2-assets-only.zip \
    --runtime-archive outputs/OpenDub-0.1.2-runtime-only.zip \
    --runtime-id cpython-3.12.16-win64 --runtime-python 3.12.16 \
    --out outputs/latest.json
  ```

  `runtime.json` inside the runtime archive must be `{"id": "<runtime-id>", "python": "3.12.16", "requirements_sha256": "<sha256 of requirements.txt>"}`. Release notes are incremental only; for publishing, follow the mandatory title-vs-body rule and verification checklist in [Update, release, and portable runtime architecture](docs/UPDATER.md) — never include an H1 repeating the release title in the release body. See that document for the full schema, layout, rollback, and security notes.

Command-line equivalents:

```bash
# git source / installed copy
python scripts/updater.py check  --repo /path/to/source --target /path/to/installed
python scripts/updater.py update --repo /path/to/source --target /path/to/installed
python scripts/updater.py check --json

# portable install (manifest URL optional; defaults to GitHub latest.json)
python scripts/updater.py check  --app-root /path/to/portable --manifest /path/to/latest.json --json
python scripts/updater.py update --app-root /path/to/portable
```

## Troubleshooting

| Symptom | What is happening / what to do |
|---|---|
| Windows launcher reports Python not found | Install 64-bit Python 3.12 from [python.org](https://www.python.org/downloads/windows/). The launchers check `.venv`, standard Python 3.12–3.14/3.11 installs, the `py` launcher, and PATH, ignoring WindowsApps Store stubs. |
| App mode prompts for a silent output device, or refuses to Start | Windows App mode needs an active `CABLE Input` (VB-CABLE) or `Voicemeeter Input` endpoint. Install VB-CABLE **as administrator and reboot**, click **Refresh**, or switch to **System loopback**. |
| Microphone is missing from the list, or Start says to pick an input | Click **Refresh**; on Windows allow desktop apps to use the microphone in **Settings → Privacy & security → Microphone**. On Linux verify `pactl list sources` works under the same user/PulseAudio server. |
| Voice echoes, repeats, or cuts out in Microphone mode | Play the dub through headphones or a virtual cable in **Play dub to**. If speakers are unavoidable, enable **Mute mic while dub plays**; OpenDub then pauses mic capture while the dub is speaking. |
| Your browser/player does not appear under **App to capture** | The list comes from live audio sessions, not installed apps. Start playing sound in the app, click **Refresh**, and reopen the dropdown. |
| App mode has an app/PID selected but **no audio is detected** (meter flat, no chunks) | The app's audio session/PID may be stale. Click **Refresh** and pick the current PID; if it is still silent while media is clearly playing, **relaunch the target program**, start playback, then reselect its new PID. |
| You hear no dub, or only silence | Set **Play dub to** explicitly to real headphones/speakers (when left blank, Windows fallback looks for an endpoint with `Speakers` in its name — never pick the virtual cable). Check **Vol**. Confirm the TTS server indicator is ready. |
| Original audio stays loud in System loopback, or phrases disappear | That is expected in System loopback: original sound is not muted, and OpenDub suppresses loopback capture while its own dub is playing. Switch to **App mode** for clean dub-only listening. |
| App mode silences other Windows apps | Windows default output is moved to the silent sink across console/multimedia/communications roles. Apps pinned to a specific non-default device may still play. Click **Stop** or close OpenDub cleanly to restore defaults. |
| Audio stays silent after force-killing OpenDub | Reopen OpenDub — startup tries to restore a default output stuck on `CABLE Input` / `Voicemeeter Input` using the remembered `last_out_id` — or manually set Windows default output back to your speakers/headphones. Always prefer **Stop** or the window **✕** button. |
| Dub never catches up on a CPU | OpenDub intentionally drops stale queued chunks when processing is slower than realtime. Use Whisper `small`, **Lock ON**, English with **Hy-MT3 for English** unchecked (direct translate), and turn off CPU-heavy optional modes (gender/diarization/background separation). |
| Second language in mixed audio gets ignored | Whisper uses one language per chunk. Unlocked Auto switches only between chunks with confidence gating. Short code-switching inside a single segment cannot be split reliably; lock to the dominant language for cleaner results. |
| Translation wording is wrong even though the speech is clear | Whisper's direct `translate` task can alter meaning (e.g. Arabic `مسيّرات` “drones” was rendered as “cars/vehicles” by both medium and large-v3). Transcribe → Hy-MT3 is now the default for **all targets including English**; it preserves source wording before translation (downstream MT can still miss ambiguous words without context). If English is set to the direct `translate` fallback via **Hy-MT3 for English** unchecked, expect moderately less accurate translation. |
| Any target (including English by default) asks for a translator download | The selected Hy-MT3 model is missing. Accept the download, wait for the log to report completion, then press **Start dubbing** again — or open **Setup / Models… → Translator models** to pick/download **1.8B Q8_0** (default), **1.8B Q4_K_M**, **7B_Q4_K_M**, or **30B_A3B_Q4_K_M**. Larger downloads are ~4.8 GiB (7B) or ~18.2 GiB (30B-A3B). To avoid Hy-MT3 for English, uncheck **Hy-MT3 for English** before starting. |
| Larger translator runs out of VRAM / slows down live | 30B-A3B on CUDA automatically uses CPU experts + a GPU expert cache sized from measured TTS/Whisper reserve (`--moe-cache-cpu-share 0.6`, target 90–94% VRAM); on 12 GB with Q8 TTS + `large-v3` it selects a 640 MiB cache (~91.4% peak, ~1.4 s/chunk). 7B full-GPU is fast (~0.24 s) on 16 GB+; on 12 GB it works with Whisper medium + Q8 TTS (~93.8% VRAM measured live), but with the full Q8+large-v3 stack it peaks ~98.7% and is too tight — use Whisper medium with 7B, 30B-A3B hybrid, or 1.8B there. Close GPU-heavy apps **and do not run other local CUDA/LLM/Whisper jobs during live 30B dubbing**: a second `large-v3` CUDA load on top of a healthy ~91% 30B session pushed VRAM to 97% and caused 79–113 s TTS stalls and 20 s MT timeouts (it recovered as soon as the extra load exited). For extra desktop headroom, select 30B in **Setup / Models…** and use the **30B-A3B MoE GPU cache customization** section below it: exact manual cache MiB (e.g. `256` or `0`; applies on next translator start), or tick **Offload everything to GPU** when the card has enough VRAM (checkbox is greyed out on smaller cards). Defaults are 12 GB measured budget, 16 GB 4096 MiB, 24 GB 8192 MiB, 32 GB+ 10240 MiB. If you tune a value that works (or fails), please report GPU, VRAM, cache MiB, peak VRAM and latency at [GitHub Issues](https://github.com/rugabunda/OpenDub/issues). See [docs/HY-MT3-LARGE-MODELS.md](docs/HY-MT3-LARGE-MODELS.md). |
| Speaker diarization is off or logs a package warning | Diarization needs **Python 3.12** (`polyvoice==1.0.0` in `requirements.txt`) and the polyvoice model files downloaded by **Setup / Models…**. Recreate `.venv` with Python 3.12 if you created it with 3.11. |
| Background bed is silent or takes a while to start | It runs only in **App mode**, needs the ~158 MB Demucs ONNX model from Setup, and starts after a 7.8 s window plus one inference (~9–15 s initially on CPU). CPU Demucs also needs ~5 GB of system RAM; on low-RAM PCs (e.g. 8 GB) leave background separation off or use GPU mode (~8.4 GB free VRAM). Check **Bg** volume and the log's `background separator` messages. |
| Whisper suddenly falls back to CPU | CUDA initialization failed (driver/cuDNN/VRAM problem). Read the `whisper CUDA failed (...)` log line. Free VRAM, update NVIDIA drivers, or use a smaller Whisper model. On AMD, GPU Whisper requires a ROCm-compatible CTranslate2 build and is untested here. |
| UI is correct language but logs/dialogs are English | Intended: widget labels, checkboxes, info cards, and target names are localized; log lines, dialog bodies, device names, and voice labels are not. |
| Linux errors mention `pactl`, `parec`, or `pacat` | Install `pulseaudio-utils` (or ensure PipeWire's pulse tools are in PATH) and verify a PulseAudio-compatible server is running. For user-extracted tools, point `OPENDUB_PULSE_ROOT` at the root containing `usr/bin/...`. |
| Running in WSL beside Windows | Give WSL its own `OPENDUB_CONFIG` path so the two OS instances do not overwrite one config file. Remember that WSL captures Linux audio streams, not audio playing on the Windows desktop. |

## Project layout and development

OpenDub is **GUI-first**; there is no large public CLI flag surface on `opendub.pyw`. The main entry point also supports `--selftest`, which opens the GUI, prints device/server/theme diagnostics after ~4.5 s, and closes cleanly:

```bash
python opendub.pyw --selftest
```

| Path | Role |
|---|---|
| `opendub.pyw` | The application: frameless Tk GUI, config, download manager, local `llama-server` supervision, VAD, Whisper/MT/TTS worker, audio routing, playback, background bed, info cards, updater UI |
| `OpenDub.vbs` / `OpenDub.cmd` | Windows launchers: active versioned runtime (`runtime/active.txt` → `runtime/runtimes/<id>/python`), previous runtime, legacy `runtime/python`, `.venv`, then system Python (silent `pythonw` start) |
| `opendub.sh` | Linux launcher with the same runtime-pointer → `.venv` → `python3` order |
| `VERSION` | Authoritative app version (matches the release tag without `v`) |
| `requirements.txt` | Cross-platform Python dependencies with OS and Python-version markers |
| `scripts/procloop.py` | Windows per-process WASAPI loopback via COM (`ProcessLoopback`, 16 kHz mono float) |
| `scripts/pulse.py` | Linux PulseAudio/PipeWire backend via `pactl` JSON (sinks, sources, sink inputs), `pacat`, `parec` (including `module-null-sink` routing) |
| `scripts/speaker_gender.py` | Offline ONNX gender classifier with a pure NumPy/SciPy 40-MFCC front end |
| `scripts/speaker_diarize.py` | Session speaker tracker built on polyvoice embeddings/clustering |
| `scripts/background_sep.py` | HT-Demucs vocals ONNX wrapper and streaming overlap-add `BedStreamer` |
| `scripts/ui_i18n.py` | `UI_LANGS` (11 languages), localized string tables, canonical `INFO_TIPS` cards, target-language labels, `_t()` / `set_ui_lang()` |
| `scripts/text_guard.py` | Whisper confidence filter, retry evidence check, repetition-loop collapse, overlap-prefix and fuzzy duplicate helpers |
| `scripts/mt_glossary.py` | Optional `models/mt_glossary.txt` parser/matcher and prompt-prefix helper for Hy-MT3 terminology hints |
| `scripts/transcribe_policy.py` | Versioned single-source Whisper transcription policies (`B0` legacy, `B1`–`B7` superseded/frozen, `B8` current, future baselines) shared by the app and offline benchmarks |
| `scripts/chunker.py` | VAD chunker, overlap settings, adaptive Ramp up limits |
| `scripts/voice_book.py` | Live speech trimming, reference assembly, WAV encoding, `LiveVoiceBook` |
| `scripts/config_store.py` | Config normalization/migrations and live auto-reset timing helpers |
| `scripts/audio_speed.py` | Pitch-preserving playback speed: WSOLA time-stretch and 1.000–2.000× (0.025-step) clamping |
| `scripts/log_util.py` | One-time swallowed-exception logging helper |
| `scripts/output_recorder.py` | Dub output recorder: realtime timeline, 15 s pre-roll, WAV + JSON/SRT/VTT cue sidecars |
| `scripts/capture_stream.py` | Debug source-stream capture: rotating 16 kHz WAV segments, session/status metadata, OpenDub log event flags |
| `scripts/replay_capture.py` | List capture sessions or slice replay WAV clips by offset/clock time with before/after padding |
| `scripts/realtime_paced_replay.py` | Offline realtime-paced `DubEngine` harness (real VAD/worker, fake Whisper/TTS): normal load, overload/`_GAP`, overlap reset, auto/graceful reset, shutdown/relaunch, CPU VAD throughput |
| `scripts/review_clips.py` | Save padded 25 s review clips + manifest/README for every flagged/suspicious capture event; marks open-segment windows pending |
| `scripts/replay_pipeline.py` | Offline refinement pipeline: exact chunker/merge replay from capture, VAD + cross-model auto-labeling, and versioned `WhisperPolicy` evaluation with metrics |
| `scripts/cache_vocal_stems.py` | CPU-only aligned vocal-stem cache builder (`StemStreamer`) + hash/range provenance index |
| `scripts/evaluate_vocal_arms.py` | Phase C Arms A–E vocal-gate/fallback/cross-view evaluator on cached stems (dry-run, model-call cache, resume, pairwise/bootstrap metrics; see `docs/VOCAL-ARMS-EVALUATOR.md`) |
| `scripts/passive_live_soak.py` | Passive live-dubbing soak monitor (nvidia-smi/psutil/log tail only; waits for dubbing start, samples VRAM/processes/timings/flags, writes summary + 10-min bins) |
| `scripts/sync_installed.py` | Safe checkout → installed-folder file sync and `.opendub-build.json` marker writer (excludes `runtime/`) |
| `scripts/updater.py` | Git checkout updater (incremental `git fetch/pull --ff-only` + sync) and portable release-manifest updater (SHA-256 verified patch-only/assets-only/runtime-only payloads, versioned runtime install) |
| `scripts/release_manifest.py` | Builds `latest.json` (schema 1) for a release from the patch-only and optional assets-only/runtime-only payloads |
| `assets/` | Bundled default reference clip and transcript, 20 preset voice clips (`voices/`), splash GIF, demo video (`opendub-demo.mp4`) |
| `models/`, `llama-cpp/`, `llama-cpp-linux/` | Downloaded model weights and runtimes (git-ignored; Whisper weights live in the Hugging Face cache) |
| `tmp/`, `outputs/`, `_clips/`, `recordings/` | Local temp/runtime locks and key, outputs, saved dub recordings, and recording scratch space (git-ignored) |

### Tests

The unittest suite covers the extracted helpers, Whisper confidence/retry/duplicate guards, versioned transcription policies, overlap state, chunker/ramp reset, config migrations, updater runtime-file filtering, capture/replay slicing, offline refinement pipeline, output-recorder sidecars, and info-card translation coverage (no extra test runner needed):

```bash
python -m unittest discover -s tests -v
```

### Developer scripts (standalone helpers, not imported by the GUI)

These scripts were written as engineering harnesses. Some carry legacy defaults or machine-specific paths — inspect them before running on a new machine:

- `scripts/capture_stream.py --pid <pid> --out-dir <dir> --duration-hours 8 --log-file <OpenDub.log>` — record an app's stream audio as rotating 16 kHz WAVs with metadata and flagged OpenDub log events (`JSONL`); create a `STOP` file in the output folder to end early. `scripts/replay_capture.py <dir> --list` summarizes a session; `--clock HH:MM:SS --duration 20 --before 10 --after 10 [--out clip.wav]` slices a padded problem-area clip for replay.
- `scripts/realtime_paced_replay.py --capture-dir <session> --out-dir <dir> [--only normal,overload,overlap_gap,auto_timed,auto_graceful,shutdown,cpu_vad]` — offline realtime-paced `DubEngine` harness with real `_VadChunker`/worker and real Silero VAD; fake Whisper/TTS model delays; writes `report.json`/`report.md` and per-scenario JSON. No audio devices or servers used. `scripts/review_clips.py <session_dir> --out-dir <review_dir>` automatically saves ~25 s clips + manifest/README for all flagged/suspicious events (default 10 s before / 15 s after; pending events in open segments are picked up on a later run). For boundary-overlap evaluation, `scripts/overlap_study.py` runs deterministic per-boundary 0/0.2/0.3/0.5 s decodes and `scripts/run_overlap_benchmark.py` automates a batch (e.g. `--minutes 30 --boundaries 30 --overlaps 0,0.2,0.3,0.5`), writing per-run JSON, `summary.json`, `report.md`, and mismatch clips.
- `scripts/live-dub.py` — Windows WASAPI live Arabic → English test loop (defaults `silence=0.5`, `maxseg=8`, direct loopback capture rather than App-mode muting).
- `scripts/dub-file.py` — Arabic → English file dubbing helper; resolves `llama-tts` from `llama-cpp/`, PATH, or `OPENDUB_LLAMA_TTS`, and ffmpeg from PATH or `FFMPEG`, and runs Whisper's `translate` task.
- `scripts/test-whisper-ar.py AUDIO_FILE`, `scripts/test-whisper-quality.py AUDIO_FILE`, `scripts/test-audio-routing.py` — recognition and audio-routing checks; `scripts/procloop.py WAV_FILE` runs the process-loopback self-test.
- `scripts/win-clip-recorder.pyw`, `scripts/make_splash_gif.py` — voice reference and splash asset tools.

## Documentation

- [Linux & WSL2 testing record](docs/LINUX-WSL-TESTING.md) — Linux audio design, reproducible WSL2 setup, pitfalls, and remaining native-Linux verification gaps.
- [Code-review fix plan](docs/FIX-PLAN-2026-12-25.md) — review findings, applied fixes, and verification evidence.
- [Future work & feature research](docs/FUTURE-WORK-2026-12-25.md) — source-language re-detection research and implementation/measurement notes for gender matching, diarization, and background separation (source re-detection is now implemented).
- [Update, release, and portable runtime architecture](docs/UPDATER.md) — implemented manifest schema, versioned runtime layout, launcher fallback, release workflow, security/rollback notes, and migration from `v0.1.1` portable ZIPs.
- [Qwen3-TTS quants (2026-12-28)](docs/QWEN3-TTS-QUANTS.md) — Q8_0 / IQ4_XS / Q4_K_M catalog, Blackwell sm_120 warning, NVFP4 future note, and adaptive first-run recommendation policy.
- [Whisper refinement notes (2026-12-27)](docs/REFINEMENT-NOTES-2026-12-27.md) — overnight capture summary, validated VAD/confidence guards on Whisper `medium`, and the per-model replay checklist (`small`/`large-v3`, CPU).
- [Hy-MT3 quant options (2026-12-27)](docs/HY-MT3-QUANTS.md) — sub-Q4_K_M tables for 1.8B/7B/30B-A3B, special selective compression (STQ1_0/AngelSlim), STQ1_0 custom-kernel requirements, and community prebuilt forks.
- [MT translation benchmarks (2026-12-27; updated 2026-12-29)](docs/MT-BENCHMARKS.md) — infographic-ready quality/speed/VRAM comparison: Hy-MT3 1.8B Q8_0 vs Q4_K_M vs STQ1_0 plus 7B/30B-A3B summary.
- [Hy-MT3 larger models & 30B-A3B tuning (2026-12-29)](docs/HY-MT3-LARGE-MODELS.md) — 7B/30B quality, continuous-sampled peak VRAM, live-stack reserve table, VRAM-scaled MoE cache formula for other machines, and community-tips triage.
- [Historical state record (2026-12-24)](docs/STATE-2026-12-24.md) — pre-rename Zen-Audio engineering log. Useful for benchmark provenance, but old defaults and names in it are historical; use this README for current behavior.

## License and credits

**OpenDub application code: [AGPL-3.0-or-later](LICENSE).** Supplemental warranty and liability terms are in [NOTICE](NOTICE). The copyright holder may publish future releases under revised license terms at any time; rights already granted for a published release are not altered. A separate commercial license may be available from the copyright holder for organizations that cannot comply with AGPLv3 obligations. Models, runtimes, and optional external audio drivers retain their own licenses and terms:

| Component | License / terms | Source |
|---|---|---|
| llama.cpp | MIT | [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) |
| faster-whisper / CTranslate2 / Whisper models | MIT | [SYSTRAN/faster-whisper](https://github.com/SYSTRAN/faster-whisper) · [Systran models](https://huggingface.co/Systran) |
| Qwen3-TTS 1.7B Base (GGUF and weights) | Apache-2.0 | [ggml-org/Qwen3-TTS-12Hz-1.7B-Base-GGUF](https://huggingface.co/ggml-org/Qwen3-TTS-12Hz-1.7B-Base-GGUF) |
| Hy-MT3-1.8B / 7B / 30B-A3B (Tencent, GGUF) | Apache-2.0 | [1.8B](https://huggingface.co/tencent/Hy-MT3-1.8B-GGUF) · [7B](https://huggingface.co/tencent/Hy-MT3-7B-GGUF) · [30B-A3B](https://huggingface.co/tencent/Hy-MT3-30B-A3B-GGUF) |
| Gender voice classifier | MIT | [syntropicsignal-ai/gender-voice-classifier](https://huggingface.co/syntropicsignal-ai/gender-voice-classifier) |
| polyvoice speaker diarization | MIT | [polyvoice on PyPI](https://pypi.org/project/polyvoice/) |
| HT-Demucs vocals ONNX | MIT | [StemSplitio/htdemucs-ft-vocals-onnx](https://huggingface.co/StemSplitio/htdemucs-ft-vocals-onnx) · [upstream Demucs](https://github.com/facebookresearch/demucs) |
| VB-CABLE / Voicemeeter (optional, not bundled) | VB-Audio's own freeware/donationware terms | [vb-audio.com](https://vb-audio.com/Cable/) |

**Voice and consent notice:** voice cloning can reproduce a person's vocal timbre. Use custom reference recordings only with the speaker's permission and in compliance with applicable publicity, privacy, and impersonation laws. You are responsible for how cloned speech and third-party model weights are used and distributed.

---

## Live translation & dubbing — in your language

**English** — Live audio translation and dubbing app for Windows & Linux: real-time speech translation & dubbing (any language → English, Spanish, French, German, Italian, Portuguese, Russian, Japanese, Korean or Chinese), live voice cloning, local & offline, free and open source, for any app.

**Español** — Traducción y doblaje en vivo para Windows y Linux. App gratuita y 100 % local de traducción y doblaje en tiempo real (cualquier idioma → inglés) para cualquier aplicación: captura el audio del navegador o reproductor y lo dobla en directo con clonación de voz. Sin nube, sin API.

**العربية** — ترجمة ودبلجة فورية مباشرة على ويندوز ولينكس. تطبيق مجاني ومحلي بالكامل للترجمة والدبلجة الصوتية في الوقت الفعلي (من أي لغة إلى الإنجليزية) لأي تطبيق: التقاط صوت المتصفح أو البث واستنساخ الصوت للدبلجة الحية. بدون سحابة وبدون API.

**Français** — Traduction et doublage en direct pour Windows et Linux. Application gratuite et 100 % locale de traduction et doublage en temps réel (toute langue → anglais) pour n'importe quelle application : capture l'audio du navigateur ou du lecteur et double en direct avec clonage de voix. Sans cloud, sans API.

**Deutsch** — Echtzeit-Übersetzung und Live-Dubbing für Windows und Linux. Kostenlose, rein lokale App für Übersetzung und Dubbing in Echtzeit (jede Sprache → Englisch) für jede Anwendung: Browser- oder Player-Audio abgreifen und live mit Stimmklonung vertonen. Ohne Cloud, ohne API.

**Português (Brasil)** — Tradução e dublagem ao vivo para Windows e Linux. App gratuita e 100% local de tradução e dublagem em tempo real (qualquer idioma → inglês) para qualquer aplicativo: captura o áudio do navegador ou player e dubla ao vivo com clonagem de voz. Sem nuvem, sem API.

**Русский** — Перевод и озвучка (дубляж) в реальном времени для Windows и Linux. Бесплатное полностью локальное приложение для перевода и дубляжа в реальном времени (с любого языка → английский) для любого приложения: захват звука браузера или плеера и живая озвучка с клонированием голоса. Без облака и API.

**简体中文** — Windows 与 Linux 实时翻译与配音。免费、完全本地的实时翻译和配音应用（任何语言 → 英语），适用于任何应用：捕获浏览器或播放器的音频，用声音克隆实时配音。无需云端，无需 API。

**繁體中文** — Windows 與 Linux 即時翻譯與配音。免費、完全本機的即時翻譯和配音應用（任何語言 → 英語），適用於任何應用程式：擷取瀏覽器或播放器的音訊，以語音複製即時配音。無需雲端，無需 API。

**日本語** — Windows・Linux 向けのリアルタイム翻訳・吹き替えアプリ。無料・完全ローカルで、あらゆるアプリの音声をリアルタイム翻訳＆音声クローンでライブ吹き替え（あらゆる言語 → 英語）。クラウド不要、API 不要。

**한국어** — Windows·Linux용 실시간 번역·더빙 앱. 무료·완전 로컬로 모든 앱의 오디오를 실시간 번역하고 음성 복제로 라이브 더빙(모든 언어 → 영어). 클라우드·API 불필요.

**हिन्दी** — Windows और Linux के लिए रीयल-टाइम ट्रांसलेशन और डबिंग ऐप। मुफ़्त, पूरी तरह लोकल ऐप जो किसी भी ऐप की ऑडियो को रीयल-टाइम में ट्रांसलेट करके वॉइस क्लोनिंग से लाइव डब करता है (किसी भी भाषा → अंग्रेज़ी)। बिना क्लाउड, बिना API।

**اردو** — Windows اور Linux کے لیے ریئل ٹائم ترجمہ اور ڈبنگ ایپ۔ مفت، مکمل طور پر مقامی ایپ جو کسی بھی ایپ کی آڈیو کا ریئل ٹائم ترجمہ اور وائس کلوننگ کے ساتھ لائیو ڈب کرتی ہے (کسی بھی زبان → انگریزی)۔ بغیر کلاؤڈ، بغیر API۔

**Türkçe** — Windows ve Linux için gerçek zamanlı çeviri ve dublaj uygulaması. Ücretsiz, tamamen yerel; her uygulamanın sesini gerçek zamanlı çevirir ve ses klonlama ile canlı dublaj yapar (herhangi bir dil → İngilizce). Bulut yok, API yok.

**فارسی** — اپلیکیشن ترجمه و دوبلهٔ هم‌زمان برای ویندوز و لینوکس. رایگان و کاملاً محلی؛ صدای هر برنامه‌ای را به‌صورت زنده ترجمه و با شبیه‌سازی صدا دوبله می‌کند (هر زبانی → انگلیسی). بدون ابر، بدون API.

**Bahasa Indonesia** — Aplikasi terjemahan & dubbing real-time untuk Windows dan Linux. Gratis, sepenuhnya lokal; menerjemahkan audio aplikasi apa pun secara langsung dan dubbing dengan kloning suara (bahasa apa pun → Inggris). Tanpa cloud, tanpa API.

**Italiano** — App di traduzione e doppiaggio in tempo reale per Windows e Linux. Gratuita e 100% locale: traduce in tempo reale l'audio di qualsiasi applicazione e lo doppia dal vivo con clonazione vocale (qualsiasi lingua → inglese). Niente cloud, niente API.

**Polski** — Aplikacja do tłumaczenia i dubbingu w czasie rzeczywistym dla Windows i Linux. Darmowa, w pełni lokalna: tłumaczy na żywo dźwięk dowolnej aplikacji i dubluje z klonowaniem głosu (dowolny język → angielski). Bez chmury, bez API.

**Nederlands** — Realtime vertaal- en nasynchronisatie-app voor Windows en Linux. Gratis en volledig lokaal: vertaalt audio van elke app live en dubbelt met stemklonen (elke taal → Engels). Geen cloud, geen API.

**Українська** — Застосунок для перекладу та дубляжу в реальному часі для Windows та Linux. Безкоштовний, повністю локальний: перекладає звук будь-якої програми наживо та дублює з клонуванням голосу (будь-яка мова → англійська). Без хмари, без API.

**Tiếng Việt** — Ứng dụng dịch và lồng tiếng thời gian thực cho Windows và Linux. Miễn phí, hoàn toàn cục bộ: dịch trực tiếp âm thanh của mọi ứng dụng và lồng tiếng với nhân bản giọng nói (bất kỳ ngôn ngữ nào → tiếng Anh). Không đám mây, không API.

**ไทย** — แอปแปลและพากย์เสียงแบบเรียลไทม์สำหรับ Windows และ Linux ฟรีและทำงานในเครื่องทั้งหมด: แปลเสียงของทุกแอปแบบสดและพากย์ด้วยการโคลนเสียง (ทุกภาษา → อังกฤษ) ไม่ต้องใช้คลาวด์ ไม่ต้องใช้ API

**Ελληνικά** — Εφαρμογή μετάφρασης και μεταγλώττισης σε πραγματικό χρόνο για Windows και Linux. Δωρεάν, πλήρως τοπική: μεταφράζει ζωντανά τον ήχο οποιασδήποτε εφαρμογής και μεταγλωττίζει με κλωνοποίηση φωνής (οποιαδήποτε γλώσσα → Αγγλικά). Χωρίς cloud, χωρίς API.

**Svenska** — App för realtidsöversättning och dubbning för Windows och Linux. Gratis och helt lokal: översätter ljud från valfri app i realtid och dubbning med röstkloning (valfritt språk → engelska). Ingen molntjänst, inget API.
