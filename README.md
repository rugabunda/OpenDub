# OpenDub — Realtime Local Translation & Dubbing

<p align="center"><img src="assets/splash.gif" width="560" alt="OpenDub splash screen"></p>

**Free, local, real-time audio translation & dubbing for any app on Windows & Linux.**

<p align="center"><video src="assets/opendub-demo.mp4" controls width="560" title="OpenDub demo — live Arabic to English dubbing"></video></p>
<p align="center"><sub>Demo — live Arabic → English dubbing · App (Mute and Dub Over) mode</sub></p>

OpenDub listens to whatever is playing on your PC — a browser stream, a live video, a podcast, any application — and speaks a live dub in your chosen target language (default: Auto — your PC's language) while the original audio is silent to you. 100% local and offline: no cloud, no API keys, no accounts.

**Any language → English, Spanish, French, German, Italian, Portuguese, Russian, Japanese, Korean or Chinese · live dubbing · voice cloning · Windows & Linux**

## Why OpenDub

- **Live dubbing for any application** — per-process audio capture (WASAPI process loopback on Windows, PulseAudio/PipeWire stream routing on Linux) latches onto a specific app (e.g. your browser); you hear only the dub.
- **Real-time** — adaptive voice-activity chunking (9 s max chunk, 0.6 s silence gap by default) → `faster-whisper large-v3` (auto-detects 35+ source languages; translates directly to English, or transcribes → `Hy-MT3-1.8B` translator for Spanish, French, German, Italian, Portuguese, Russian, Japanese, Korean, Chinese) → `Qwen3-TTS` speech. Short fragments are merged, repeated loops are suppressed, and a chunk Whisper's no-speech gate wrongly drops is retried once — chunks with no speech at all are logged as `no speech detected (skipped)`.
- **Live controls** — switch capture mode / app / device or the target language while dubbing: applied in place, no restart and no model reload; the **Vol** (dub) and **Bg** (background bed) volume sliders apply instantly.
- **Voices** — a bundled default voice plus 20 ready-made clips in `assets/voices/`, or **zero-shot voice cloning** from a 3–30 s clip + transcript. Every voice speaks every target language (the timbre is cloned; the language comes from Target language). Optional CPU voice modes: **Match voice to speaker gender** (a 0.64 MB offline classifier picks a male/female bank voice per chunk) and **Different voice per speaker** (polyvoice speaker diarization gives each speaker in the session a distinct voice).
- **Background layer** — optional **Keep background music/noise (voices removed — App mode)** checkbox: an HT-Demucs vocals specialist (ONNX, CPU-only, ~158 MB) removes the original voices from the captured audio and plays the instrumental bed (music, ambience, noise) under the dub. First bed segment after ~9 s once the separator is loaded (7.8 s window + one model run), ~15 s on the first load (model load ~6 s), then continuous (5.85 s hop, ~0.3× realtime on CPU); applies live; App (Mute and Dub Over) mode only — System loopback logs a hint and stays dry. `keep_background_device: "cuda"` in `opendub-config.json` runs it on the GPU instead (needs `onnxruntime-gpu` + ~8 GB free VRAM; falls back to CPU when unavailable).
- **100% local & open** — llama.cpp (CUDA / Vulkan / CPU) + faster-whisper + Qwen3-TTS; no internet after the one-time model download; the local TTS / translator servers are protected with a per-install API key.
- **Simple** — one dark-themed desktop app for Windows & Linux, no CLI needed; interface in every Target language plus Arabic (**English, Español, Français, Deutsch, Italiano, Português, Русский, 日本語, 한국어, 中文, العربية** — language selector in the title bar, defaults to the OS UI language).

## How it works

```
stream app (browser / player / OBS / …) ─► loopback capture (16 kHz)
    Windows: WASAPI process loopback · Linux: monitor of a muted private null sink
    the original is silenced while dubbing — you hear only the dub
  ─► VAD chunks ─► whisper large-v3 ─┬─ English target: translate
                                     └─ other targets: transcribe ─► Hy-MT3-1.8B translator
  ─► llama-server /tts (Qwen3-TTS 1.7B) ─► chosen output device: dub only
```

## Requirements

- Windows 10 2004+ / 11 x64, or Linux with PulseAudio (or PipeWire's pulse layer): `pactl` / `pacat` / `parec`, i.e. the `pulseaudio-utils` package
- NVIDIA GPU with a CUDA 12.x or 13.x driver — the app auto-detects the matching llama.cpp build: CUDA 13.5 (driver CUDA ≥ 13.5, compute ≥ 7.5) · CUDA 12.x · Vulkan (any GPU) · CPU-only (works, slower). ≥ 8 GB VRAM recommended (12 GB for whisper large-v3 + a non-English target)
- 16 GB+ RAM (64 GB comfortable) · ~8 GB disk for models
- Python 3.11 / 3.12 with Tk (`python3-tk` on Linux) — speaker diarization (`polyvoice`) needs Python 3.12

## Install & run

Windows — double-click **`OpenDub.vbs`** (silent launch, no console window) or run `OpenDub.cmd`:

```bat
OpenDub.vbs
```

Linux:

```bash
chmod +x opendub.sh
./opendub.sh
```

If Python packages are missing, the app offers to create a private virtual environment (`.venv` in the app folder) and install them there — or into your current Python — then restart. (Manual alternative: `pip install -r requirements.txt` — the file has per-platform markers; `OpenDub.cmd` / `opendub.sh` prefer `.venv` automatically.)

1. **Setup / Models…** in the app downloads everything missing:
   - llama.cpp runtime (`b13705`; auto-detected build — CUDA 13.5 / CUDA 12.x / Vulkan / CPU-only; ~0.03–0.37 GB on Windows, up to ~0.8 GB including the matching CUDA runtime on Linux) → `llama-cpp\` / `llama-cpp-linux\`
   - Qwen3-TTS-12Hz-1.7B-Base Q8_0 + mmproj (~2.3 GB) → `models\`
   - bundled default voice reference → `models\`
   - whisper model (`Systran/faster-whisper-large-v3`, ~3 GB)
   - optional voice modes: gender voice classifier (0.64 MB ONNX → `models\gender_classifier_200k.onnx`) and speaker diarization models (polyvoice, ~8.5 MB → `models\polyvoice\`)
   - optional background layer: background voice remover — HT-Demucs FT vocals specialist ONNX (MIT, ~158 MB → `models\demucs\htdemucs_ft_vocals_fp16weights.onnx`)
2. **Audio → Capture mode: App (Mute and Dub Over)** — pick your browser or stream app (Linux: pick the playing stream; it is listed from PulseAudio sink inputs).
3. **▶ Start dubbing.**

**Target language:** Engine → *Target language* — **Auto** (default: detects the PC's default language; falls back to English if it is not one of the voiced languages), English (whisper translates directly, no extra model) or Spanish / French / German / Italian / Portuguese / Russian / Japanese / Korean / Chinese (Qwen3-TTS voices these). Non-English targets use the **Hy-MT3-1.8B** translator (Apache-2.0, ~1.82 GB, runs in the same llama.cpp runtime); the app offers to download it on first Start (or it lives in `models\Hy-MT3-1.8B-Q8_0.gguf`). Switching the target while dubbing applies instantly, in place — no restart, no whisper reload.

In App mode the original is silenced while dubbing — on Windows the default output is switched to a silent sink, auto-detected as **Voicemeeter Input** or **CABLE Input** (VB-CABLE, free — `vb-audio.com/Cable/`), restored on Stop; if neither is installed the app links to the download page or offers System loopback. On Linux the chosen app's stream is moved to a private `OpenDub` null sink (restored on Stop) — you hear only the dub.

While dubbing, changes apply live without pressing Stop: switching capture mode / app / device re-targets the capture in place, and changing the target language switches the running dub in place (same whisper model, no reload) — non-English targets start the Hy-MT3 translator automatically, and switching back to English stops it after a moment to free its VRAM. Only one instance runs at a time (a second launch asks first).

## Settings

| Group | Options |
|---|---|
| Voice | dropdown: **Default voice (bundled)** · any clip in `assets/voices/` (`Female 03`, `Male 06 · Australian`, …) · custom reference clip (3–30 s) + transcript · Preview voice — any voice works with every target language (timbre cloned, language follows Target language) · checkboxes: **Match voice to speaker gender** (per chunk: male/female bank voice matched to the speaker, keeps your chosen voice if its gender fits) · **Different voice per speaker (diarization)** (each speaker detected by polyvoice in the session gets its own bank voice, gender-matched on first detection; log shows `speaker N detected (…) → voice …` and `→ spk N`) — both apply live |
| Audio | Capture mode: System loopback / App (Mute and Dub Over) · capture app · playback device · **Vol** (dub) and **Bg** (background bed) volume sliders, stacked under the level meter (0–100 %, both apply live while dubbing; `volume` / `background_volume` in config) · checkbox **Keep background music/noise (voices removed — App mode)**: HT-Demucs vocals specialist ONNX on CPU (8 threads) removes the original voices and plays the music/noise bed under the dub; first bed after ~9–15 s (longer on the first load while the model loads), then continuous; logs `background separator ready (demucs vocals, cpu)`; live toggle; `keep_background_device: "cuda"` in the config opts into CUDA when ~8 GB VRAM is free (auto-falls back to CPU) |
| Engine | Whisper: large-v3 / medium / small · source language dropdown (35+ named languages, or Auto = all whisper languages) · **target language** (Auto = this PC's language; English = whisper translate, one pass; others = whisper transcribe → Hy-MT3-1.8B translator → Qwen3-TTS; the 10 voiced target names + Auto are shown in the selected UI language — config still stores the language codes) · adaptive VAD floor · silence gap (default 0.6 s) · max chunk length (default 9 s) · checkbox **Collapse repeated text (Whisper loop guard)** (default ON; collapses repeated sentences/phrase loops in Whisper output — e.g. `X. X. X.` → `X.` — before MT/TTS, logs `whisper repetition collapsed (N repeated)`; toggle live if a repeat is ever wanted; `collapse_repeats` in config) |
| App | UI language selector in the title bar: **English, Español, Français, Deutsch, Italiano, Português, Русский, 日本語, 한국어, 中文, العربية** — all 10 Target languages plus Arabic (default = OS UI language; config `ui_lang`: `"auto"` / `"en"` / `"es"` / `"fr"` / `"de"` / `"it"` / `"pt"` / `"ru"` / `"ja"` / `"ko"` / `"zh"` / `"ar"`; string tables in `scripts/ui_i18n.py`; switching rebuilds the interface in place — log text and a running dubbing session are kept; the selected UI language also localizes the Target language dropdown names; engine log lines, dialogs' body text and voice/device/source-language names stay in their original form) · dark/light theme · auto-start TTS server · live level meter + Vol (dub) and Bg (background) volume sliders · timing log · remembers window position & size (centered on first launch) · single-instance guard · live config saved atomically (`opendub-config.json`) |

## Repo layout

| Path | What |
|---|---|
| `opendub.pyw` | the app (tkinter GUI + engine) |
| `OpenDub.vbs` | Windows launcher — silent start via pythonw, no console window (use this) |
| `OpenDub.cmd` | Windows launcher for cmd users (also no console after start) |
| `opendub.sh` | Linux launcher (python3 / `.venv`) |
| `requirements.txt` | Python deps (Windows & Linux via environment markers) |
| `scripts/procloop.py` | Windows per-process WASAPI loopback capture |
| `scripts/pulse.py` | Linux audio backend (PulseAudio via `pactl`/`pacat`/`parec`) |
| `scripts/speaker_gender.py` | tiny offline gender classifier (ONNX, 0.64 MB; pure numpy/scipy 40-MFCC front end) |
| `scripts/speaker_diarize.py` | session-level speaker tracker (polyvoice; anchor-probe rolling identity across chunks) |
| `scripts/background_sep.py` | background music/noise bed: HT-Demucs vocals specialist (ONNX, CPU, `device="cuda"` opt-in) + streaming overlap-add `BedStreamer` |
| `scripts/ui_i18n.py` | UI translations: selector languages `UI_LANGS`, 67-string tables for 10 languages + Arabic, localized target-language names, `_t()` / `set_ui_lang()` |
| `scripts/` | dev & benchmark helpers (file dubbing, live-dub CLI, whisper tests, clip recorder, splash GIF renderer) — not needed by the app |
| `assets/` | bundled default voice reference, splash GIF, demo clip (`opendub-demo.mp4`), 20 voice clips (`voices/`) |
| `models/`, `llama-cpp/`, `llama-cpp-linux/` | auto-downloaded, git-ignored |
| `docs/STATE-2026-12-24.md` | historical engineering record (pre-rename era: tests, measurements, caveats) |
| `docs/LINUX-WSL-TESTING.md` | how Linux support was built & tested in WSL2 (reproducible steps) |
| `docs/FIX-PLAN-2026-12-25.md` | code-review findings & fix plan (Phases 1–3) with verification records |
| `docs/FUTURE-WORK-2026-12-25.md` | future work: source-language re-detection; research findings + implementation notes for gender matching, speaker diarization and the background music/noise layer (vocal-removal research + benchmarks) |

## License

App: MIT. Models: Qwen3-TTS (Apache-2.0), faster-whisper (MIT), llama.cpp (MIT), gender voice classifier (MIT), polyvoice (MIT), HT-Demucs (MIT).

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

**繁體中文** — Windows 與 Linux 即時翻譯與配音。免費、完全本機的即時翻譯和配音應用（任何語言 → 英語），適用於任何應用程式：擷取瀏覽器或播放器的音訊，以語音克隆即時配音。無需雲端，無需 API。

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

**Tiếng Việt** — Ứng dụng dịch và lồng tiếng thời gian thực cho Windows và Linux. Miễn phí, hoàn toàn cục bộ: dịch trực tiếp âm thanh của mọi ứng dụng và lồng tiếng với nhân bản giọng nói (mọi ngôn ngữ → tiếng Anh). Không đám mây, không API.

**ไทย** — แอปแปลและพากย์เสียงแบบเรียลไทม์สำหรับ Windows และ Linux ฟรีและทำงานในเครื่องทั้งหมด: แปลเสียงของทุกแอปแบบสดและพากย์ด้วยการโคลนเสียง (ทุกภาษา → อังกฤษ) ไม่ต้องใช้คลาวด์ ไม่ต้องใช้ API

**Ελληνικά** — Εφαρμογή μετάφρασης και μεταγλώττισης σε πραγματικό χρόνο για Windows και Linux. Δωρεάν, πλήρως τοπική: μεταφράζει ζωντανά τον ήχο οποιασδήποτε εφαρμογής και μεταγλωττίζει με κλωνοποίηση φωνής (οποιαδήποτε γλώσσα → Αγγλικά). Χωρίς cloud, χωρίς API.

**עברית** — אפליקציית תרגום ודיבוב בזמן אמת ל-Windows וללינוקס. חינמית, מקומית לחלוטין: מתרגמת אודיו של כל אפליקציה בשידור חי ומדבבת עם שיבוט קול (כל שפה → אנגלית). בלי ענן, בלי API.

**Svenska** — App för realtidsöversättning och dubbning för Windows och Linux. Gratis och helt lokal: översätter ljud från valfri app i realtid och dubbning med röstkloning (valfritt språk → engelska). Ingen molntjänst, inget API.
