# Linux support — implementation & WSL2 testing record (2026-12-24)

Goal: OpenDub runs on Linux (same app, same models, no re-download) and was verified in WSL2
(Ubuntu-24.04, mirrored networking, WSLg) on an RTX 3080 Ti.

General WSL2 environment notes (sudo, pip, networking, CUDA, Pulse, cleanup ledger) are
kept separately from this repository; this file records the OpenDub-specific port and test procedure.

## What changed for Linux

| Area | Windows | Linux |
|---|---|---|
| Capture, system loopback | WASAPI loopback (`pyaudiowpatch`) | `parec` on a sink's monitor source (`RDPSink.monitor` / `<sink>.monitor`) |
| Capture, App (Mute and Dub Over) | WASAPI process loopback + default output switched to Voicemeeter Input | target PID's PulseAudio sink-inputs moved (via `pactl`) into a private null sink `OpenDub` (`pactl load-module module-null-sink`); capture `OpenDub.monitor`; original streams moved back + module unloaded on Stop |
| App picker / devices | pycaw sessions, PyAudioWPatch devices | `pactl -f json list sink-inputs` (name + `application.process.id`), `pactl -f json list sinks` (sinks + monitors) |
| Dub playback | PyAudioWPatch to the chosen WASAPI device | `pacat --playback --raw` to the chosen sink (48 kHz mono s16le) |
| Preview voice | `winsound.PlaySound` | `pacat --playback <wav>` to the chosen sink |
| TTS server | `llama-server.exe` in `llama-cpp\`, job object `KILL_ON_JOB_CLOSE` | `llama-server` in `llama-cpp-linux\` with `cudart/` prepended to `LD_LIBRARY_PATH`; bind `0.0.0.0` on WSL (clients use the WSL IP), `127.0.0.1` on native Linux; killed via `ss -ltnp` PID lookup on Stop |
| Whisper CUDA libs | PyPI wheels found automatically | `scripts/pulse.py`-independent `_preload_cuda_libs()`: `ctypes.CDLL(..., RTLD_GLOBAL)` of the pip `nvidia/{cudnn,cublas,cuda_nvrtc}/lib/*.so*` before importing faster-whisper (no `LD_LIBRARY_PATH` needed) |
| Window chrome | win32 ctypes (`WS_EX_APPWINDOW`, `ShowWindow`, work area) | guarded off on Linux; `iconify()` / screen-size maximize; X11 cursor `sizing` instead of `size_nw_se`; fonts `DejaVu Sans` / `DejaVu Sans Mono` |
| Launcher / deps | `OpenDub.cmd`, Windows deps | `opendub.sh`; `requirements.txt` with environment markers (`sys_platform`) |
| Config | `opendub-config.json` | same, overridable with `OPENDUB_CONFIG` (WSL testing keeps the Windows config untouched) |
| Runtime knobs | — | `OPENDUB_TTS_PORT` (default 8081), `OPENDUB_TTS_HOST` (client host override; binding becomes `0.0.0.0`) |

New files: `scripts/pulse.py` (PulseAudio backend), `opendub.sh` (Linux launcher),
`requirements.txt` markers. `opendub.pyw` gained `IS_WIN`/`IS_LINUX`/`IS_WSL` branches, a
`_VadChunker` class shared by all capture paths, and a guarded tkinter import so the engine
can run headlessly without Tk.

## WSL test bed (what had to be provided user-level; no sudo)

All under `~/.local` or the mounted Windows drive (for example `/mnt/d`):

```bash
# Python ML stack (GPU): faster-whisper 1.2.1, ctranslate2 4.9.5, av 13.1.0 (pinned),
# numpy/scipy, nvidia-cublas-cu12, nvidia-cudnn-cu12, nvidia-cuda-nvrtc-cu12
python3 -m pip install --user --break-system-packages faster-whisper numpy scipy \
    nvidia-cublas-cu12 nvidia-cudnn-cu12 nvidia-cuda-nvrtc-cu12 "av==13.1.0"

# llama.cpp Linux CUDA 13.5 build + matching cudart (extracted on the Windows side to
# <app-dir>/llama-cpp-linux/{llama-server,libggml-cuda.so,...,cudart/})
#   llama-b13705-bin-ubuntu-cuda-13.5-x64.tar.gz          (227.6 MB)
#   cudart-llama-b13705-bin-ubuntu-cuda-13.5-x64.tar.gz   (444 MB extracted; libcudart/cublas/cublasLt .so.13)

# PulseAudio CLI tools + deps, user-extracted from .debs to ~/.local/opt/wslpulse/root
# (pulseaudio-utils, libpulse0, libasyncns0, libsndfile1, libvorbis*, libopus0, libogg0,
#  libmp3lame0, libflac12t64, libmpg123-0t64)  -> pactl / pacat / parec
#   scripts/pulse.py finds them automatically via ~/.local/opt/wslpulse/root

# Tk/Tcl for the visible GUI (python3-tk, libtk8.6, libtcl8.6, tcl8.6, tk8.6,
#  tk8.6-blt2.5, libxft2, libxss1 -> ~/.local/opt/wslpulse/root, _tkinter.so in tkmods/)

# Live-stream source for testing: yt-dlp (pip --user) + BtbN static ffmpeg
#  (ffmpeg-master-latest-linux64-gpl.tar.xz; the johnvansickle 7.0.2 static build segfaults
#   fetching googlevideo HTTPS segments)
```

Environment the app needs in WSL (what `tmp/wsl_opendub_gui.sh` sets):

```bash
APP_DIR=/path/to/OpenDub
ROOT=$HOME/.local/opt/wslpulse/root
export LD_LIBRARY_PATH="$ROOT/usr/lib:$ROOT/usr/lib/x86_64-linux-gnu:$ROOT/usr/lib/x86_64-linux-gnu/pulseaudio"
export PYTHONPATH="$ROOT/tkmods:$ROOT/usr/lib/python3.12"
export TCL_LIBRARY="$ROOT/usr/share/tcltk/tcl8.6" TK_LIBRARY="$ROOT/usr/share/tcltk/tk8.6"
export HF_HOME=/mnt/c/Users/<you>/.cache/huggingface      # reuse the Windows HF cache
export OPENDUB_CONFIG="$APP_DIR/tmp/opendub-config-linux.json"
cd "$APP_DIR" && python3 opendub.pyw
```

The app itself auto-detects WSL (`/proc/version`, `/mnt/wslg/PulseServer`), picks the WSL
interface IP (`hostname -I`) as `TTS_HOST`, binds llama-server to `0.0.0.0`, sets
`PULSE_SERVER=unix:/mnt/wslg/PulseServer`, and (when `HF_HOME` is unset) reuses
`/mnt/c/Users/*/.cache/huggingface`.

## Test A — live stream playing inside WSL (audio source)

```bash
FF=/path/to/ffmpeg/bin/ffmpeg
M3U8=$(~/.local/bin/yt-dlp --no-warnings --no-playlist -f 234 -g "https://www.youtube.com/watch?v=oIuWBQeglfs" | tail -1)
"$FF" -hide_banner -loglevel error -i "$M3U8" -vn -ac 2 -ar 44100 -f s16le -acodec pcm_s16le pipe:1 \
  | pacat --playback --raw --format=s16le --rate=44100 --channels=2 --device=RDPSink &
parec --device=RDPSink.monitor --format=s16le --rate=44100 --channels=2 --raw > cap.raw
```

Observed: `RDPSink` RUNNING; 15 s capture = 2,801,120 bytes, mean −29.1 dB / max −11.9 dB;
`faster-whisper large-v3` on the capture: `lang=ar prob=1.00` (AlMayadeen Live, Arabic),
correct transcript; `task="translate"`: “The Kuwaiti Brotherhood is in a difficult position,
to be clear. Why? Iran is in a difficult position…” in 1.2 s.

## Test B — headless engine, System loopback mode (`--pulse` monitor capture)

`tmp/wsl_engine_test.py loopback 50`: starts the live stream into `RDPSink`, starts
`TTSServer.ensure()`, builds `DubEngine` with `capture_mode="loopback"`,
`capture="RDP Sink [Monitor]"`, `output="RDP Sink"`, `lang="AUTO"`, then stops after 50 s.
Run with `env -u LD_LIBRARY_PATH` to prove the CUDA preload works without a toolkit env.

Result (excerpt):
```
TTS server ready=True in 14.3s (url http://169.254.83.107:8081)
ENG playback: RDP Sink (48000 Hz)
ENG capturing: RDP Sink [Monitor] (RDPSink.monitor, 16 kHz mono)
ENG chunk 5.0s ... chunk 3.0s
ENG whisper large-v3 loaded on cuda/float16 in 14.1s
ENG auto language detected: ar (locked for this session)
ENG in 5.0s → text 0.6s → tts 1.7s | This Iranian military is allowed, but in coordination with the United States.
ENG in 3.0s → text 0.2s → tts 0.4s | Why does Iran say this?
...
sink-inputs during run: [('LiveStream', 660, 1), ('OpenDub dub', 724, 1)]
sink-inputs after stop: [('LiveStream', 660)]
```

CPU: `whisper large-v3` on GPU (`cuda/float16`), 0.2–0.6 s translation per 3–5 s chunk,
0.3–1.0 s TTS per chunk (first TTS call 1.7 s warm-up). Dub audio is played via
`pacat` to `RDPSink` (“OpenDub dub” sink-input) and removed on stop.

Note (by design, same as Windows System-loopback mode): while the dub is playing the capture
skips input (`playing` event) so the dub is not re-captured; long dubs therefore drop the
source audio during their playback. App mode avoids this (the app's mix is captured from the
silent sink while the dub plays elsewhere).

## Test C — headless engine, App (Mute and Dub Over) mode

`tmp/wsl_engine_test.py app 60`: target PID = the live stream's `pacat` process (found via
`pactl -f json list sink-inputs`, name `LiveStream`); `capture_mode="app"`, `app_pid=<pid>`.

Result (excerpt):
```
app mode target pid 1646 ('LiveStream')
ENG app mode: silent sink 'OpenDub' ready for pid 1646
ENG capturing: muted app mix (OpenDub) (OpenDub.monitor, 16 kHz mono)
ENG playback: RDP Sink (48000 Hz)
ENG app mode: muted 'LiveStream' (pid 1646) → silent sink 'OpenDub'
ENG chunk 3.6s ... chunk 5.0s ...
ENG auto language detected: ar (locked for this session)
ENG in 3.6s → text 0.6s → tts 1.7s | and the obstacles of this siege that Iran is supposed to face.
ENG in 5.0s → text 0.4s → tts 0.8s | Of course, the Lebanese believe that there is a great impact on the American economy.
...
sink-inputs during run: [('LiveStream', 1646, 3), ('OpenDub dub', 1716, 1)]
verify capture (RDPSink.monitor, 14 s): mean_volume -23.4 dB, max_volume -4.5 dB
ENG app mode: original audio restored for 1 stream(s)
sink-inputs after stop: [('LiveStream', 1646)]
sinks after stop: [('RDPSink', 'RUNNING')]
```

Verification that the audible output is the **English dub only** (original muted): whisper on
`tmp/wsl-app-mode-rdpsink.wav` (captured from `RDPSink.monitor` while app mode ran):
`lang=en prob=0.99` — “as a result of this siege. Alright, I won't go too far from this point,
Mr. Shams Al-Wadeen, before I finish. That Iran allows, in coordination with a number of
countries, to pass…” — matches the translated lines above, not the Arabic source.

## Test D — GUI in WSL (WSLg window)

`--selftest` (closes after 4.5 s):
```
SELFTEST server: ◌ TTS server loading…
SELFTEST dark: True | theme: clam
SELFTEST devices: cap=1 out=1 | selected cap='RDP Sink [Monitor]' out='RDP Sink'
SELFTEST log lines: ['20:20:50 starting TTS server (llama-server · Qwen3-TTS 1.7B)…']
```

Detached launch (`tmp/wsl_launch_gui_detached.sh`): `python3 opendub.pyw` stays alive, its
auto-started llama-server listens on `0.0.0.0:8081` (`{"status":"ok"}` via
`http://169.254.83.107:8081/health`), VRAM 4.8 GB. The Tk window appears on the Windows
desktop through WSLg (X11 `DISPLAY=:0`). Close it with the window's ✕ (runs `_on_close` →
stops engine + TTS server) or `pkill -f "python3 opendub.pyw"`; the TTS server is also
cleaned by `atexit`.

## Pitfalls found (and fixes)

1. **WSL mirrored networking**: `127.0.0.1` in WSL reaches Windows listeners; Linux
   listeners on `127.0.0.1` are unreachable (connection hangs). → bind `0.0.0.0`, clients use
   the WSL IP (`hostname -I`, here `169.254.83.107`); ports 8081 (Windows OpenDub server when
   running), 8091/8094 (node) are taken on the Windows side.
2. **CUDA minor mismatch**: llama.cpp b13705 CUDA 13.5 needs the release's cudart 13.5 libs
   first in `LD_LIBRARY_PATH`; WSL's system CUDA 13.1 lacks `cudaLaunchHostFunc_v2` →
   silent CPU fallback.
3. **faster-whisper/CTranslate2 on Linux** do not find pip `nvidia/*/lib` by themselves
   (`Library libcublas.so.12 is not found`), and `av` 19.1.0 breaks faster-whisper 1.2.1
   → pin `av==13.1.0`; preload cudnn/cublas/nvrtc with `ctypes.CDLL(..., RTLD_GLOBAL)`.
4. **`PR_SET_PDEATHSIG` is per-thread**: llama-server started from `_ensure_server`'s worker
   thread was killed as soon as that thread returned (zombie child, UI showed “loading…”).
   → only set it when spawning from the main thread; cleanup via `atexit` + SIGINT/SIGTERM.
5. **`pactl load-module module-null-sink`**: `sink_properties=device.description=OpenDub Silent Sink`
   fails with “Module initialization failed” (args split on spaces) → use `OpenDubSilent`.
6. **Tk cursor `size_nw_se`** is Windows-only → `sizing` on X11.
7. **Static ffmpeg 7.0.2 (johnvansickle)** segfaults fetching googlevideo HTTPS segments
   (local decode fine) → BtbN build works; yt-dlp needs `node` in PATH from
   `/mnt/c/Program Files/nodejs` for YouTube player requests.
8. **WSL cannot capture Windows audio** (no WASAPI/loopback bridge; WSLg's RDP audio bridge
   is down here: `/mnt/wslg/PulseAudioRDPSink` missing). In-WSL testing uses
   `RDPSink` + `RDPSink.monitor` as a self-contained playback/loopback pair. Audibility on
   Windows speakers via WSLg was not verified.
9. **`/tmp` under WSL was wiped mid-session** → keep extracted tools/test assets under
   `~/.local/opt` or the mounted Windows drive.
10. **Config shared folder**: WSL and Windows both see `opendub-config.json`; use
    `OPENDUB_CONFIG` for Linux test runs so the Windows config isn't overwritten.
11. **Root window stayed hidden after the splash on Linux**: Windows shows the main window from
    `_fix_taskbar()` (withdraw + `after(20, deiconify)`), which returns early on Linux →
    `_close_splash()` now calls `deiconify()`/`lift()` on non-Windows.
12. **WSLg window forwarding was broken on this host (not an OpenDub issue)**: the Tk window
    exists in Xwayland (`xwininfo -root -tree` → `0x600081 "OpenDub — Realtime Local Translation & Dubbing" 820x700`),
    but `/mnt/wslg/weston.log` repeats `CreateWndow(): rdp_peer is not initalized`, the Windows
    WSLg client `msrdc.exe /wslg` exits immediately (12 attempts in `/mnt/wslg/stderr.log`, no
    `msrdc` process), and the same happens after `wsl --shutdown` + fresh boot. Consequence: no
    Linux GUI window can appear on the Windows desktop here (same RDP channel that makes WSLg's
    `RDPSink` fail to connect). Visual proof captured from the X server instead:
    `xwd -display :0 -id 0x600081 -out win.xwd` (needs `x11-apps` + `libxkbfile1` extracted) →
    decode with Pillow → `tmp/wsl-gui-window.png` (640×480; Xwayland root is capped because
    Weston has no RDP peer). A real visible window needs a working WSLg (`wsl --update` /
    repair) or an X server on Windows (e.g. VcXsrv with `DISPLAY` pointing at it).

## Not verified in WSL (needs a native Linux desktop)

- real hardware sinks/sources (speakers, monitors, browsers via PipeWire) — WSL only has `RDPSink`/`RDPSource`;
- App-mode stream matching with real apps (Chrome/Firefox `application.process.id`) — tested with `pacat`'s sink-input (`LiveStream`, pid = pacat pid);
- audio/video sync feel vs. a real-time source directly on the speakers;
- Windows regression after the refactor (logic paths are shared via `_VadChunker`, but the Windows build was not re-run in this session).

## Cleanup (later)

- WSL user-level: pip packages (`faster-whisper ctranslate2 av numpy scipy nvidia-* onnxruntime tokenizers protobuf flatbuffers tqdm huggingface_hub yt-dlp`), `~/.local/opt/wslpulse/` (Pulse tools + Tk/Tcl), `~/.local/bin` converter scripts; the WSL VHDX grew ~4 GB (use the standard WSL disk-compaction procedure).
- Windows-side: `tmp/wsl-ffmpeg/`, `tmp/*.sh`, `tmp/wsl_engine_test.py`, `tmp/*.raw`, `tmp/*.wav`, `tmp/opendub-config-linux.json`, `tmp/new_block_capture.txt`.

## Follow-up 2026-12-25 — fixes after the code review (see `docs/FIX-PLAN-2026-12-25.md`)

- **Fresh Linux install fixed**: the in-app downloader (`_extract_tar_strip`) used to skip symlinks; llama.cpp tarballs ship
  `lib*.so` / `lib*.so.1` as symlinks to `lib*.so.1.x`, so a fresh `Setup / Models…` produced a `llama-server` that could not
  load. It now preserves relative symlinks, rejects `..`/absolute members and creates directories. Verified in WSL with the
  real `llama-b13705-bin-ubuntu-x64.tar.gz` (`ldd llama-server` 0 missing, `./llama-server --version` runs) — `tmp/wsl_phase1_tar_test.py`.
  (The original WSL setup above extracted the tarballs by hand with `tar.exe`, which is why this was not caught earlier.)
- Linux servers are spawned through one long-lived spawner thread so `PR_SET_PDEATHSIG` always applies (`_linux_spawn_blocking`).
- Linux playback is paced by an absolute schedule (no double-sleep on `pacat` backpressure).
- Target-language switching is in place (no whisper reload); TTS/translator HTTP calls use a per-thread keep-alive session and
  a per-install `--api-key` (key file `tmp/api_key`, mode 600 on Linux).
- Re-run of the live phases A–F against the fixed build (Phase 1+2, commit `b1ae3ed`): **passed 2026-12-25**
  (`wsl_live_retarget.sh` live rc=0, geometry cases rc=0; log `tmp/wsl_live_retarget_p2.log`). Phase D now
  expects in-place switching: `target language → Spanish — switching live (no restart)`, same engine object,
  `mt_ready` set, ES dub line with `→ mt → tts`; back to English in place with delayed `stopping translator
  server (Hy-MT3)…` → `translator server stopped — VRAM freed`, MT down; idle switch saved with no logs.
  Test script updated (`tmp/wsl_live_retarget_test.py`); servers run with the per-install `--api-key`.

## Follow-up 2026-12-26 — Realtime clone, i18n cards, and portable updater in WSL2

Run in Ubuntu-24.04 (WSL2 mirrored) on `dev`. Temporary scripts lived under `tmp/` and were removed; GUI selftest ran with `auto_server:false` and `OPENDUB_TTS_PORT=18081`.

- `py_compile` of `opendub.pyw`, `scripts/updater.py`, `scripts/release_manifest.py`, `scripts/sync_installed.py`, `scripts/ui_i18n.py`: passed (Python 3.12.3).
- Headless logic: `IS_LINUX`/`IS_WSL` detection (`pa is None`), `DEFAULTS.voice_label = Realtime clone (live speaker)` + first dropdown entry, old `Default voice (bundled)` → Realtime clone alias, `LiveVoiceBook` speech trimming / ~8 s freeze / key isolation / hard-cap freeze, `collapse_repeats` abbreviation-loop regression, full-original + appended notes for Voice/gender/diarization and updates info cards with 10-language translations, `runtime` sync exclusion — all passed.
- Portable updater on Linux paths (`file://` manifest + Linux runtime archive with `runtime.json`): `release_manifest.split_app_assets_zip` / `build_manifest` preflight, `updater.check`/`update` applying app + assets + runtime into `runtime/runtimes/<id>`, keeping previous runtime, preserving config/models, and up-to-date follow-up check — passed. Not a live GitHub HTTPS fetch.
- Launcher `opendub.sh` with fake runtimes: active → `previous.txt` → legacy `runtime/python` → `.venv` precedence passed.
- Pulse system loopback: generated 44.1 kHz stereo tone played to `RDPSink`; `DubEngine._capture_pulse_loopback` logged `capturing: RDP Sink [Monitor] (RDPSink.monitor, 16 kHz mono)` and `chunk 2.7s` (meter max ~0.68); `LiveVoiceBook` built a 2.32 s reference (RMS 0.100, peak 0.171).
- Pulse App mode: `pacat` sink-input moved to the `OpenDub` null sink; logs `app mode: muted 'pacat' (pid …) → silent sink 'OpenDub'`, `capturing: muted app mix (OpenDub) (OpenDub.monitor, 16 kHz mono)`, `chunk 3.0s`; live reference 2.92 s RMS 0.100; no leftover OpenDub modules/sink-inputs after restore.
- GUI WSLg selftest: Tk 8.6.14 root OK with the user-level Tk/Tcl env; `opendub.pyw --selftest` exit 0 with dark theme, devices cap=1 out=1 (`RDP Sink [Monitor]` / `RDP Sink`), expected missing-components and update log lines. Visible window not checked (known WSLg msrdc/weston issue).
- Not covered: real polyvoice diarization (`polyvoice` is not installed in WSL user site), live TTS/MT GPU synthesis (skipped to avoid contending with Windows OpenDub/VRAM), live GitHub HTTPS manifest download.
- Live GPU engine run (installed copy `/mnt/d/AI/Audio/Zen-Audio`, local speech loop into `RDPSink`, `small` CUDA + Qwen3-TTS via WSL `llama-cpp-linux` on port 18081, default **Realtime clone**): TTS ready in 13.4 s; logs `realtime clone: live voice from captured speech`, `chunk 5.0s`, `in 5.0s → text 0.9s → live voice (4.6s) → tts 2.4s`, `realtime clone: live voice locked (8.4s captured speech)`, then `→ live voice (8.4s) → tts 1.3s`; sink-inputs during run included `OpenDub dub` + `TestSpeech`; `RDPSink.monitor` verify capture RMS 0.125; zero error lines. The ad-hoc test script's teardown timed out because it called `killpg` without `start_new_session`; app checks passed and leftover processes/temp were cleaned manually.
- Cleanup: temp scripts/dirs removed on Windows and WSL; no leftover `opendub.pyw`/`llama-server`/`pacat`/`parec` processes or OpenDub Pulse modules.
