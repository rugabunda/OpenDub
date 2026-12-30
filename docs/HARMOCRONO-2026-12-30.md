# HarmoChrono live test plan and evaluation (2026-12-30)

Status: rough live testing build. Optional/local-only; default off in repo defaults.
HarmoChrono package installed in the installed app venv (`harmochrono 1.2.0`), models cached at
`models/.cache/harmochrono-hf`. Weights are **CC-BY-NC-SA-4.0** (non-commercial); code Apache-2.0.

## Pre-test backup (revert point)

- Backup time: 2026-12-30 14:45–14:50 local.
- Repo backup branch: `backup/pre-harmochrono-20261230` at **`ccc6758`** (`dev` before integration).
- Archive folder: `D:\AI\Audio\Zen-Audio\recordings\backup-pre-harmochrono-20261230\`
  - `repo-ccc6758.zip` — full tracked repo at the backup commit.
  - `installed-source-snapshot.zip` — installed app source/docs/tests/config snapshot
    (excludes models, recordings, .venv, runtime).
  - `installed-opendub-config.json`, `installed-.opendub-build.json` — config/build snapshot at backup time
    (installed app was `2d8c5d5`, synced 06:21:39).
  - `RESTORE.md` — exact restore steps (graceful close, checkout/reset to backup, sync, relaunch).
- HarmoChrono package and model cache may remain installed after a code revert; switch
  `harmochrono_bed` off or restore the config snapshot.

## Full design response (recorded verbatim from the pre-test answer)

**1. Is HarmoChrono superior here?**
**For real-time music/background separation and dynamics, yes — based on your 40 s clip and the live-stack timings.** On `sep_base_48k` it ran at ~**4.3–4.5 ms per 10 ms hop** on GPU with CUDA Graphs, with **~52.7 ms** algorithmic delay, and fit alongside your live 30B + Whisper stack without hurting it. Demucs is heavier, has much longer pipeline/bed lag, and the bed was the source of stale repeats and handoff seams. Caveat: it’s only proven on one music-rich stereo clip so far, and weights are **CC-BY-NC-SA-4.0** (fine locally/non-commercially; keep optional with that notice).

**2. Best way to use it for better sound/music dynamics**
Use **one HarmoChrono stereo stream**, producing both stems continuously:
- **Music-only:** play the **original stereo app audio** (keeps lyrics intact, avoids stem artifacts), not Demucs.
- **Speech + music / dubbing over music:** play **HarmoChrono’s accompaniment stem** as the background bed. It keeps instruments without vocal bleed competing with your dub voice.
- **Never run original passthrough + accompaniment + Demucs together.** That double/triple layering is the likeliest cause of the 07:01 hollering/echo sound.
- Drive gate decisions from **vocal energy vs accompaniment energy** (ratio + minimum absolute accompaniment level). On phone calls with zero music, accompaniment energy should stay low → no music pass-through. Keep FireRed only as a secondary confirmation, not the solo trigger.
- Use short crossfades (**0.3–0.5 s**) between original music and accompaniment bed; keep **Ramp up music** on entry to soften edges and duck accompaniment to **25%** while dub speech plays.

**3. What to change/disable in the app**
- When HarmoChrono bed mode is active: **skip loading/running Demucs** and disable its CPU/GPU toggles in UI. This removes the ~5 GB RAM (CPU) / ~8 GB VRAM (GPU) cost and Demucs lag.
- For HarmoChrono mode: **bypass the 7.5 s stale-bed hold/freshness logic** — that exists only for Demucs lag. Use a direct crossfade from original music to fresh continuous accompaniment.
- Keep **Vol**, **Bg**, **Ramp up music**, **manual Bypass**, **same-language Bypass**, and **What you Hear** unchanged.
- **Leave Whisper/B8 and Post Silence alone at first** — don’t feed Whisper the separated vocal stem until tested separately.

**4. Best test plan**
1. Capture a **30–60 s source-audio phone-call sample** (input side, not just output recording) plus speech-over-music, pure music, chant/recitation, and fast music↔speech clips.
2. Run offline A/B on identical clips: **current Demucs+FireRed** vs **HarmoChrono accompaniment + stem-ratio gate + original-on-music**.
3. Measure: false original-voice pass-through seconds (phone call target **0**), vocal bleed into bed, handoff delay, simultaneous-layer time (target **0** outside brief crossfade), ms/hop, VRAM/RAM.
4. Then live A/B with **What you Hear** + Verbose logging of vocal/accompaniment levels and gains. Pass criteria: phone voice never leaks raw, Vol/Bg behave cleanly, no hollering/echo, and ms/hop stays under 10 ms consistently.

Suggested next step: build it as a **selectable background mode** (Demucs or HarmoChrono), never both at once.

## Rough live implementation (this build)

- New Engine checkbox `HarmoChrono splitter` + `(i)` card (translated 10 languages), config key
  `harmochrono_bed` default `false`; applies live and persists.
- `scripts/harmochrono_live.py`: `HarmoChronoStream` feeds arbitrary 48 kHz stereo blocks in 10 ms hops
  to `sep_base_48k`; `load_harmochrono_separator()` prefers **GPU FP16 + CUDA Graph**, falls back to
  **CPU INT8 4 threads**; `prepare_ort_gpu_overlay()` activates the app-local onnxruntime-gpu overlay.
- Existing App-mode selected-app 48 kHz stereo passthrough worker now feeds HarmoChrono continuously:
  - **Normal dubbing / speech with music:** plays the **accompaniment stem** at live `Bg` volume,
    ducked to 25% with 0.2 s attack / 0.6 s release while TTS dub is playing; 0.3 s fade-in on entry.
  - **Pass through music / Ramp up music / raw or same-language bypass:** existing original-audio
    layer path is unchanged and takes priority (HC bed is suppressed while layer output is active).
  - **Music-gate early speech exit (HarmoChrono mode only):** after 6 consecutive speech windows
    (~1.5 s, unchanged thresholds) gate exits to dubbing even if music keeps playing, handing off to
    the accompaniment bed; singing alone still holds the original layer.
  - **Demucs paused while HarmoChrono is on:** `_bed_active()` is false, `_bed_worker` does not load/run
    Demucs, and the 7.5 s Demucs handoff hold is disabled.
- Verbose diagnostics: `harmochrono window: vocal X dB / accompaniment Y dB | layer on/off | bed on/off | dub playing/idle`
  every ~2 s, hidden from the default log view and shown in Verbose (stored in session log).
- Startup/worker logs visible: `harmochrono: live splitter ready (sep_base_48k, GPU FP16 + CUDA Graph ...)`
  or CPU fallback / error line. On engine start with this option on, the app prepares the GPU ORT
  overlay before worker threads import onnxruntime.
- Rough-test gaps still open: HarmoChrono bed requires the optional `harmochrono` package in the app
  venv (not bundled/downloaded by Setup); no UI download button yet; no stem-energy gate yet
  (FireRed still decides music pass-through; HarmoChrono energy is logged for evaluation and future
  ratio gate); UI graphics/layout polish and tests around Settings layout still pending; phone-call
  false passthrough and 07:01 echo need live verification with this mode.

## Verification commands

```powershell
$env:CUDA_VISIBLE_DEVICES=''
'D:\AI\Audio\Zen-Audio\.venv\Scripts\python.exe' -X utf8 -m unittest discover -s tests
```

## Immediate test checklist

1. Test pure music with vocals: expect original audio while music gate active, Harmony accompaniment
   under dub if speech starts; no hollering/echo.
2. Test music → speech → music transitions: accompaniment bed under dub, original layer when music only.
3. Test phone-call/no-music: accompaniment should be near silent; if original voice still passes through,
   attach Verbose log + capture source clip for ratio-gate refinement.
4. Test Vol / Bg sliders and What you Hear recording; enable Verbose to collect `harmochrono window`
   vocal/accompaniment dB lines for next tuning pass.
