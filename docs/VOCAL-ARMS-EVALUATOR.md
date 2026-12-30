# Phase C vocal-stem Arms A–E evaluator — runner guide

Two scripts implement the Phase C cache + evaluation path. Neither modifies `BASELINE_POLICIES` or any default app config, and neither kills OpenDub processes.

- `scripts/cache_vocal_stems.py` — builds aligned CPU vocal-stem WAV + JSON index (`StemStreamer`, one Demucs pass per 7.8 s window, 5.85 s hop). Refuses to run while OpenDub is live if CPU threads > 2.
- `scripts/evaluate_vocal_arms.py` — evaluates Arms A–E on exact consecutive merged chunks of capture streams with shared `TextGuardState` and `LanguageState`.

## Arms

Base policy comes from config `policy` (default `B7` for Phase C comparability; pass `--policy B8` to test with the current label guard on).

| Arm | Behavior |
|---|---|
| **A** | Mix control: base policy on mix combined audio (`overlap + base`); normal `LanguageState` + `TextGuardState`. Always the pairwise reference. |
| **B** | Diagnostic negative control: `min_speech_s` overrides (`0.5`/`0.0`), **dev split only**; outside target split it simulates base policy so holdout state stays populated. Never for promotion. |
| **C** | Vocal-VAD gate: passes `speech_s = vocal_vad_s` (Silero VAD on the chunk's base vocal stem) to `transcribe_with_policy`; Whisper still transcribes the **mix** audio and keeps base confidence/retry profiles. |
| **D** | Gated vocal-stem fallback: only when mix skipped low-VAD **or** returned empty after retry, and `vocal_vad_s >= v_min` and `vocal_vad_s / base_dur_s >= r_min`. Runs Whisper `transcribe` on aligned vocal-stem audio (`overlap vocal tail + base vocal`) with `min_speech_s=0` (outer gate already applied) and stricter `logprob_floor`. Post-ASR guards still run. |
| **E** | Cross-view: Arm D fallback candidate is used only when its token F1 with a **gate-open unfiltered mix decode** on the same chunk reaches `cross_f1`; otherwise original mix result is kept. Mix-open uses `vad_filter=False`, `confidence_gate=False`, `min_speech_s=0`, `retry_enabled=False` (configurable under `mix_open`). |

Default sweep grids match `docs/REFINEMENT-PLAN-2026-12-29.md` Phase C: `v_min ∈ {1.0, 1.5}`, `r_min ∈ {0.15, 0.20, 0.25}`, `floors ∈ {-1.35, -1.25}`, `cross_f1 ∈ {0.4, 0.5, 0.6}` (D: 12 combinations, E: 36 combinations). CLI flags `--v-mins`, `--r-mins`, `--floors`, `--cross-f1` override these.

## Parity and caching guarantees

- Whisper model calls go through `DecodeCacheWhisper`. Only raw model `transcribe` / `detect_language` outputs are cached by audio hash + exact call kwargs. `transcribe_with_policy` (confidence gates, retries, `on_first_info`), `LanguageState`, and `TextGuardState` execute **fresh on every arm and every chunk**.
- `LanguageState` advances **once per chunk**: main mix call passes `on_first_info`; vocal fallback receives it only when mix skipped precheck (so mix made no Whisper first pass); cross-view mix-open never passes `on_first_info`.
- Overlap ring buffer commits **mix** combined audio (same sample indices as the vocal stem overlap tail), so later mix decodes never receive stem-domain overlap samples.
- Frozen policies are untouched (`dataclasses.replace` + deep-copied profile dicts).
- Timings: Arm A runs first with an empty cache and pays real Whisper decode time. Summary `timing.model_calls_wall_s` reports actual time spent in underlying model calls during that arm; later cached arms only spend model time on cache misses. Use `--no-cache` to run completely uncached (much slower).

## Config format

Pass `--config <file>` and `--out <untracked recordings dir>`. Relative paths in the config are resolved **relative to the config file's folder**.

- Top level: `task` (`"transcribe"`), `language` (`"auto"` or `"ar"`, …), `lang_lock` (bool), `policy` (`"B7"` or `"B8"`), `models` (list, e.g. `["large-v3"]`), `device` (`"cuda"` or `"cpu"`), `compute_type` (`"float16"`), `overlap_s` (`0.3`), `collapse_enabled` (`true`), `arms`, `mix_open`, `runs`.
- Each `runs[]` entry:
  - `name` (string), `capture_dir` (capture_stream session folder), `vocal_index` (`*_index.json` from `cache_vocal_stems.py`), `split` (`"dev"` or `"holdout"`), optional `max_seconds` / `start_s` / `end_s` / `limit`.
  - `split_blocks` (optional): list of `{"start_s": ..., "end_s": ..., "split": "holdout"}` to split by contiguous blocks within a capture (matched by chunk start_s; never split inside a chunk).
  - `labels_path` (optional): JSON list or `{"items": [...]}` where each item has `start_s` (or exact `id`) plus optional `end_s`, `tol_s` (default 0.35), `label` (`speech`, `non_speech`, `singing`, `disputed`), `tier` (`tier1` or `proxy`), and optional `reference` (reference transcript for token F1). Unmatched label items are reported in `summary`/result meta (`labels_load.unmatched`), never guessed.

Print a full JSON template:

```bash
python scripts/evaluate_vocal_arms.py --example-config
```

## Ready-to-run local handoff

On this workstation, untracked handoff files live at:

`D:\AI\Audio\Zen-Audio\recordings\vocal-arms-handoff-20261229\`

- `config-dev-live3.json` — **ready now**: live3 full 30 min, full live3 vocal cache already built, split `dev`, base policy `B7`, `large-v3`.
- `config-holdout-live2.json` — live2 holdout config; requires building `recordings/vocal-stems-cache/live2_index.json` first (command in RUNME).
- `labels-template.json` and `RUNME.md` — label format and step-by-step commands for another AI to run smoke, full grids, holdout confirmation, cross-model non-regression, and `--policy B8` checks.

Run scripts from the repo checkout (`D:\C\playpen\.git\OpenDub`) or the installed app's synced scripts after a sync. Output directories must be under untracked `recordings/`.

## Gate / reading the results

1. First run `--dry-run` (zero model/GPU loads; verifies capture PCM SHA against cached vocal index, chunk ranges fit inside cached coverage, labels match). Then run a `--limit 40` smoke run.
2. Full dev sweep on `large-v3`: select candidate settings that reduce speech misses **without** increasing non-speech false dubs or exact-label/CTA insertion rates, and check singing separately. Use `summary.json` aggregate `pairwise_vs_A` (`miss_recovered`, `miss_newly_lost`, `net_miss_recovered`, bootstrap `net_speech_nonempty_rate_gain_95ci`, F1 better/worse) and `non_speech_new_false_dubs`.
3. Cross-model non-regression: run the selected candidate arms on `medium` and `small` (`--models medium,small --arms A,C,D` with the chosen `--v-mins/--r-mins/--floors`). Require no higher non-speech false-dub rate and no net genuine-speech recall loss.
4. **Confirm once** on an untouched holdout config (`--policy` and sweep parameters fixed before looking); never tune on holdout. Also run `--policy B8` check to verify compatibility with the narrow source-label guard.
5. Before any live integration/default switch, pass the separate real-audio 1×-paced `DubEngine` test with shared Demucs and user authorization; never promote from offline metrics alone.
