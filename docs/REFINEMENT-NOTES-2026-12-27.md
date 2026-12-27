# Whisper refinement notes — 2026-12-27

## Overnight capture
- Debug session: `D:\AI\Audio\Zen-Audio\recordings\debug-20261227-0026` (48 segments, 7 h 59 m, but the last ~3 h are silence after the live page refreshed around 05:25; usable audio ~5 h).
- Tooling: `scripts/capture_stream.py` (segmented WAV + `events.jsonl` flags), `scripts/replay_capture.py` (list/slice clips).

## Refinements validated so far (Whisper `medium`, CUDA `float16`, CUDA only)
- `vad_filter=True` on normal and retry transcription.
- Segment confidence gate: drop when `avg_logprob <= -1.07` or (`no_speech_prob >= 0.85` and `avg_logprob <= -0.9`).
- No-speech retry requires duration-scaled text evidence (`>= max(3, min(16, round(1.2 * seconds)))` alphanumeric chars).
- Generic fuzzy duplicate matching within the last 3 emitted chunks.
- Offline replay on captured clips: known outro hallucinations became empty; genuine quiet clips were preserved after threshold tuning; 40 unit tests pass.

## Cross-model benchmark (22 fixed captured clips: 8 flagged hallucination windows + 14 genuine speech windows)

Old path = original Whisper call + forced retry. New path = VAD filter + confidence gate + retry check. CUDA = `float16`.

| Model / device | Hallucination windows empty (old → new) | Genuine kept (old → new) | Avg old → new per clip |
|---|---|---|---|
| small / CUDA | 0/8 → **6/8** | 14/14 → **14/14** | 0.67 → **0.41 s** |
| medium / CUDA | 0/8 → **7/8** | 14/14 → **14/14** | 0.30 → **0.39 s** |
| large-v3 / CUDA | 0/8 → **6/8** | 14/14 → **14/14** | 0.77 → **0.39 s** |
| small / CPU `int8` | 0/8 → **6/8** | 14/14 → **13/14** | 3.62 → **3.09 s** |

- **Per-model thresholds:** each model has its own profile in `WHISPER_CONFIDENCE_PROFILES` (`scripts/text_guard.py`), to be tuned independently rather than generalized: small uses `logprob_floor=-1.35`; medium/large-v3 currently `-1.07` (same `no_speech_cut=0.85`, `logprob_cut=-0.9`); update each model's profile when its own sweep finds a better sweet spot.
- **Residuals:**
  - `H8` is likely mislabeled: all models return coherent speech about an airport, so the extracted window includes real speech. Excluding it, new path suppresses **6/7** for small/large (H1 leaves short “No”) and **7/7** for medium.
  - small CPU `int8` dropped one genuine clip (`G07`: `no_speech_prob=0.885`, `avg_logprob=-0.965`, rejected by the `0.85/-0.9` rule). Possible follow-up: slightly relax `no_speech_cut` for small CPU (e.g. 0.89) and re-verify.

## Still to verify
- Live test after restarting OpenDub with the new guards and Record output button.
- Different stream/language for generalization.
- CPU `int8` for medium/large-v3 if needed (not benchmarked; much slower).
