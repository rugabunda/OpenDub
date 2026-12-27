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

## TODO — validate per Whisper variant
- Repeat the same captured-clip replay for `small`, `medium`, and `large-v3` (CUDA `float16`), plus CPU `int8` if practical.
- Compare per model: hallucination suppression, false drops of quiet genuine speech, latency/VAD overhead, and `no_speech_prob`/`avg_logprob` distributions.
- Tune thresholds only if model-specific behavior differs; verify on a different stream/language before release.
- Live-test after restarting OpenDub with the new guards and Record output button.
