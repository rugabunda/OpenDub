# Whisper refinement notes — 2026-12-27

## Baseline registry

Each baseline is kept as a dated, named entry so a later one can be compared and chosen without erasing history. Do **not** overwrite old baseline rows; add a new ID (`B2`, …) with its exact settings, dataset, and results.

| ID | Date | Status | Settings | Validation dataset | Result summary | Code reference |
|---|---|---|---|---|---|---|
| **B0** | pre-2026-12-27 | Original baseline (kept for comparison) | No VAD filter; no confidence gate; empty first pass retries once with `no_speech_threshold=1.0`, accepts `>= 2` alnum chars; repetition collapse + last-3 duplicate guard | Captured 5 h Arabic→English clip set (below) | 0/8 flagged hallucination windows empty; 14/14 genuine kept on all tested variants | Pre-refinement commit `266737a` |
| **C1** | 2026-12-27 | Rejected candidate (not a baseline) | Added duration-scaled retry minimum + hardcoded English outro-phrase keys | Early captured probes | Rejected as stream-specific/brittle; phrase lists removed in B1 | `f2fe0fd` (superseded by `57b596e`) |
| **B1** | 2026-12-27 | **Current default baseline** | `vad_filter=True` normal+retry; per-model confidence gate (`WHISPER_CONFIDENCE_PROFILES`: `small` floor `-1.35`, `medium`/`large-v3` floor `-1.07`; reject if `avg_logprob <= floor` or (`no_speech_prob >= 0.85` and `avg_logprob <= -0.9`)); retry requires `>= max(3, min(16, round(1.2 × seconds)))` alnum chars + same gate; fuzzy duplicate within last 3 chunks | 22 fixed clips from capture `debug-20261227-0026` (14 genuine + 8 flagged windows; `H8` later found to contain real speech → 7 usable hallucination windows) | CUDA float16: small 6/8 empty, 14/14 genuine; medium 7/8, 14/14; large-v3 6/8, 14/14. small CPU int8: 6/8, 13/14. Details below | `scripts/text_guard.py`, `opendub.pyw` (`57b596e`→`0ca946c`→`e3639b4`→`d018f28`) |

**Changing or choosing a baseline:** update the explicit per-model profile in `WHISPER_CONFIDENCE_PROFILES` (`scripts/text_guard.py`) and any transcription/guard flags in `opendub.pyw`, run the fixed clip benchmark plus an expanded/held-out set, add a new registry row (and keep older rows/results), and mark which one is current. A future baseline only supersedes B1 if it matches/improves genuine-speech retention while suppressing more hallucinations without overfitting one stream.

## Overnight capture (baseline B1 dataset)
- Debug session: `D:\AI\Audio\Zen-Audio\recordings\debug-20261227-0026` (48 segments, 7 h 59 m; the last ~3 h are silence after the live page refreshed around 05:25; usable audio ~5 h).
- Tooling: `scripts/capture_stream.py` (segmented WAV + `events.jsonl` flags), `scripts/replay_capture.py` (list/slice clips).
- 22 fixed clips: 8 flagged hallucination windows + 14 genuine speech windows, including quiet/borderline cases.

## B1 settings in detail
- `vad_filter=True` on normal and retry transcription (Silero VAD via faster-whisper).
- Segment confidence gate (`accepted_transcript`): reject when `avg_logprob <= logprob_floor` or (`no_speech_prob >= no_speech_cut` and `avg_logprob <= logprob_cut`).
- Per-model profiles in `WHISPER_CONFIDENCE_PROFILES` (`scripts/text_guard.py`), tuned independently (do not assume one threshold fits all):
  - `small`: `no_speech_cut=0.85`, `logprob_cut=-0.9`, `logprob_floor=-1.35`
  - `medium`: `no_speech_cut=0.85`, `logprob_cut=-0.9`, `logprob_floor=-1.07`
  - `large-v3`: `no_speech_cut=0.85`, `logprob_cut=-0.9`, `logprob_floor=-1.07`
- No-speech retry requires duration-scaled text evidence (`>= max(3, min(16, round(1.2 * seconds)))` alphanumeric chars) and the same VAD/confidence checks.
- Generic fuzzy duplicate matching within the last 3 emitted chunks (`is_near_duplicate`, threshold 0.86).
- Unit tests: 41 tests pass (`python -m unittest discover -s tests -v`).

## Cross-model benchmark for B1 vs B0 (22 fixed captured clips)

B0 = original Whisper call + forced retry; B1 = VAD filter + confidence gate + retry check. CUDA = `float16`.

| Model / device | Hallucination windows empty (B0 → B1) | Genuine kept (B0 → B1) | Avg per clip (B0 → B1) |
|---|---|---|---|
| small / CUDA | 0/8 → **6/8** | 14/14 → **14/14** | 0.67 → **0.41 s** |
| medium / CUDA | 0/8 → **7/8** | 14/14 → **14/14** | 0.30 → **0.39 s** |
| large-v3 / CUDA | 0/8 → **6/8** | 14/14 → **14/14** | 0.77 → **0.39 s** |
| small / CPU `int8` | 0/8 → **6/8** | 14/14 → **13/14** | 3.62 → **3.09 s** |

- `H8` is likely mislabeled: all variants return coherent speech about an airport, so that extracted window includes real speech. Excluding it, B1 suppresses **6/7** for small/large (H1 leaves short “No”) and **7/7** for medium.
- small CPU `int8` dropped one genuine clip (`G07`: `no_speech_prob=0.885`, `avg_logprob=-0.965`, rejected by the `0.85/-0.9` rule).
- Tested variants: 3 CUDA float16 model sizes on 22 clips each; 1 CPU int8 variant (`small` only, by design); no other quants or larger sweeps yet.

## Still to verify / next refinements
- Live test after restarting OpenDub with B1 and the Record output button.
- Larger/held-out clip set and a different stream/language before calling B1 a sweet spot or promoting B2.
- CPU path stays `small` int8 only (medium/large CPU not planned); optionally tune small CPU `no_speech_cut` (e.g. 0.89) and re-verify `G07` plus hallucinations.
- Expand labeled clips from the 5 h capture; run per-model threshold sweeps separately and record any new baseline as B2+ in the registry.
