# Draft release notes — next release (not yet published)

**Status:** working notes accumulated on `dev`; edit/prune before tagging. Latest published release is `v0.1.1`.

## Realtime clone (live speaker)

- New default **Voice** option **Realtime clone (live speaker)** clones the actual speaker from live captured audio instead of a saved clip.
- The previous built-in voice is renamed **Bundled voice (reference clip)** and remains selectable; configs that saved the old `Default voice (bundled)` selection move to Realtime clone on first load.
- Builds a per-session reference from speech-active audio only: VAD silence/pauses are trimmed, whole utterances are joined with short fades and silence gaps, level is normalized, and the profile grows to about 8 s (10 s speech hard cap) and then freezes for stable timbre.
- Works with **Different voice per speaker (diarization)**: one live profile per tracked speaker (up to 8 speakers; extra speakers fold into speaker 1). Chunks whose speaker cannot be identified reuse the previous live voice instead of updating speaker profiles, and profiles are namespaced per mode so toggling diarization cannot mix voices. With diarization off, one shared live profile follows the capture.
- Gender classification is skipped in this mode (**Match voice to speaker gender** is disabled): the dub follows the speaker's own live timbre, removing bank-voice gender misclassification/wobble.
- **Preview voice** does not synthesize for realtime clone; it explains there is no clip to preview yet.
- Each chunk log shows the active live reference (`→ live spk 1 (6.2s)`, `→ live voice (4.1s)`), and profiles log once when locked.

### Cost and efficiency

- The live profile itself adds little per-chunk work: gender classification is skipped (roughly **5 ms/chunk** saved), reference encoding is cached once the profile locks, and `/tts` already carried a similarly sized reference clip for preset voices, so TTS cost is unchanged.
- With **Different voice per speaker (diarization)** on, polyvoice adds about **0.4–0.6 s CPU per 4 s chunk** on the critical path before TTS (measured on a 12-core desktop). With diarization off (one shared live profile), realtime clone is the lowest-latency voice mode.
- Memory for up to 8 live profiles is about **4 MB**.

## Loop guard fix

- `collapse_repeats` now collapses repeated consecutive sentence blocks anywhere after an intro, including sentences split by abbreviations or decimals (e.g. Whisper looping “The game is called Super Mario Bros. 3D.”), so repeated sentences are not dubbed multiple times.
