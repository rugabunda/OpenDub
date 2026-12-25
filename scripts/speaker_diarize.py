"""speaker_diarize.py — session-level speaker identity across live chunks with polyvoice.

polyvoice (MIT, pip `polyvoice==1.0.0`, ~8.5 MB INT8 models) is an end-to-end offline diarizer:
Pipeline.balanced(models_cache=...).run(samples, 16000) -> {'num_speakers', 'turns': [{start, end,
speaker}]} with speaker numbers local to that call. It exposes no embeddings, so cross-chunk identity
is kept by a per-session "probe" buffer:

    probe = [anchor of speaker 0] + silence gap + [anchor of speaker 1] + ... + gap + [new chunk]

Anchors are short (<= anchor_s) clips cut from the first turn of each session speaker. Diarizing the
probe clusters anchors with the chunk, so the local speaker labels that cover an anchor map back to that
anchor's session speaker id; chunk speakers with no anchor mapping are new session speakers and their
most energetic turn becomes their anchor. All state is in memory for one dubbing session (Start -> Stop).
"""
from __future__ import annotations

import time

import numpy as np

SR = 16000


class SpeakerTracker:
    def __init__(self, models_cache=None, anchor_s: float = 2.0, gap_s: float = 0.4,
                 min_turn_s: float = 0.25, max_speakers: int = 8):
        self.models_cache = models_cache
        self.anchor_s = float(anchor_s)
        self.gap_s = float(gap_s)
        self.min_turn_s = float(min_turn_s)
        self.max_speakers = int(max_speakers)
        self._pipe = None
        self._failed = False
        self.reset()

    # ---- lifecycle ----
    def reset(self):
        self.anchors = []          # [{'sid': int, 'audio': np.float32 array}]
        self.next_sid = 0
        self.last_sid = 0

    def _pipeline(self):
        if self._pipe is not None or self._failed:
            return self._pipe
        try:
            import polyvoice
            kwargs = {}
            if self.models_cache:
                kwargs["models_cache"] = str(self.models_cache)
            self._pipe = polyvoice.Pipeline.balanced(**kwargs)
        except Exception:
            self._failed = True
        return self._pipe

    def available(self) -> bool:
        return self._pipeline() is not None

    # ---- diarization ----
    def assign(self, audio, sr: int = SR):
        """Assign the chunk to a session speaker.
        Returns dict: speaker (session id, 0-based), is_new, known (False if diarization failed/empty),
        anchor (np.float32 clip used as the speaker anchor, only when is_new), time (s), probe_s,
        turns (chunk-local [{start, end, speaker}] with session ids). None only if the pipeline is
        unavailable."""
        t0 = time.time()
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        if sr != SR and sr > 0:
            from scipy.signal import resample_poly
            from math import gcd
            g = gcd(int(sr), SR)
            audio = resample_poly(audio, SR // g, int(sr) // g).astype(np.float32)
        pipe = self._pipeline()
        if pipe is None:
            return None
        dur = audio.size / float(SR)
        if dur < self.min_turn_s:
            return {"speaker": self.last_sid, "is_new": False, "known": False, "anchor": None,
                    "time": time.time() - t0, "probe_s": dur, "turns": []}

        gap = np.zeros(int(self.gap_s * SR), dtype=np.float32)
        parts, ranges, total = [], [], 0
        for a in self.anchors:
            au = a["audio"]
            if au.size == 0:
                continue
            parts.append(au)
            ranges.append((total, total + au.size, a["sid"]))
            total += au.size
            parts.append(gap)
            total += gap.size
        chunk_start = total
        parts.append(audio)
        probe = np.concatenate(parts) if len(parts) > 1 else audio

        try:
            res = pipe.run(probe.tolist(), SR)
        except Exception:
            self._failed = True
            return None
        turns = []
        for t in (res or {}).get("turns") or []:
            try:
                turns.append((float(t["start"]), float(t["end"]), int(t["speaker"])))
            except Exception:
                continue
        chunk_end = chunk_start + audio.size

        def _overlap(a0, a1, b0, b1):
            return max(0.0, min(a1, b1) - max(a0, b0))

        # 1) anchors -> local speaker labels => local -> session id
        local_to_sid = {}
        anchor_best = {}
        for r0, r1, sid in ranges:
            best, best_ov = None, 0.0
            for ts, te, lab in turns:
                ov = _overlap(r0, r1, ts * SR, te * SR)
                if ov > best_ov:
                    best, best_ov = lab, ov
            if best is not None and best_ov > 0.0:
                anchor_best[sid] = best
        for sid, lab in anchor_best.items():
            local_to_sid.setdefault(lab, sid)

        # 2) chunk turns: speech time per local speaker
        per_local = {}
        local_turns = {}
        for ts, te, lab in turns:
            ov = _overlap(chunk_start, chunk_end, ts * SR, te * SR)
            if ov <= 0.0:
                continue
            per_local[lab] = per_local.get(lab, 0.0) + ov
            rs = max(0, int(round(ts * SR - chunk_start)))
            re_ = min(audio.size, int(round(te * SR - chunk_start)))
            if re_ > rs:
                local_turns.setdefault(lab, []).append((rs, re_))
        if not per_local:
            # no speech found in the chunk: keep the previous speaker (nothing to learn)
            return {"speaker": self.last_sid, "is_new": False, "known": False, "anchor": None,
                    "time": time.time() - t0, "probe_s": probe.size / float(SR), "turns": []}

        # 3) new speakers = chunk-local labels without an anchor mapping, by descending speech time
        new_labels = sorted((lab for lab in per_local if lab not in local_to_sid),
                            key=lambda lab: -per_local[lab])
        new_info = {}
        for lab in new_labels:
            if self.next_sid >= self.max_speakers:
                sid = 0                      # overflow: fold into speaker 1 (keeps voice mapping stable)
                local_to_sid[lab] = sid
                continue
            sid = self.next_sid
            self.next_sid += 1
            local_to_sid[lab] = sid
            # anchor: the longest turn of this local speaker in the chunk, trimmed to anchor_s
            rs, re_ = max(local_turns.get(lab, [(0, min(audio.size, int(self.anchor_s * SR)))]),
                          key=lambda ab: ab[1] - ab[0])
            seg = audio[rs:re_]
            max_n = int(self.anchor_s * SR)
            if seg.size > max_n:
                seg = seg[:max_n]
            anchor = None
            if seg.size >= int(self.min_turn_s * SR):
                anchor = seg.astype(np.float32).copy()
                self.anchors.append({"sid": sid, "audio": anchor})
            new_info[sid] = anchor

        # 4) dominant session speaker of the chunk
        dom_local = max(per_local, key=lambda lab: per_local[lab])
        sid = local_to_sid[dom_local]
        self.last_sid = sid
        out_turns = []
        for ts, te, lab in turns:
            if _overlap(chunk_start, chunk_end, ts * SR, te * SR) <= 0.0:
                continue
            out_turns.append({"start": max(0.0, (ts * SR - chunk_start) / SR),
                              "end": min(dur, (te * SR - chunk_start) / SR),
                              "speaker": local_to_sid.get(lab, sid)})
        return {"speaker": sid, "is_new": sid in new_info, "known": True,
                "anchor": new_info.get(sid), "time": time.time() - t0,
                "probe_s": probe.size / float(SR), "turns": out_turns}
