# live-dub.py - DEV TOOL (standalone CLI; not used by the OpenDub app) - live Arabic -> English dubbing loop
# capture: WASAPI loopback of the default output (the stream audio)
# chunk:   energy VAD (20 ms blocks, silence gap / max segment)
# stt+mt:  faster-whisper (task=translate, language=ar)
# tts:     llama-server /tts (Qwen3-TTS zero-shot clone; speaker_ref + transcript)
# play:    default output (capture is suppressed while playing to avoid self-loop)
#
# usage:
#   D:\AI\miniconda3\python.exe scripts\live-dub.py --ref REF.wav --ref-text "transcript" ^
#       [--server http://127.0.0.1:8081] [--model large-v3] [--lang ar] [--silence 0.5] ^
#       [--maxseg 8] [--seconds 60]
import argparse
import base64
import io
import math
import queue
import threading
import time
import wave

import numpy as np
import pyaudiowpatch as pa
import requests
from scipy.signal import resample_poly


def wav_bytes_to_float(wav_bytes, target_sr):
    w = wave.open(io.BytesIO(wav_bytes), "rb")
    sr, ch, sw, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
    raw = w.readframes(n)
    w.close()
    if sw == 2:
        x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        x = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif sw == 1:
        x = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"unsupported sample width {sw}")
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    if sr != target_sr:
        g = math.gcd(sr, target_sr)
        x = resample_poly(x, target_sr // g, sr // g).astype(np.float32)
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default=None, help="speaker reference clip (recommended: Qwen3-TTS Base has no fixed default voice when omitted)")
    ap.add_argument("--ref-text", default=None, help="transcript of the reference clip (with --ref)")
    ap.add_argument("--server", default="http://127.0.0.1:8081")
    ap.add_argument("--model", default="large-v3")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--compute-type", default="float16")
    ap.add_argument("--lang", default="ar", help="source language (or 'auto')")
    ap.add_argument("--threshold", type=float, default=0.012, help="VAD RMS threshold (16k float)")
    ap.add_argument("--silence", type=float, default=0.5, help="silence gap ending a chunk (s)")
    ap.add_argument("--minseg", type=float, default=0.8)
    ap.add_argument("--maxseg", type=float, default=8.0)
    ap.add_argument("--seconds", type=float, default=0, help="run time (0 = until Ctrl+C)")
    a = ap.parse_args()

    ref_b64 = base64.b64encode(open(a.ref, "rb").read()).decode("ascii") if a.ref else None

    from faster_whisper import WhisperModel
    t0 = time.time()
    wm = WhisperModel(a.model, device=a.device, compute_type=a.compute_type)
    print(f"[init] whisper {a.model} loaded in {time.time() - t0:.1f}s", flush=True)

    p = pa.PyAudio()
    lb = p.get_default_wasapi_loopback()
    in_sr, in_ch = int(lb["defaultSampleRate"]), lb["maxInputChannels"]
    print(f"[init] capture: {lb['name']} ({in_sr} Hz x{in_ch})", flush=True)
    wasapi = p.get_host_api_info_by_type(pa.paWASAPI)["index"]
    out_dev = None
    for i in range(p.get_device_count()):
        d = p.get_device_info_by_index(i)
        if d.get("hostApi") == wasapi and d.get("maxOutputChannels", 0) >= 2 and not d.get("isLoopbackDevice", False) and "Speakers" in d["name"]:
            out_dev = d
    out_sr = int(out_dev["defaultSampleRate"])
    print(f"[init] playback: {out_dev['name']} ({out_sr} Hz x2)", flush=True)

    chunks_q = queue.Queue()   # float32 mono 16k
    audio_q = queue.Queue()    # float32 mono 48k
    stop = threading.Event()
    playing = threading.Event()

    def worker():
        while not stop.is_set():
            try:
                seg = chunks_q.get(timeout=0.2)
            except queue.Empty:
                continue
            if seg is None:
                break
            t1 = time.time()
            segs, info = wm.transcribe(seg, task="translate", language=(None if a.lang == "auto" else a.lang))
            text = " ".join(s.text.strip() for s in segs).strip()
            t2 = time.time()
            if not text:
                print("[stt] (empty)", flush=True)
                continue
            body = {"input": text, "lang": "en"}
            if ref_b64:
                body["speaker_ref_b64"] = ref_b64
                body["speaker_ref_text"] = a.ref_text
            try:
                r = requests.post(a.server + "/tts", json=body, timeout=120)
                if r.status_code != 200:
                    print(f"[tts] HTTP {r.status_code}: {r.text[:200]}", flush=True)
                    continue
            except Exception as e:
                print("[tts] error:", e, flush=True)
                continue
            t3 = time.time()
            audio = wav_bytes_to_float(r.content, out_sr)
            audio_q.put(audio)
            print(f"[dub] in {len(seg) / 16000:.1f}s | stt+mt {t2 - t1:.2f}s | tts {t3 - t2:.2f}s | "
                  f"out {len(audio) / out_sr:.1f}s | {text}", flush=True)

    def player():
        out = p.open(format=pa.paFloat32, channels=2, rate=out_sr, output=True,
                     output_device_index=out_dev["index"], frames_per_buffer=1024)
        while not stop.is_set():
            try:
                au = audio_q.get(timeout=0.2)
            except queue.Empty:
                continue
            if au is None:
                break
            playing.set()
            st = np.repeat(au[:, None], 2, axis=1).astype(np.float32)
            pos = 0
            while pos < len(st) and not stop.is_set():
                out.write(st[pos:pos + 2048].tobytes())
                pos += 2048
            time.sleep(0.05)
            playing.clear()
        out.stop_stream()
        out.close()

    threading.Thread(target=worker, daemon=True).start()
    threading.Thread(target=player, daemon=True).start()

    stream = p.open(format=pa.paFloat32, channels=in_ch, rate=in_sr, input=True,
                    input_device_index=lb["index"], frames_per_buffer=960)
    speech, pre = [], []
    silent_blocks = 0
    run = 0
    in_speech = False
    started = time.time()
    print("[live] listening...", flush=True)
    try:
        while not stop.is_set():
            if a.seconds and time.time() - started > a.seconds:
                break
            raw = stream.read(960, exception_on_overflow=False)  # 20 ms @ 48k
            x = np.frombuffer(raw, dtype=np.float32).reshape(-1, in_ch).mean(axis=1)
            x16 = resample_poly(x, 1, 3).astype(np.float32)
            if playing.is_set():
                speech, pre, in_speech, silent_blocks, run = [], [], False, 0, 0
                continue
            rms = float(np.sqrt(np.mean(x16 ** 2)))
            if not in_speech:
                pre.append(x16)
                if len(pre) > 10:
                    pre.pop(0)
                if rms > a.threshold:
                    run += 1
                    if run >= 3:
                        in_speech = True
                        speech = list(pre)
                        silent_blocks = 0
                else:
                    run = 0
            else:
                speech.append(x16)
                silent_blocks = silent_blocks + 1 if rms < a.threshold else 0
                dur = sum(len(s) for s in speech) / 16000
                if silent_blocks * 0.02 >= a.silence or dur >= a.maxseg:
                    seg = np.concatenate(speech).astype(np.float32)
                    speech, in_speech, silent_blocks, run, pre = [], False, 0, 0, []
                    if dur >= a.minseg:
                        chunks_q.put(seg)
                        print(f"[cap] chunk {len(seg) / 16000:.1f}s queued", flush=True)
    finally:
        stop.set()
        chunks_q.put(None)
        audio_q.put(None)
        stream.stop_stream()
        stream.close()
        time.sleep(0.3)
        try:
            p.terminate()
        except Exception:
            pass


if __name__ == "__main__":
    main()
