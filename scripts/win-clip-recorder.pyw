#!/usr/bin/env python
# win-clip-recorder.pyw — OpenDub demo clip recorder for Windows.
#
# Shows a movable / resizable transparent border box. Put it over the OpenDub window, click
# "● Record" and it hides itself, records the region for N seconds (default 20) and saves an
# H.264/AAC MP4 (pixel-perfect region, 12 fps) with the mixed WASAPI loopback audio of the
# Realtek speakers (the dub) and Voicemeeter Input (the parked original).
#
#   pythonw scripts\win-clip-recorder.pyw                      interactive border box
#   python  scripts\win-clip-recorder.pyw --test x,y,w,h,secs[,out]   headless pipeline test
#
# Requires: ffmpeg on PATH (or imageio-ffmpeg), mss, numpy, pyaudiowpatch (+scipy for resampling).
import os
import shutil
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "tmp"
FPS = 12
SR = 48000
DEFAULT_SECONDS = 20.0
AUDIO_HINTS = ("Speakers (Realtek", "Voicemeeter Input")   # loopback sources that get mixed
CHROMA = "#010203"         # transparent-color key for the box interior
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)     # never show an ffmpeg console window


def find_ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def clip_sources():
    """[(idx, name, rate, channels)] — loopback devices whose audio is mixed into the clip."""
    import pyaudiowpatch as pa
    p = pa.PyAudio()
    out = []
    try:
        for d in p.get_loopback_device_info_generator():
            if any(h in d["name"] for h in AUDIO_HINTS):
                out.append((d["index"], d["name"], int(d["defaultSampleRate"]), int(d["maxInputChannels"])))
    finally:
        p.terminate()
    return out


class AudioRecorder:
    def __init__(self, devices):
        self.devices = devices
        self.chunks = {i: [] for i, *_ in devices}
        self.stop_ev = threading.Event()
        self.threads = []
        self._pa = None
        self.error = None

    def start(self):
        import pyaudiowpatch as pa
        self._pa = pa.PyAudio()
        for idx, name, sr, ch in self.devices:
            try:
                s = self._pa.open(format=pa.paFloat32, channels=ch, rate=sr, input=True,
                                  input_device_index=idx, frames_per_buffer=1024)
            except Exception as e:
                self.error = f"{name}: {e}"
                continue
            t = threading.Thread(target=self._reader, args=(s, idx), daemon=True)
            t.start()
            self.threads.append((t, s))

    def _reader(self, s, idx):
        try:
            while not self.stop_ev.is_set():
                raw = s.read(1024, exception_on_overflow=False)
                self.chunks[idx].append(raw)
        except Exception as e:
            self.error = e

    def stop(self):
        self.stop_ev.set()
        for t, s in self.threads:
            t.join(timeout=2.0)
            try:
                s.stop_stream()
                s.close()
            except Exception:
                pass
        if self._pa is not None:
            try:
                self._pa.terminate()
            except Exception:
                pass

    def mixed_wav(self, path):
        """Sum recorded loopbacks (float32) -> 48 kHz stereo s16 WAV. Returns duration (s)."""
        mix = None
        for idx, name, sr, ch in self.devices:
            parts = self.chunks.get(idx) or []
            if not parts:
                continue
            x = np.frombuffer(b"".join(parts), dtype=np.float32)
            n = len(x) // ch
            if n == 0:
                continue
            x = x[:n * ch].reshape(n, ch).astype(np.float32)
            if ch == 1:
                x = np.repeat(x, 2, axis=1)
            elif ch > 2:
                x = x[:, :2]
            if sr != SR:
                from scipy.signal import resample_poly
                x = resample_poly(x, SR, sr, axis=0).astype(np.float32)
            if mix is None:
                mix = x.copy()
            else:
                m = min(len(mix), len(x))
                mix = mix[:m] + x[:m]
        if mix is None:
            mix = np.zeros((int(SR * 0.5), 2), np.float32)
        peak = float(np.abs(mix).max()) if len(mix) else 0.0
        if peak > 0.98:
            mix = mix * (0.98 / peak)
        pcm = (np.clip(mix, -1.0, 1.0) * 32767.0).astype(np.int16)
        w = wave.open(str(path), "wb")
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
        w.close()
        return len(pcm) / float(SR)


def record_region(x, y, w, h, seconds, out_path):
    """Record screen region (x, y, w, h) for `seconds` + mixed loopback audio -> MP4."""
    import mss
    ff = find_ffmpeg()
    if not ff:
        raise RuntimeError("ffmpeg not found (install ffmpeg or imageio-ffmpeg)")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(exist_ok=True)
    x, y, w, h = int(x), int(y), max(16, int(w)), max(16, int(h))
    w -= w % 2
    h -= h % 2
    v_tmp = OUT_DIR / (out_path.stem + ".video.mp4")
    a_wav = OUT_DIR / (out_path.stem + ".audio.wav")

    devices = clip_sources()
    if not devices:
        raise RuntimeError("no loopback audio devices found (Realtek Speakers / Voicemeeter Input)")
    rec = AudioRecorder(devices)
    rec.start()
    enc = subprocess.Popen(
        [ff, "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgra",
         "-s", f"{w}x{h}", "-r", str(FPS), "-i", "pipe:0", "-an",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
         "-movflags", "+faststart", str(v_tmp)],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        creationflags=NO_WINDOW)
    t0 = time.time()
    frames = 0
    try:
        with (mss.MSS() if hasattr(mss, "MSS") else mss.mss()) as sct:
            mon = {"left": x, "top": y, "width": w, "height": h}
            while True:
                t = time.time() - t0
                if t >= seconds:
                    break
                shot = sct.grab(mon)
                data = shot.bgra if hasattr(shot, "bgra") else bytes(shot.raw)
                enc.stdin.write(data)
                frames += 1
                dt = (t0 + frames / float(FPS)) - time.time()
                if dt > 0:
                    time.sleep(dt)
    finally:
        try:
            enc.stdin.close()
        except Exception:
            pass
        enc.wait(timeout=90)
        rec.stop()
    if enc.returncode != 0 or not v_tmp.exists():
        raise RuntimeError(f"video encode failed (ffmpeg exit {enc.returncode})")
    adur = rec.mixed_wav(a_wav)
    r = subprocess.run(
        [ff, "-y", "-hide_banner", "-loglevel", "error", "-i", str(v_tmp), "-i", str(a_wav),
         "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "160k",
         "-shortest", "-movflags", "+faststart", str(out_path)],
        capture_output=True, text=True, timeout=120, creationflags=NO_WINDOW)
    if r.returncode != 0:
        raise RuntimeError("mux failed: " + (r.stderr or "")[-300:])
    for p in (v_tmp, a_wav):
        try:
            p.unlink()
        except Exception:
            pass
    return out_path, frames, adur


# ------------------------------------------------------------------------- GUI border box
def run_gui():
    import tkinter as tk
    from tkinter import ttk
    import os

    root = tk.Tk()
    root.overrideredirect(True)
    try:
        root.attributes("-topmost", True)
    except Exception:
        pass
    try:
        root.attributes("-transparentcolor", CHROMA)
    except Exception:
        pass
    root.configure(bg=CHROMA)
    W, H = 860, 730
    sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
    root.geometry(f"{W}x{H}+{max(0, (sw - W) // 2)}+{max(0, (sh - H) // 2)}")
    cv = tk.Canvas(root, bg=CHROMA, highlightthickness=0, bd=0)
    cv.pack(fill="both", expand=True)

    def draw_border(*_):
        cv.delete("frame")
        w, h = cv.winfo_width(), cv.winfo_height()
        cv.create_rectangle(2, 2, w - 3, h - 3, outline="#22d3ee", width=4, tags="frame")
        for (cx, cy) in ((2, 2), (w - 3, 2), (2, h - 3), (w - 3, h - 3)):
            cv.create_rectangle(cx - 5, cy - 5, cx + 5, cy + 5, fill="#22d3ee", outline="", tags="frame")

    cv.bind("<Configure>", draw_border)

    # toolbar (opaque) at the bottom inside the box
    bar = tk.Frame(root, bg="#14161c", highlightbackground="#22d3ee", highlightthickness=1)
    bar.place(relx=0.0, rely=1.0, anchor="sw", relwidth=1.0)
    status = tk.Label(bar, text="Drag border or bar to move  ·  grip ◢ to resize  ·  place the box over the window, then Record",
                      bg="#14161c", fg="#cbd5e1", anchor="w", font=("Segoe UI", 9))
    status.pack(side="left", padx=10, pady=7)
    grip = tk.Label(bar, text="◢", bg="#14161c", fg="#cbd5e1", cursor="size_nw_se", font=("Segoe UI", 11))
    grip.pack(side="right", padx=(4, 8), pady=4)
    spin = tk.Spinbox(bar, from_=3, to=120, increment=1, width=3, justify="center", font=("Segoe UI", 10))
    spin.delete(0, "end")
    spin.insert(0, str(int(DEFAULT_SECONDS)))
    spin.pack(side="right", padx=(2, 2), pady=6)
    tk.Label(bar, text="sec", bg="#14161c", fg="#94a3b8", font=("Segoe UI", 9)).pack(side="right")
    btn_close = tk.Button(bar, text="✕", command=root.destroy, bg="#2a2f3a", fg="#e5e7eb", relief="flat",
                          activebackground="#3a4150", activeforeground="#ffffff", font=("Segoe UI", 10, "bold"),
                          width=2, cursor="hand2")
    btn_close.pack(side="right", padx=(4, 4), pady=6)
    btn_rec = tk.Button(bar, text="● Record", command=lambda: on_record(), bg="#16a34a", fg="#ffffff", relief="flat",
                        activebackground="#15803d", activeforeground="#ffffff", font=("Segoe UI", 10, "bold"),
                        padx=14, cursor="hand2")
    btn_rec.pack(side="right", padx=(4, 4), pady=6)

    state = {"drag": None, "resize": None, "busy": False, "result": None, "error": None}

    def start_drag(e):
        state["drag"] = (e.x_root - root.winfo_rootx(), e.y_root - root.winfo_rooty())

    def do_drag(e):
        if state["drag"]:
            dx, dy = state["drag"]
            root.geometry(f"+{e.x_root - dx}+{e.y_root - dy}")

    def start_resize(e):
        state["resize"] = (e.x_root, e.y_root, root.winfo_width(), root.winfo_height())

    def do_resize(e):
        if state["resize"]:
            x0, y0, w0, h0 = state["resize"]
            w = max(240, w0 + e.x_root - x0)
            h = max(180, h0 + e.y_root - y0)
            root.geometry(f"{w}x{h}")

    for wdg in (cv, bar, status):
        wdg.bind("<ButtonPress-1>", start_drag)
        wdg.bind("<B1-Motion>", do_drag)
    grip.bind("<ButtonPress-1>", start_resize)
    grip.bind("<B1-Motion>", do_resize)
    root.bind("<Escape>", lambda e: root.destroy())

    def poll():
        if state["result"] is not None or state["error"] is not None:
            root.deiconify()
            state["busy"] = False
            btn_rec.config(state="normal", text="● Record")
            if state["error"]:
                status.config(text="Recording failed: " + str(state["error"])[:120], fg="#f87171")
            else:
                path = state["result"]
                status.config(text=f"Saved: {path}", fg="#4ade80")
                try:
                    os.startfile(str(path))
                except Exception:
                    pass
            return
        root.after(200, poll)

    def on_record():
        if state["busy"]:
            return
        try:
            secs = float(spin.get())
        except Exception:
            secs = DEFAULT_SECONDS
        state["busy"] = True
        state["result"] = None
        state["error"] = None
        x, y, w, h = root.winfo_rootx(), root.winfo_rooty(), root.winfo_width(), root.winfo_height()
        # the cyanish 4 px border is part of the box — exclude it
        x, y, w, h = x + 4, y + 4, w - 8, h - 8
        out = OUT_DIR / time.strftime("opendub-clip-%Y%m%d-%H%M%S.mp4")
        root.withdraw()
        btn_rec.config(state="disabled", text="recording…")

        def work():
            try:
                time.sleep(0.35)   # let the box disappear from the screen first
                path, frames, adur = record_region(x, y, w, h, secs, out)
                print(f"clip saved: {path} | {frames} frames | audio {adur:.1f}s", flush=True)
                state["result"] = str(path)
            except Exception as e:
                state["error"] = e

        threading.Thread(target=work, daemon=True).start()
        root.after(200, poll)

    root.after(50, draw_border)
    root.mainloop()


def main():
    args = sys.argv[1:]
    if args and args[0] == "--test":
        spec = args[1] if len(args) > 1 else "0,0,400,300,3"
        parts = spec.split(",")
        x, y, w, h, secs = (int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3]), float(parts[4]))
        out = Path(parts[5]) if len(parts) > 5 else (OUT_DIR / "rec-test.mp4")
        t0 = time.time()
        path, frames, adur = record_region(x, y, w, h, secs, out)
        print(f"OK {path} | frames {frames} | video {frames / FPS:.1f}s | audio {adur:.1f}s | took {time.time() - t0:.1f}s")
        return
    run_gui()


if __name__ == "__main__":
    main()
