# Audio routing tests for live-dub app design (pyaudiowpatch + pycaw)
# A: capture Speakers loopback while playing a tone to Speakers (baseline)
# B: same with Speakers endpoint MUTED  -> does loopback survive endpoint mute?
# C: play to "Voicemeeter Input" endpoint, capture its loopback (silent sink?)
# D: mute our own process session (per-app mute) -> does Speakers loopback survive?
import os, time, threading
import numpy as np
import pyaudiowpatch as pyaudio

def list_outputs(p):
    for i in range(p.get_device_count()):
        d = p.get_device_info_by_index(i)
        if d.get("maxOutputChannels", 0) > 0 and not d.get("isLoopbackDevice", False):
            api = p.get_host_api_info_by_index(d["hostApi"])["name"]
            print("  out idx", i, "|", d["name"], "| api", api, "| ch", d["maxOutputChannels"], "| rate", int(d["defaultSampleRate"]))

def find_wasapi_output(p, sub):
    wasapi = p.get_host_api_info_by_type(pyaudio.paWASAPI)["index"]
    for i in range(p.get_device_count()):
        d = p.get_device_info_by_index(i)
        if d.get("hostApi") == wasapi and d.get("maxOutputChannels", 0) > 0 and not d.get("isLoopbackDevice", False) and sub.lower() in d["name"].lower():
            return d
    return None

def find_loopback(p, sub):
    for d in p.get_loopback_device_info_generator():
        if sub.lower() in d["name"].lower():
            return d
    return None

def capture_rms(p, dev, seconds=2.0):
    sr = int(dev["defaultSampleRate"]); ch = dev["maxInputChannels"]
    stream = p.open(format=pyaudio.paFloat32, channels=ch, rate=sr, input=True,
                    input_device_index=dev["index"], frames_per_buffer=1024)
    frames = []
    for _ in range(int(sr * seconds / 1024)):
        frames.append(stream.read(1024, exception_on_overflow=False))
    stream.stop_stream(); stream.close()
    data = np.frombuffer(b"".join(frames), dtype=np.float32)
    return float(np.sqrt(np.mean(data ** 2)))

def tone(dev, seconds=1.5, freq=440.0):
    sr = int(dev["defaultSampleRate"]); ch = dev["maxOutputChannels"]
    t = np.arange(int(sr * seconds)) / sr
    w = (0.2 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    if ch > 1:
        w = np.repeat(w[:, None], ch, axis=1).reshape(-1)
    return w.tobytes()

def run_case(label, out_dev, lb_dev, before=None, after=None):
    p = pyaudio.PyAudio()
    if before: before()
    res = {}
    def cap(): res["rms"] = capture_rms(p, lb_dev, 2.0)
    th = threading.Thread(target=cap); th.start()
    time.sleep(0.2)
    stream = p.open(format=pyaudio.paFloat32, channels=out_dev["maxOutputChannels"],
                    rate=int(out_dev["defaultSampleRate"]), output=True,
                    output_device_index=out_dev["index"], frames_per_buffer=1024)
    stream.write(tone(out_dev))
    stream.stop_stream(); stream.close()
    th.join()
    if after: after()
    print(f"{label}: RMS = {res.get('rms', -1):.4f}", flush=True)
    p.terminate()

def endpoint_mute(mute):
    from pycaw.pycaw import AudioUtilities
    vol = AudioUtilities.GetSpeakers().EndpointVolume   # pycaw 20260927: AudioDevice.EndpointVolume
    vol.SetMute(1 if mute else 0, None)
    print("  endpoint mute ->", bool(vol.GetMute()), flush=True)

def session_mute(mute, only_pid=None):
    from pycaw.pycaw import AudioUtilities
    me = only_pid or os.getpid()
    n = 0
    for s in AudioUtilities.GetAllSessions():
        pid = getattr(s, "ProcessId", None)
        if pid is None and getattr(s, "Process", None) is not None:
            pid = s.Process.pid
        if pid == me:
            s.SimpleAudioVolume.SetMute(1 if mute else 0, None)
            n += 1
    print(f"  sessions set mute={mute} for pid {me}: {n}", flush=True)

def case_d(spk_out, spk_lb):
    p = pyaudio.PyAudio()
    out = p.open(format=pyaudio.paFloat32, channels=spk_out["maxOutputChannels"],
                 rate=int(spk_out["defaultSampleRate"]), output=True,
                 output_device_index=spk_out["index"], frames_per_buffer=1024)
    time.sleep(0.6)
    session_mute(True)
    res = {}
    def cap(): res["rms"] = capture_rms(p, spk_lb, 2.0)
    th = threading.Thread(target=cap); th.start(); time.sleep(0.2)
    out.write(tone(spk_out)); th.join()
    session_mute(False)
    out.stop_stream(); out.close(); p.terminate()
    print(f"D our-session MUTED -> Speakers loopback: RMS = {res.get('rms', -1):.4f}", flush=True)

def main():
    p = pyaudio.PyAudio()
    print("OUTPUT devices:"); list_outputs(p)
    wasapi = p.get_host_api_info_by_type(pyaudio.paWASAPI)["index"]
    for i in range(p.get_device_count()):
        d = p.get_device_info_by_index(i)
        if d.get("hostApi") == wasapi and d.get("maxOutputChannels", 0) > 0 and not d.get("isLoopbackDevice", False):
            print("  WASAPI out idx", i, "|", d["name"])
    spk_out = find_wasapi_output(p, "Speakers")
    vmi_out = find_wasapi_output(p, "Voicemeeter Input")
    spk_lb = find_loopback(p, "Speakers"); vmi_lb = find_loopback(p, "Voicemeeter")
    print("speakers out:", spk_out and spk_out["index"], "| vmi out:", vmi_out and vmi_out["index"],
          "| speakers lb:", spk_lb and spk_lb["index"], "| vmi lb:", vmi_lb and vmi_lb["index"])
    p.terminate()

    run_case("A Speakers -> Speakers loopback (baseline)", spk_out, spk_lb)
    try:
        run_case("B Speakers endpoint MUTED -> loopback", spk_out, spk_lb,
                 before=lambda: endpoint_mute(True), after=lambda: endpoint_mute(False))
    except Exception as e:
        print("B failed:", repr(e))
        try: endpoint_mute(False)
        except Exception: pass
    if vmi_out and vmi_lb:
        run_case("C Voicemeeter Input out -> Voicemeeter loopback", vmi_out, vmi_lb)
    else:
        print("C skipped: missing device")
    try:
        case_d(spk_out, spk_lb)
    except Exception as e:
        print("D failed:", repr(e))
        try: session_mute(False)
        except Exception: pass

if __name__ == "__main__":
    main()
