# make_splash_gif.py — renders the OpenDub splash animation as assets/splash.gif
# (same layout / colors / equalizer phase math as the Tk splash in opendub.pyw)
from pathlib import Path
import math
import os
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "assets" / "splash.gif"

W, H = 560, 300
SS = 2  # supersample for crisp text
BG, BORDER = "#14161c", "#2c3a55"
TITLE_C, SUB_C, LOAD_C, BAR_C = "#7cc0ff", "#9aa4b8", "#5c6478", "#3b82f6"

def _pick_fonts():
    candidates = []
    win_dir = os.environ.get("WINDIR") or os.environ.get("SystemRoot")
    if win_dir:
        candidates.append((os.path.join(win_dir, "Fonts", "segoeuib.ttf"),
                           os.path.join(win_dir, "Fonts", "segoeui.ttf")))
    candidates.append(("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                       "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"))
    for bold, regular in candidates:
        if Path(bold).is_file() and Path(regular).is_file():
            return bold, regular
    raise SystemExit("No usable fonts found (expected Segoe UI on Windows or DejaVu Sans on Linux).")

FB, FR = _pick_fonts()
f_title = ImageFont.truetype(FB, 44 * SS)
f_sub = ImageFont.truetype(FR, 16 * SS)
f_load = ImageFont.truetype(FR, 12 * SS)

N = 40  # frames: seamless loop (2*pi / N phase step, matches the Tk 0.16 rad-ish anim)
BAR_N, BAR_W, BAR_GAP = 21, 8, 4
X0 = (W - (BAR_N * BAR_W + (BAR_N - 1) * BAR_GAP)) // 2
BASE = 198

frames = []
for fi in range(N):
    ph = 2 * math.pi * fi / N
    im = Image.new("RGB", (W * SS, H * SS), BG)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W * SS - 1, H * SS - 1], outline=BORDER, width=SS)
    d.text((W * SS // 2, 104 * SS), "OpenDub", font=f_title, fill=TITLE_C, anchor="mm")
    d.text((W * SS // 2, 150 * SS), "Realtime Local Translation & Dubbing", font=f_sub, fill=SUB_C, anchor="mm")
    d.text((W * SS // 2, 240 * SS), "loading…", font=f_load, fill=LOAD_C, anchor="mm")
    for i in range(BAR_N):
        env = 0.35 + 0.65 * math.exp(-((i - BAR_N // 2) / 7.0) ** 2)
        v = (0.12 + 0.88 * abs(math.sin(ph + i * 0.45))) * env
        h = 4 + 36 * v
        x = (X0 + i * (BAR_W + BAR_GAP)) * SS
        d.rectangle([x, (BASE - h) * SS, x + BAR_W * SS - 1, BASE * SS], fill=BAR_C)
    frames.append(im.resize((W, H), Image.Resampling.LANCZOS))

pal_src = frames[0].quantize(colors=256, method=Image.Quantize.MEDIANCUT)
q = [f.quantize(palette=pal_src, dither=Image.Dither.NONE) for f in frames]
q[0].save(OUT, save_all=True, append_images=q[1:], duration=40, loop=0, optimize=True, disposal=2)
print("wrote", OUT, OUT.stat().st_size, "bytes,", len(q), "frames")
