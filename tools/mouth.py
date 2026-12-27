"""Mouth strip: python mouth.py clip.mp4 voice.wav x0,y0,x1,y1 out.png [first last]

One tile per frame, cropped to the mouth (box in fractions of the frame). The bar under a tile is the voice level of that
frame; a red frame marks a moment where the voice is loud in the low band only (m, n, ng) or cut off (b, t, c), so for
the lip sounds m and b the lips should be closed there or one frame around it."""
import sys

import av
import numpy as np
from PIL import Image, ImageDraw
from scipy.io import wavfile
from scipy.signal import butter, sosfiltfilt

clip, voice, box, out = sys.argv[1:5]
box = tuple(map(float, box.split(",")))
with av.open(clip) as c:
    frames = [f.to_image() for f in c.decode(video=0)]
lo, hi = (int(sys.argv[5]), int(sys.argv[6])) if len(sys.argv) > 6 else (0, len(frames))
rate, x = wavfile.read(voice)
x = x / 32768
high = sosfiltfilt(butter(4, [900, 5000], "bandpass", fs=rate, output="sos"), x)
n = len(frames)
def level(s, i):
    a, b = int((i - 0.0) / 24 * rate), int((i + 1.0) / 24 * rate)
    return float(np.sqrt((s[a:b] ** 2).mean())) if b <= len(s) else 0.0
full, top = [level(x, i) for i in range(n)], [level(high, i) for i in range(n)]
fm, tm = max(full), max(top)
w, h, cols = 150, 110, 12
picks = range(lo, hi)
sheet = Image.new("RGB", (w * cols, (h + 22) * -(-len(picks) // cols)), "white")
d = ImageDraw.Draw(sheet)
for k, i in enumerate(picks):
    f = frames[i]
    a = f.crop((int(box[0] * f.width), int(box[1] * f.height), int(box[2] * f.width), int(box[3] * f.height))).resize((w - 4, h - 4), Image.LANCZOS)
    px, py = k % cols * w, k // cols * (h + 22)
    speaking = any(v > 0.08 * fm for v in full[max(0, i - 4):i + 5])
    dip = speaking and 0 < i < n - 1 and top[i] < 0.18 * tm and top[i] <= top[i - 1] and top[i] <= top[i + 1]
    d.rectangle((px, py, px + w - 1, py + h - 1), fill="red" if dip else "white")
    sheet.paste(a, (px + 2, py + 2))
    d.rectangle((px + 34, py + h + 4, px + 34 + (w - 40) * full[i] / fm, py + h + 9), fill="black")
    d.rectangle((px + 34, py + h + 11, px + 34 + (w - 40) * top[i] / tm, py + h + 16), fill="blue")
    d.text((px + 4, py + h + 4), str(i), fill="black")
sheet.save(out)
