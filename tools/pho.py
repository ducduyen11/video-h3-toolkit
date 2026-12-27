"""Spectrogram strips (0-5 kHz) of clips or wavs: pho.py out.png file [file ...]. Speech shows as stacked wavy lines below 1 kHz."""
import sys
import av
import numpy as np
from PIL import Image, ImageDraw
from scipy.signal import spectrogram
out, *files = sys.argv[1:]
rows = []
for f in files:
    with av.open(f) as c:
        r = av.AudioResampler("fltp", "mono", 16000)
        x = np.concatenate([a.to_ndarray() for p in c.decode(audio=0) for a in r.resample(p)] + [a.to_ndarray() for a in r.resample(None)], axis=1)[0]
    q, t, s = spectrogram(x, 16000, nperseg=640, noverlap=520)
    s = 10 * np.log10(s[q <= 5000] + 1e-12)
    im = Image.fromarray(((s + 105) / 75 * 255).clip(0, 255).astype(np.uint8)[::-1]).resize((round(len(x) / 16000 * 230), 200))
    d = ImageDraw.Draw(im)
    d.text((4, 2), f"{f.split('/')[-1]}  rms {np.sqrt((x**2).mean()):.4f} peak {abs(x).max():.2f}", fill=255)
    for k in range(int(len(x) / 16000) + 1):
        d.line((k * 230, 188, k * 230, 200), fill=255)
    rows.append(im)
sh = Image.new("L", (max(i.width for i in rows), 206 * len(rows)))
for n, i in enumerate(rows):
    sh.paste(i, (0, 206 * n))
sh.save(out)
