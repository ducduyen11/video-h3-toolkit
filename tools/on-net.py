r"""Steadies a take that RelayVSR has sharpened: PY tools\on-net.py SHARP.mp4 SMALL.mp4 OUT.mp4          on the processor, about 0.2 s a picture

RelayVSR draws every 15th picture itself and carries it through the others. Measured on two takes: the drawn pictures hold 7 to 12 % more fine
detail than those between them, so the sharpness breathes every 0.6 s, and all of it is a little redder and bluer than the small take (Lab a +1.4, b -1.2).
Here the broad colours come back from the small take, and the fine detail of every picture is brought to the mean of the 15 around it. Nothing is drawn.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ghi                                                              # noqa: E402

ROUND, FINE, BROAD = 15, 3.0, 24                                         # pictures from one drawn picture to the next; px of blur that parts fine from broad; blur of the colours, px of a 1088 wide picture


def fine(im):
    g = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype(np.float32)
    return float((g - cv2.GaussianBlur(g, (0, 0), FINE)).std())


def gains(d):
    """What the fine detail of each picture is multiplied by, so that it lies at the mean of the ROUND pictures around it."""
    d = np.asarray(d, float)
    k = ROUND // 2
    return np.convolve(np.pad(d, (k, k), "reflect" if len(d) > k else "edge"), np.ones(ROUND) / ROUND, "valid") / np.maximum(d, 1e-6)


def fitted(small, size):
    """The small picture as upscale.py lays it: filling the size, both sides trimmed alike."""
    w, h = size
    k = max(w / small.shape[1], h / small.shape[0])
    big = cv2.resize(small, (round(small.shape[1] * k), round(small.shape[0] * k)), interpolation=cv2.INTER_CUBIC)
    y, x = (big.shape[0] - h) // 2, (big.shape[1] - w) // 2
    return big[y:y + h, x:x + w]


def steady(sharp, small, gain):
    h, w = sharp.shape[:2]
    s = sharp.astype(np.float32)
    low = cv2.GaussianBlur(s, (0, 0), FINE)
    s = low + (s - low) * np.float32(gain)
    n = (w // 8, h // 8)                                                 # the broad colours, on an eighth of the size
    lab = lambda im: cv2.GaussianBlur(cv2.cvtColor(cv2.resize(im, n, interpolation=cv2.INTER_AREA).astype(np.float32) / 255, cv2.COLOR_RGB2LAB), (0, 0), BROAD / 8)
    off = cv2.resize(lab(fitted(small, (w, h))) - lab(sharp), (w, h), interpolation=cv2.INTER_LINEAR)
    out = cv2.cvtColor((s / 255).clip(0, 1), cv2.COLOR_RGB2LAB) + off
    return (cv2.cvtColor(out, cv2.COLOR_LAB2RGB) * 255).round().clip(0, 255).astype(np.uint8)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    sharp, small = ghi.take(sys.argv[1]), ghi.take(sys.argv[2])
    if len(sharp) != len(small):
        raise SystemExit(f"{len(sharp)} pictures against {len(small)}: not the same take")
    g = gains([fine(im) for im in sharp])
    print(f"fine detail: between {g.min():.2f} and {g.max():.2f} of what it was")
    ghi.keep(sys.argv[1], sys.argv[3], [steady(a, b, k) for a, b, k in zip(sharp, small, g)])
