"""Measures what a sharpening method did to a clip: python do-net.py SOURCE RESULT... [--face x,y,w,h] [--still x,y,w,h] [--mouth x,y,w,h] [--stretch]

--stretch: for a second H3 pass whose size has another shape than the first (it stretches, SeedVR2 cuts).
Boxes are fractions of the frame. Everything is compared at 1088x1920 (or the same area for landscape), each clip enlarged with Lanczos.
  detail   fine detail in the face, SOURCE = 1.0 (higher is not better by itself: made-up texture counts too)
  kept     likeness to SOURCE after shrinking back to its size, PSNR in dB (40+ = the same picture, 30 = visibly redrawn)
  flicker  change from frame to frame in a spot that stands still, SOURCE = 1.0 (higher = shimmer)
  mouth    correlation of the opening and closing of the mouth with SOURCE (1.0 = the same movement)
"""
import sys

import av
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter


def option(name, default):
    return tuple(map(float, sys.argv[sys.argv.index(name) + 1].split(","))) if name in sys.argv else default


def load(path):
    with av.open(path) as c:
        return [f.to_image() for f in c.decode(video=0)]


def crop(im, box):
    w, h = im.size
    return im.crop((round(box[0] * w), round(box[1] * h), round((box[0] + box[2]) * w), round((box[1] + box[3]) * h)))


def fit(im, size):
    """Enlarges without stretching: what does not fit the new shape is cut, as upscale.py does."""
    w, h = im.size
    if "--stretch" in sys.argv:
        return im.resize(size, Image.LANCZOS)
    cw, ch = min(w, h * size[0] / size[1]), min(h, w * size[1] / size[0])
    return im.resize(size, Image.LANCZOS, box=((w - cw) / 2, (h - ch) / 2, (w + cw) / 2, (h + ch) / 2))


def grey(im):
    return np.asarray(im, np.float32) @ np.array([.3, .59, .11], np.float32)


files = [a for a in sys.argv[1:] if a.endswith(".mp4")]
face, still, mouth = option("--face", (.3, .15, .4, .3)), option("--still", (.02, .02, .2, .15)), option("--mouth", (.42, .42, .16, .07))
src = load(files[0])
W, H = src[0].size
big = (1088, 1920) if H > W else (1920, 1088)
k = min(W / big[0], H / big[1])
small = (round(big[0] * k), round(big[1] * k))
base = first = None
for path in files:
    ims = load(path)
    up = [im if im.size == big else fit(im, big) for im in ims]
    first = first or up
    det = np.mean([np.std((g := grey(crop(im, face))) - gaussian_filter(g, 1.6)) for im in up[::6]])
    st = [grey(crop(im, still)) for im in up]
    fl = np.mean([np.abs(a - b).mean() for a, b in zip(st, st[1:])])
    mo = np.array([grey(crop(im, mouth)).mean() for im in up])
    mse = np.mean([np.mean((np.asarray(a.resize(small, Image.LANCZOS), np.float32) - np.asarray(b.resize(small, Image.LANCZOS), np.float32)) ** 2)
                   for a, b in zip(up[::6], first[::6])])
    row = (det, fl, mo)
    base = base or row
    print(f"{path.split('/')[-1]:38} detail {det / base[0]:5.2f}  kept {'same' if mse < 1e-6 else f'{10 * np.log10(255 ** 2 / mse):5.1f}'}  "
          f"flicker {fl / base[1]:5.2f}  mouth {np.corrcoef(mo, base[2])[0, 1]:5.3f}", flush=True)
