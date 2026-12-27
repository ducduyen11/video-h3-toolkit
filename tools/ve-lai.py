r"""One region of a finished take filmed anew by H3, everything around it stays: cuts the pieces before, lays the region back after.

    PY tools\ve-lai.py cat JOB.json                      before: a window of the take, its mask, first picture and sound, into ComfyUI's input
    PY tools\ve-lai.py dan JOB.json NAME OUT [--xem X]   after: the region of output\NAME_00001_.mp4 in the take -> output\OUT_00001_.mp4

PY: see the README. Between the two, with "as": "sp-tay":
    video.py NAME --prompt-file P --size 480x864 --frames 124 --image sp-tay.png --audio sp-tay.wav --redraw sp-tay.mp4:sp-tay-mat-na.mp4

JOB.json: {"take": "p1-hello-t2-small", "from": 110, "frames": 124, "as": "sp-tay", "regions": [
    {"name": "hands", "only": [138, 190], "at": {"138": [180, 545, 70, 45], ...}}]}
"frames": 17k+5, like 124. "at": frame of the take -> middle, half width, half height of an ellipse (px of the take), in between straight.
H3 draws the whole window anew and is only guided by what lies outside the mask, so the region alone is taken from it: in the colours that its
surroundings have in the take, with a soft edge inside the mask. --xem: a sheet, take above, result below.
In 3 of our 4 tries the edge of the mask stayed as a pale disc; see docs/lessons.md before you count on it.
"""
import json
import sys
import wave
from pathlib import Path

import av
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ghi                                                              # noqa: E402
import h3config                                                         # noqa: E402

IN, OUT = h3config.INPUT, h3config.OUTPUT


def mask(job, i, shape):
    """The region in frame i of the take: 1 is new."""
    m = np.zeros(shape[:2], np.uint8)
    for r in job["regions"]:
        first, last = r.get("only", (0, 10 ** 6))
        if first <= i <= last:
            k = sorted((int(f), v) for f, v in r["at"].items())
            x, y, rx, ry = (np.interp(i, [f for f, _ in k], [v[c] for _, v in k]) for c in range(4))
            cv2.ellipse(m, (round(x * 16), round(y * 16)), (round(rx * 16), round(ry * 16)), 0, 0, 360, 1, -1, cv2.LINE_AA, 4)
    return m


def sound(clip):
    with av.open(str(clip)) as c:
        rate = c.streams.audio[0].rate
        x = np.concatenate([f.to_ndarray() for f in c.decode(audio=0)], 1)
    return x.reshape(-1, 2).T if x.shape[0] == 1 else x, rate


def cut(job):
    clip, first, n = OUT / f"{job['take']}_00001_.mp4", job["from"], job["frames"]
    if n % 17 != 5:
        raise SystemExit("frames must be 17k+5, like 124")
    ims = ghi.take(clip)[first:first + n]
    if len(ims) < n:
        raise SystemExit(f"the take ends after {len(ims)} of these {n} frames")
    name = job["as"]
    ghi.keep(clip, IN / f"{name}.mp4", ims)
    ghi.keep(clip, IN / f"{name}-mat-na.mp4", [np.repeat(mask(job, first + j, im.shape)[..., None] * 255, 3, 2) for j, im in enumerate(ims)])
    cv2.imwrite(str(IN / f"{name}.png"), ims[0][..., ::-1])
    x, rate = sound(clip)
    x = x[:, round(first / 24 * rate):round((first + n) / 24 * rate)]
    with wave.open(str(IN / f"{name}.wav"), "wb") as w:
        w.setnchannels(len(x)), w.setsampwidth(2), w.setframerate(rate)
        w.writeframes((np.clip(x.T, -1, 1) * 32767).astype("<i2").tobytes())
    print(f"{name}: frames {first}-{first + n - 1} of {job['take']}, mask up to {max(mask(job, first + j, ims[0].shape).mean() for j in range(n)):.0%} of the picture")


def lay(job, name, out):
    clip, first = OUT / f"{job['take']}_00001_.mp4", job["from"]
    ims, new = ghi.take(clip), ghi.take(OUT / f"{name}_00001_.mp4")
    before, disc = [im.copy() for im in ims], cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    apart = []
    for j, b in enumerate(new):
        m = mask(job, first + j, b.shape)
        if not m.any():
            continue
        a, b = ims[first + j].astype(np.float32), b.astype(np.float32)
        rim = (cv2.dilate(m, disc, iterations=2) - m).astype(bool)       # just outside: here both show the same things
        b *= np.clip(np.median(a[rim], 0) / np.maximum(np.median(b[rim], 0), 1), 0.8, 1.25)
        apart.append(float(np.abs(a[rim] - b[rim]).mean()))
        w = cv2.GaussianBlur(cv2.erode(m, disc).astype(np.float32), (0, 0), 2)[..., None]
        ims[first + j] = np.rint(a * (1 - w) + b * w).clip(0, 255).astype(np.uint8)
    ghi.keep(clip, OUT / f"{out}_00001_.mp4", ims)
    print(f"{out}: {len(apart)} frames changed; around the region the new film differs by {np.mean(apart):.1f} of 255 (worst {max(apart):.1f})")
    if "--xem" in sys.argv:
        at = [i for i in range(first, first + len(new)) if mask(job, i, new[0].shape).any()]
        show = [at[round(k)] for k in np.linspace(0, len(at) - 1, 12)]
        cv2.imwrite(sys.argv[sys.argv.index("--xem") + 1], np.vstack([np.hstack([cv2.resize(a[i], (216, 389)) for i in show]) for a in (before, ims)])[..., ::-1])


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] not in ("cat", "dan"):
        raise SystemExit(__doc__)
    work = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    cut(work) if sys.argv[1] == "cat" else lay(work, *sys.argv[3:5])
