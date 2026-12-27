r"""Follows a piece of a small take through its frames, so that a moving mark can be taken out by xoa-vet.py without measuring every frame.
STEM: the take output\STEM-small_00001_.mp4, as the night runner names it (p1-hello-t1).

    PY tools\theo.py STEM FRAME x0 y0 x1 y1 FIRST LAST
    ... tools\theo.py --luoi STEM OUT.jpg SCALE COLUMNS FRAME:x0,y0,x1,y1 ...        enlarged pieces with px along the edges, to measure by eye

The first form prints for every frame how far the box of FRAME has moved (dx dy) and how well it fits (1 = the same picture). As a module:
track() gives the same as a dictionary; carried() lays places measured by hand in a few frames on it and fills in the frames between, which is
what a "at" or "shape" of xoa-vet.py needs.

H3's things do not move evenly (a scooter: 7, 16, 7, 15 px from frame to frame), so places between two measured frames are up to 8 px wrong when
they are only interpolated; with the follower they are within 1 px. Fits under 0.8 mean that something hides the piece or it leaves the picture.
"""
import sys

import av
import cv2
import numpy as np

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h3config                                                         # noqa: E402

OUT = h3config.OUTPUT.as_posix()


def frames(stem):
    return [f.to_ndarray(format="bgr24") for f in av.open(f"{OUT}/{stem}-small_00001_.mp4").decode(video=0)]


def fine(line, k):
    """The top of a parabola through the best place and its two neighbours."""
    if 0 < k < len(line) - 1:
        a, b, c = line[k - 1:k + 2]
        d = a - 2 * b + c
        return k + (0.5 * (a - c) / d if d else 0)
    return k


def track(fs, ref, box, first, last, reach=(14, 6)):
    """{frame: (dx, dy, fit)} of the box (x0, y0, x1, y1) of frame ref. The piece is taken anew from the frame before, so that it may turn slowly."""
    x0, y0, x1, y1 = box
    h, w = fs[ref].shape[:2]
    out = {ref: (0.0, 0.0, 1.0)}
    for way in (range(ref - 1, first - 1, -1), range(ref + 1, last + 1)):
        dx = dy = vx = vy = 0.0
        prev = ref
        for i in way:
            a0, b0 = max(round(x0 + dx), 0), max(round(y0 + dy), 0)
            a1, b1 = min(round(x1 + dx), w), min(round(y1 + dy), h)
            if a1 - a0 < 14:                                              # it has left the picture
                break
            piece, sx, sy = fs[prev][b0:b1, a0:a1], round(vx), round(vy)
            u0, v0 = max(a0 + sx - reach[0], 0), max(b0 + sy - reach[1], 0)
            area = fs[i][v0:min(b1 + sy + reach[1], h), u0:min(a1 + sx + reach[0], w)]
            if area.shape[1] <= piece.shape[1]:                           # at the edge of the picture: the part that stays in it
                n = max(area.shape[1] - 6, 10)
                piece = piece[:, :n] if vx > 0 else piece[:, -n:]
                a0 = a0 if vx > 0 else a1 - n
            r = cv2.matchTemplate(area, piece, cv2.TM_CCOEFF_NORMED)
            _, best, _, (mx, my) = cv2.minMaxLoc(r)
            nx, ny = u0 + fine(r[my], mx) - a0, v0 + fine(r[:, mx], my) - b0
            vx, vy = 0.5 * vx + 0.5 * nx, 0.5 * vy + 0.5 * ny
            dx, dy, prev = dx + nx, dy + ny, i
            out[i] = (dx, dy, float(best))
    return dict(sorted(out.items()))


STILL = {0: (0, 0, 1)}                                                   # nothing to follow: plain interpolation


def carried(way, given):
    """{frame: points} for every frame from the first to the last measured one. given: {frame: [(x, y), ...]}, the same number of points each."""
    ks = sorted(given)
    at = lambda i: np.array(way[min(max(i, min(way)), max(way))][:2])
    rel = {k: np.float64(given[k]) - at(k) for k in ks}
    out = {}
    for i in range(ks[0], ks[-1] + 1):
        a, b = max(k for k in ks if k <= i), min(k for k in ks if k >= i)
        s = 0 if a == b else (i - a) / (b - a)
        out[i] = rel[a] * (1 - s) + rel[b] * s + at(i)
    return out


def ellipses(way, given, w, h):
    """The "at" of a mark: {frame: [x, y, w, h]}; given: {frame: (x, y)}."""
    return {str(i): [round(float(p[0][0]), 1), round(float(p[0][1]), 1), w, h] for i, p in carried(way, {k: [v] for k, v in given.items()}).items()}


def grid(stem, out, k, cols, jobs):
    need = {j[0] for j in jobs}
    fs = {i: f.to_ndarray(format="bgr24") for i, f in enumerate(av.open(f"{OUT}/{stem}-small_00001_.mp4").decode(video=0)) if i in need}
    cells = []
    for i, (x0, y0, x1, y1) in jobs:
        im = cv2.copyMakeBorder(fs[i], 0, 60, 0, 60, cv2.BORDER_CONSTANT)
        c = cv2.resize(im[y0:y1, x0:x1], None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
        for x in range(-(-x0 // 10) * 10, x1, 10):
            cv2.line(c, ((x - x0) * k, 0), ((x - x0) * k, 5), (0, 0, 255), 1)
            cv2.putText(c, str(x), ((x - x0) * k + 1, 16), 0, 0.36, (0, 0, 255), 1, cv2.LINE_AA)
        for y in range(-(-y0 // 10) * 10, y1, 10):
            cv2.line(c, (0, (y - y0) * k), (5, (y - y0) * k), (0, 130, 0), 1)
            cv2.putText(c, str(y), (6, (y - y0) * k + 4), 0, 0.36, (0, 130, 0), 1, cv2.LINE_AA)
        cv2.putText(c, f"f{i}", (c.shape[1] - 48, 18), 0, 0.55, (255, 0, 0), 2, cv2.LINE_AA)
        cells.append(cv2.copyMakeBorder(c, 0, 4, 0, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
    w, h = max(c.shape[1] for c in cells), max(c.shape[0] for c in cells)
    cells = [cv2.copyMakeBorder(c, 0, h - c.shape[0], 0, w - c.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for c in cells]
    while len(cells) % cols:
        cells.append(np.full_like(cells[0], 255))
    cv2.imwrite(out, np.vstack([np.hstack(cells[r:r + cols]) for r in range(0, len(cells), cols)]), [cv2.IMWRITE_JPEG_QUALITY, 92])


if __name__ == "__main__":
    if len(sys.argv) > 6 and sys.argv[1] == "--luoi":
        grid(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), [(int(a.split(":")[0]), [int(v) for v in a.split(":")[1].split(",")]) for a in sys.argv[6:]])
    elif len(sys.argv) == 9:
        ref, *box, first, last = map(int, sys.argv[2:9])
        for i, (dx, dy, c) in track(frames(sys.argv[1]), ref, box, first, last).items():
            print(i, round(dx, 1), round(dy, 1), round(c, 3))
    else:
        raise SystemExit(__doc__)
