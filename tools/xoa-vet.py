r"""Takes small dark marks (letters on a helmet, strokes on a scooter, a badge) out of a take BEFORE it is sharpened: a sharpener draws them clearer.

    PY tools\xoa-vet.py MARKS.json [--xem OUT.jpg]

MARKS.json: {"clip": "p1-hello-t2-small_00001_.mp4", "to": "p1-hello-clean-t2-small_00001_.mp4", "marks": [
    {"name": "helmet", "at": {"0": [126, 378, 6, 5], "40": [109, 384, 8, 5], ...}, "stays": [[-9, 4]], "colour": [-9, 4]}]}
Both clips lie in ComfyUI's output folder. "at": frame -> middle, half width and half height of an ellipse around the mark (px of the clip) that
holds nothing else that is dark. Between these frames the mark is found again by its looks. "stays": places beside the middle whose surfaces
must stay: what is darker than all of them is the mark. It gets the colour at the offset "colour"; without "colour" it is filled smoothly from its
rim, for a mark that has the same surface all around. "skip": [[first, last], ...]: frames in which something passes in front; "only": [first, last].
"grow": px added all around (2); 0 for a mark on the edge of a thing, so that the edge keeps its line.
"along": for a mark on or beside the line where a thing ends: the rows from this many px above to this many below are drawn anew from the rows just
beyond them, slid along that line. "stays" is then [a place on the thing, a place beyond the line at its right]; "reach": how far left and right of
the line, px; or "reach": "thing" for the whole width of the thing up to the dark one at its left; "covered": frames in which something hides the
rows above.
"close": px, for dark writing on a light thing, a number plate: whatever is dark and thinner than this takes the light around it, thicker dark things
stay. With "at" or, for a slanted thing, "shape": frame -> its corners; straight from one given frame to the next, so give every second one. It needs "only".
The sound is copied. --xem writes a sheet, before and after, 4 times as large.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import median_filter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ghi                                                              # noqa: E402
import h3config                                                         # noqa: E402

OUT = h3config.OUTPUT


def inside(i, parts):
    return any(a <= i <= b for a, b in parts or [])


def path_of(mark, grey):
    """The mark's ellipse in every frame: given in some, between them found again by the looks it has in the nearest given ones."""
    n = len(grey)
    keys = sorted((int(k), v) for k, v in mark["at"].items())
    at = np.stack([np.interp(range(n), [k for k, _ in keys], [v[c] for _, v in keys]) for c in range(4)], 1)

    def looks(k, v):
        x, y, w, h = round(v[0]), round(v[1]), round(v[2]) + 5, round(v[3]) + 5
        return grey[k][y - h:y + h + 1, x - w:x + w + 1], w, h
    off = np.zeros((n, 2))
    for (a, va), (b, vb) in zip(keys, keys[1:]):
        for i in range(a + 1, b):
            found = []
            for k, v in ((a, va), (b, vb)):
                piece, w, h = looks(k, v)
                x0, y0 = max(round(at[i][0]) - w - 6, 0), max(round(at[i][1]) - h - 6, 0)
                m = cv2.matchTemplate(grey[i][y0:y0 + 2 * h + 13, x0:x0 + 2 * w + 13], piece, cv2.TM_CCOEFF_NORMED)
                _, best, _, (px, py) = cv2.minMaxLoc(m)
                found.append((best, x0 + px + w - at[i][0], y0 + py + h - at[i][1]))
            best = max(found)
            off[i] = best[1:] if best[0] > 0.5 else off[i - 1]
    at[:, :2] += median_filter(off, (5, 1), mode="nearest")
    return at


def clean(im, x, y, rx, ry, mark):
    m = 6
    x0, y0 = int(x - rx) - m, int(y - ry) - m
    part = im[y0:int(y + ry) + m + 1, x0:int(x + rx) + m + 1].astype(np.float32)
    yy, xx = np.mgrid[y0:y0 + part.shape[0], x0:x0 + part.shape[1]].astype(np.float32)
    r = ((xx - x) / rx) ** 2 + ((yy - y) / ry) ** 2

    def seen(o):
        a, b = round(x + o[0]), round(y + o[1])
        return np.median(im[b - 1:b + 2, a - 1:a + 2].reshape(-1, 3), 0)
    limit, grow = min(seen(o).mean() for o in mark["stays"]) - 9, mark.get("grow", 2)
    dark = ((part.mean(-1) < limit) & (r <= 1)).astype(np.uint8)
    if not dark.any():
        return
    if grow:
        round_ = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1,) * 2)
        dark = cv2.dilate(cv2.morphologyEx(dark, cv2.MORPH_CLOSE, round_), round_).astype(bool)      # bright letters on a dark plate, the light rim H3 draws around it
        soft = cv2.GaussianBlur(dark.astype(np.float32), (0, 0), 0.6)[..., None]
    else:                                                                # at the edge of a thing: only what is dark, so that the edge keeps its line
        soft = (np.clip((limit + 6 - part.mean(-1)) / 12, 0, 1) * np.clip((1.3 - r) / 0.3, 0, 1))[..., None]
    if "colour" in mark:
        got = np.broadcast_to(seen(mark["colour"]), part.shape)
    else:
        shade = part.mean(-1)
        around = cv2.dilate(dark.astype(np.uint8), np.ones((7, 7))).astype(bool) & ~dark
        same = np.abs(shade - np.median(shade[around])) < 34                                          # the mark's own surface: it alone says how to fill
        fill = dark | ~same
        got = part.copy()
        got[fill] = part[~fill].mean(0)
        for _ in range(300):
            got[fill] = cv2.blur(got, (3, 3))[fill]
    im[y0:y0 + part.shape[0], x0:x0 + part.shape[1]] = np.clip(part * (1 - soft) + got * soft + 0.5, 0, 255)


def shapes(mark, n):
    """The outline of a "close" mark in each of n frames."""
    if "shape" in mark:
        keys = {int(k): np.float64(v) for k, v in mark["shape"].items()}
    else:
        turn = np.linspace(0, 2 * np.pi, 25)[:-1]
        keys = {int(k): np.stack([x + rx * np.cos(turn), y + ry * np.sin(turn)], 1) for k, (x, y, rx, ry) in mark["at"].items()}
    ks = sorted(keys)
    v = np.stack([keys[k] for k in ks])
    return np.stack([[np.interp(range(n), ks, v[:, p, c]) for c in (0, 1)] for p in range(v.shape[1])], 0).transpose(2, 0, 1)


def lighter(im, shape, size):
    """Inside this outline everything dark and thinner than size px takes the light around it."""
    x0, y0 = np.maximum(np.floor(shape.min(0)).astype(int) - 2 * size, 0)
    x1, y1 = np.ceil(shape.max(0)).astype(int) + 2 * size
    part = im[y0:y1, x0:x1].astype(np.float32)
    if not part.size:
        return
    m = np.zeros(part.shape[:2], np.float32)
    cv2.fillPoly(m, [np.round((shape - (x0, y0)) * 16).astype(np.int32)], 1.0, cv2.LINE_AA, 4)
    a = cv2.GaussianBlur(m, (0, 0), 0.6)[..., None]
    got = cv2.GaussianBlur(cv2.morphologyEx(part, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))), (0, 0), 0.8)
    im[y0:y1, x0:x1] = np.clip(part * (1 - a) + got * a + 0.5, 0, 255)


def ends(im, x, y, mark):
    """Where the thing ends above and below the mark: (right above, left above, right below, left below), px from the mark's middle."""
    h, (x, y) = mark["along"], (round(x), round(y))
    seen = lambda o: np.median(im[y + o[1] - 1:y + o[1] + 2, x + o[0] - 1:x + o[0] + 2].reshape(-1, 3).astype(np.float32), 0)
    thing, beyond = (seen(o) for o in mark["stays"])
    d = thing - beyond
    xs = np.arange(x - 24, x + 17)
    out = []
    for rows in (range(y - h - 2, y - h + 1), range(y + h, y + h + 3)):
        right, left = [], []
        for r in rows:
            line = im[r, xs].astype(np.float32)
            s = (line - beyond) @ d / max(d @ d, 1.0)
            k = np.nonzero(s[:-1] > 0.5)[0]
            k = k[-1] if len(k) else len(xs) // 2
            right.append(xs[k] + (s[k] - 0.5) / max(s[k] - s[k + 1], 1e-3))
            v, limit = line.mean(-1), thing.mean() * 0.62
            j = np.nonzero(v[:k] < limit)[0]
            j = j[-1] if len(j) else 0
            left.append(xs[j] + (limit - v[j]) / max(v[j + 1] - v[j], 1e-3))
        out += [np.median(right) - x, np.median(left) - x]
    return out


def along(im, x, y, mark, where, covered):
    """The rows of the mark drawn anew from the rows above and below it, slid along the thing's edge. covered: something hides the upper rows."""
    h, reach, (x, y) = mark["along"], mark["reach"], (round(x), round(y))
    r0, l0, r1, l1 = where + x
    xs = np.arange(x - 24, x + 17)
    whole = reach == "thing"
    u = np.linspace(0, 1.3, 78) if whole else np.linspace(reach[0], reach[1], 60)

    def strip(rows, right, left):
        at = left + u * (right - left) if whole else right + u
        return np.mean([[np.interp(at, xs, im[r, xs, c].astype(np.float32)) for c in range(3)] for r in rows], 0).T
    b = strip(range(y + h, y + h + 3), r1, l1)
    a = b if covered else strip(range(y - h - 2, y - h + 1), r0, l0)
    for r in range(y - h + 1, y + h):
        s = (r - y + h) / (2 * h)
        right, left = r0 + (r1 - r0) * s, l0 + (l1 - l0) * s
        at = (xs - left) / max(right - left, 1) if whole else xs - right
        got = np.stack([np.interp(at, u, a[:, c] * (1 - s) + b[:, c] * s) for c in range(3)], 1)
        w = np.clip(np.minimum(at - 0.10, 1.2 - at) / 0.08, 0, 1) if whole else np.clip(np.minimum(at - reach[0], reach[1] - at) / 1.5, 0, 1)
        im[r, xs] = np.clip(im[r, xs] * (1 - w[:, None]) + got * w[:, None] + 0.5, 0, 255)


def main():
    job = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    ims = ghi.take(OUT / job["clip"])
    before = [a.copy() for a in ims] if "--xem" in sys.argv else None
    grey = [cv2.cvtColor(a, cv2.COLOR_RGB2GRAY) for a in ims]
    for mark in job["marks"]:
        if "close" in mark:
            way = shapes(mark, len(ims))
            mark["path"] = way.mean(1)
            for i, im in enumerate(ims):
                if inside(i, [mark["only"]]):
                    lighter(im, way[i], mark["close"])
            continue
        at = mark["path"] = path_of(mark, grey)
        if "along" in mark:                                              # a moment in which thing and wall are equally bright is judged by its neighbours
            edge = median_filter(np.array([ends(im, *at[i][:2], mark) for i, im in enumerate(ims)]), (31, 1), mode="nearest")
        for i, im in enumerate(ims):
            if not inside(i, mark.get("skip")) and inside(i, [mark.get("only", (0, len(ims)))]):
                along(im, *at[i][:2], mark, edge[i], inside(i, mark.get("covered"))) if "along" in mark else clean(im, *at[i], mark)
    ghi.keep(OUT / job["clip"], OUT / job["to"], ims)
    print(OUT / job["to"], len(ims), "frames,", ", ".join(m["name"] for m in job["marks"]))
    if before:
        rows = []
        for mark in job["marks"]:
            row = []
            first, last = mark.get("only", (0, len(ims) - 1))
            for i in np.linspace(first, last, 24).astype(int):
                x, y = mark["path"][i][:2]
                x, y = int(np.clip(x, 24, ims[0].shape[1] - 24)), int(np.clip(y, 14, ims[0].shape[0] - 14))
                pair = np.vstack([cv2.resize(b[i][y - 14:y + 14, x - 24:x + 24], None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC) for b in (before, ims)])
                cv2.putText(pair, str(i), (3, 12), 0, 0.45, (255, 0, 0), 1)
                row.append(pair)
            rows += [np.hstack(row[:12]), np.hstack(row[12:])]
        cv2.imwrite(sys.argv[sys.argv.index("--xem") + 1], np.vstack(rows)[..., ::-1])


if __name__ == "__main__":
    main()
