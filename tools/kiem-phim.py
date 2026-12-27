r"""Checks finished films by number, before anybody looks at them: PY tools\kiem-phim.py FILM.mp4 [FILM.mp4 ...]

About 15 s per film on the processor. FAULT: a rule of a platform, or of ours, is broken. look: no rule, only a place worth looking at.
File: 1080x1920, 24 or 30 pictures a second without gaps, 3-90 s, H.264 High 4:2:0, moov first, no edit list, a key frame at least every 2.1 s, no
second over 25 Mbit, BT.709 said in the file, AAC 48 kHz stereo starting with the picture. Sound: -16 LUFS, true peak at most -1.5 dB.
Picture, per shot: held pictures (the same twice), a sudden step in sharpness (a joint of a SeedVR2 run), rings on plain dark walls.
A draft (540x960) is measured too, but its rings say nothing about the film.
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import av
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import loudness                                                         # noqa: E402


def rings(grey):
    """Share of the plain dark parts that lies on steps of one or two codes with flat ground on both sides, in %."""
    g = cv2.GaussianBlur(grey, (0, 0), 1.0)
    flat = cv2.blur((g - cv2.blur(g, (31, 31))) ** 2, (31, 31)) < 2.2
    dark = (g > 4) & (g < 90) & flat
    if dark.mean() < 0.03:
        return 0.0
    r = np.rint(grey)
    even = cv2.blur((np.abs(np.diff(r, axis=1, prepend=r[:, :1])) + np.abs(np.diff(r, axis=0, prepend=r[:1]))), (9, 9)) < 0.28     # hardly any texture
    return float(100 * (dark & even).sum() / dark.sum())


def check(path):
    out, bad, look = [], [], []
    b = Path(path).read_bytes()
    with av.open(path) as c:
        v, a = c.streams.video[0], c.streams.audio[0]
        cc, w, h = v.codec_context, v.codec_context.width, v.codec_context.height
        keys, size = [], {}
        for p in c.demux(v):
            if p.pts is None:
                continue
            t = float(p.pts * p.time_base)
            size[int(t)] = size.get(int(t), 0) + p.size * 8 / 1e6
            if p.is_keyframe:
                keys.append(t)
        length = float(v.duration * v.time_base)
        facts = (cc.name, cc.profile, cc.pix_fmt, cc.colorspace, cc.color_primaries, cc.color_trc, a.codec_context.name, a.rate, a.codec_context.channels, v.start_time, a.start_time)
    gap = max(np.diff(keys + [length])) if keys else length
    out.append(f"{w}x{h}, {length:.2f} s, {facts[0]} {facts[1]} {facts[2]}, mean {sum(size.values()) / length:.1f} and at most {max(size.values()):.1f} Mbit/s, key frames up to {gap:.1f} s apart")
    if (w, h) != (1080, 1920):
        (look if (w, h) == (540, 960) else bad).append(f"size {w}x{h}")
    if not 3 <= length <= 90:
        bad.append(f"{length:.1f} s long")
    if facts[0] != "h264" or facts[2] != "yuv420p" or "High" not in str(facts[1]):
        bad.append("not H.264 High 4:2:0")
    if set(facts[3:6]) != {1}:
        bad.append(f"colours not said to be BT.709 {facts[3:6]}")
    if facts[6:9] != ("aac", 48000, 2):
        bad.append(f"sound {facts[6:9]}")
    if facts[9] or facts[10]:
        bad.append(f"picture starts at {facts[9]}, sound at {facts[10]}")
    if b.find(b"moov") > b.find(b"mdat"):
        bad.append("moov behind the film")
    if b.count(b"elst"):
        look.append("edit list")
    if gap > 2.1:
        look.append(f"key frames {gap:.1f} s apart")
    if max(size.values()) > 25:
        look.append("a second over 25 Mbit")
    # ---- the pictures
    grey, times, band = [], [], []
    with av.open(path) as c:
        for i, f in enumerate(c.decode(video=0)):
            g = f.to_ndarray(format="gray").astype(np.float32)
            times.append(f.time)
            if i % 12 == 0:
                band.append((rings(g), i))
            grey.append(cv2.resize(g, (w // 3, h // 3), interpolation=cv2.INTER_AREA))
    fps = 30 if abs(np.median(np.diff(times)) - 1 / 30) < 0.002 else 24
    if np.abs(np.diff(times) - 1 / fps).max() > 0.002:
        bad.append("pictures not evenly spaced")
    d = np.array([np.abs(p - q).mean() for p, q in zip(grey, grey[1:])])
    cuts = [0] + [i + 1 for i in range(len(d)) if d[i] > 12 and d[i] > 4 * np.median(d[max(0, i - 12):i + 13])] + [len(grey)]
    out.append("cuts at " + (", ".join(f"{i / fps:.2f}" for i in cuts[1:-1]) or "none") + " s")
    held = [i + 1 for i in range(len(d)) if d[i] < 0.02]
    if held:
        look.append(f"{len(held)} pictures the same as the one before, first at {held[0] / fps:.2f} s")
    sharp = np.array([cv2.Laplacian(g, cv2.CV_32F).std() for g in grey])
    for a0, b0 in zip(cuts, cuts[1:]):
        s = sharp[a0:b0]
        if len(s) > 20:
            step = np.array([abs(np.median(s[i:i + 4]) / np.median(s[i - 4:i]) - 1) for i in range(4, len(s) - 4)])
            still = np.array([d[a0 + i - 4:a0 + i + 4].mean() for i in range(4, len(s) - 4)])
            step[still > 3.0] = 0                                       # much moves: sharpness may change
            if step.max() > 0.08:
                look.append(f"sharpness steps by {step.max() * 100:.0f} % at {(a0 + 4 + step.argmax()) / fps:.2f} s")
    worst = max(band)
    if worst[0] > 12 and w == 1080:
        look.append(f"plain dark walls without grain: rings after packing likely, worst at {worst[1] / fps:.1f} s ({worst[0]:.0f} %)")
    # ---- the sound
    with av.open(path) as c:
        x = np.concatenate([f.to_ndarray() for f in c.decode(audio=0)], 1).T
    level, peak = loudness.lufs(x, 48000), loudness.true_peak(x)
    out.append(f"{level:.1f} LUFS, true peak {peak:.1f} dB, sound {len(x) / 48000:.2f} s")
    if abs(level + 16) > 0.7:
        bad.append(f"{level:.1f} LUFS")
    if peak > -1.4:
        bad.append(f"true peak {peak:.1f} dB")
    if abs(len(x) / 48000 - length) > 0.1:
        bad.append("sound and picture of different length")
    return path, out, bad, look


if __name__ == "__main__":
    films = sys.argv[1:]
    with ProcessPoolExecutor(min(6, len(films))) as pool:
        for path, out, bad, look in pool.map(check, films):
            print(f"\n{path}\n  " + "\n  ".join(out + [f"FAULT  {m}" for m in bad] + [f"look   {m}" for m in look] + ([] if bad else ["no fault"])))
