r"""Builds the sound of a film on the rooms of its own takes. For the script that cuts the film; nothing to run.

    x = phong.take(CLIP)                                  samples x 2 at RATE: H3 gives two channels, the film keeps them
    phong.line(x, a, b, before, after)                    the line from sample a to b with the quiet of its own take around it, softly in and out
    phong.tone([x, ...], n, seed, db)                     n samples of the room itself: noise with the colour of the quiet moments of these takes
    phong.over(n, [(start, end, sound), ...])             the rooms of the shots one after the other, faded into each other over the cuts

The easy way is the same white noise (90 to 5000 Hz) under every film, with each voice cut out in one channel. But a room is not white: it is darker,
and every take has its own. tone() makes it out of the spectrum of the quiet moments, so that nothing repeats, no breath and no rustle comes back in a loop.
Every take of H3 begins with a jump of 10 to 17 dB within its first 20 ms (github.com/matlowai/h3-audio-explorations, voice lab): line() always fades in.
"""
import av
import numpy as np
from scipy.ndimage import gaussian_filter1d

RATE = 48000
IN, CROSS = 0.02, 0.15                                                   # s: the fade-in of a take; how long two rooms lie over each other at a cut
WIDTH = -8.0                                                             # dB: how loud the difference of the two channels is at least, against their sum


def take(path):
    with av.open(str(path)) as c:
        to = av.AudioResampler("fltp", "stereo", RATE)
        return np.concatenate([g.to_ndarray() for f in [*c.decode(audio=0), None] for g in to.resample(f)], 1).T.astype(np.float64)


def level(x):
    """dB of the sum of both channels, smoothed over 20 ms."""
    m = x.mean(1) if x.ndim == 2 else x
    return 10 * np.log10(gaussian_filter1d(m ** 2, 0.02 * RATE) + 1e-12)


def quiet(x, under=30.0, floor=-80.0, long=0.12):
    """Stretches (a, b) without speech: `under` dB below the loud parts, but not the dead silence that H3 sometimes begins with."""
    e = level(x)
    on = (e < np.percentile(e, 95) - under) & (e > floor)
    edge = np.flatnonzero(np.diff(np.concatenate([[0], on.view(np.int8), [0]])))
    trim = round(0.03 * RATE)                                            # the end of a word reaches into the quiet
    return [(a + trim, b - trim) for a, b in zip(edge[::2], edge[1::2]) if b - a > long * RATE + 2 * trim]


def colour(xs, size=4096):
    """Power of the quiet moments per frequency, for the sum and the difference of the channels; None when no take has any."""
    total, n = np.zeros((2, size // 2 + 1)), 0
    w = np.hanning(size)
    for x in xs:
        ms = np.stack([x.mean(1), (x[:, 0] - x[:, 1]) / 2])
        for a, b in quiet(x):
            for i in range(a, b - size, size // 2):
                total += abs(np.fft.rfft(ms[:, i:i + size] * w)) ** 2
                n += 1
    if not n:
        return None
    f = np.fft.rfftfreq(size, 1 / RATE)
    out = []
    for p in total / n:                                                  # evened out over a third of an octave: the room, not the moment
        c = np.concatenate([[0], np.cumsum(p)])
        lo, hi = np.searchsorted(f, f / 2 ** (1 / 6)), np.maximum(np.searchsorted(f, f * 2 ** (1 / 6)), np.arange(len(f)) + 1)
        out.append((c[hi] - c[lo]) / (hi - lo))
    out = np.stack(out)
    out[:, (f < 50) | (f > 14000)] = 0                                   # rumble that no telephone plays, and what lies above H3's own sound
    return f, out


def tone(xs, n, seed=1, db=-50.0):
    """n samples x 2 of the room of these takes at `db` (RMS of the sum of the channels)."""
    got = colour(xs)
    if got is None:
        raise ValueError("no quiet moment in these takes")
    f, (mid, side) = got
    rng = np.random.default_rng(seed)
    F = np.fft.rfftfreq(n, 1 / RATE)
    parts = []
    for p in (mid, side):
        s = np.fft.rfft(rng.standard_normal(n)) * np.sqrt(np.interp(F, f, p))
        parts.append(np.fft.irfft(s, n))
    m, s = parts
    rms = lambda v: np.sqrt((v ** 2).mean()) + 1e-12
    s = s * max(rms(s), rms(m) * 10 ** (WIDTH / 20)) / rms(s)
    k = 10 ** (db / 20) / rms(m)
    return np.column_stack([m + s, m - s]) * k


def soft(n):
    return 0.5 - 0.5 * np.cos(np.pi * (np.arange(n) + 0.5) / n)


def line(x, a, b, before=0.35, after=0.5):
    """Samples x 2, and how many of them lie before the line. The quiet around it is kept as far as no other sound begins there."""
    loud = level(x) > np.percentile(level(x)[a:b], 90) - 26              # another word, a laugh
    lo, hi = max(0, a - round(before * RATE)), min(len(x), b + round(after * RATE))
    gap = round(0.1 * RATE)                                              # the 20 ms of level() reach that far beyond a hard beginning
    front, back = np.flatnonzero(loud[lo:max(a - gap, lo)]), np.flatnonzero(loud[b + gap:hi])
    lo = min(a, lo + front[-1] + gap) if len(front) else lo
    hi = max(b, b + gap + back[0] - gap) if len(back) else hi
    v = x[lo:hi].copy()
    i, o = min(max(round(IN * RATE), a - lo), len(v)), max(round(0.03 * RATE), hi - b)
    v[:i] *= soft(i)[:, None]
    v[-o:] *= soft(o)[::-1, None]
    return v, a - lo


def over(n, spans):
    """n samples x 2: each (start, end, sound) sounds from start to end (seconds of the film) and into its neighbours over CROSS s, at even power."""
    out = np.zeros((n, 2))
    half = CROSS / 2
    for k, (start, end, sound) in enumerate(spans):
        a = 0 if k == 0 else max(0, round((start - half) * RATE))
        b = n if k == len(spans) - 1 else min(n, round((end + half) * RATE))
        v, f = sound[a:b].copy(), round(CROSS * RATE)
        if k:
            v[:f] *= np.sqrt(soft(f))[:, None]
        if k < len(spans) - 1:
            v[-f:] *= np.sqrt(soft(f))[::-1, None]
        out[a:b] += v
    return out
