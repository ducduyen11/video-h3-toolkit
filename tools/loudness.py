r"""Loudness of a film's sound: measured (ITU-R BS.1770, in LUFS), and brought to one level for all films.

    PY tools\loudness.py FILM.mp4 [FILM.mp4 ...]      only measures
    PY tools\loudness.py --level IN.mp4 OUT.mp4   the picture copied as it is, the sound levelled

master() is for the script that cuts a film: two equal channels, TARGET LUFS, true peak at most PEAK dB. No platform publishes a figure;
-16 is our own choice for speech on a telephone. Films that
were never levelled lay 9 LU apart.
"""
import sys

import numpy as np
from scipy.ndimage import gaussian_filter1d, minimum_filter1d
from scipy.signal import lfilter, resample_poly

TARGET, PEAK = -16.0, -1.5
ROOM = 0.7                         # dB kept free below PEAK: packing to AAC lifts peaks again (up to 0.54 dB)


def lufs(x, rate):
    """Integrated loudness of x (samples, or samples x channels), with both gates."""
    x = np.atleast_2d(np.asarray(x, np.float64).T).T
    # K weighting for any rate (De Man's formulas): a high shelf, then a high pass
    k, g, q = np.tan(np.pi * 1681.974450955533 / rate), 10 ** (3.999843853973347 / 20), 0.7071752369554196
    b, n = g ** 0.4996667741545416, 1 + k / q + k * k
    x = lfilter([(g + b * k / q + k * k) / n, 2 * (k * k - g) / n, (g - b * k / q + k * k) / n],
                [1, 2 * (k * k - 1) / n, (1 - k / q + k * k) / n], x, axis=0)
    k, q = np.tan(np.pi * 38.13547087602444 / rate), 0.5003270373238773
    n = 1 + k / q + k * k
    x = lfilter([1, -2, 1], [1, 2 * (k * k - 1) / n, (1 - k / q + k * k) / n], x, axis=0)
    size, hop = int(0.4 * rate), int(0.1 * rate)
    power = np.array([(x[i:i + size] ** 2).mean(0).sum() for i in range(0, len(x) - size + 1, hop)])
    level = -0.691 + 10 * np.log10(np.maximum(power, 1e-12))
    if not (level > -70).any():
        return float("-inf")
    gate = -0.691 + 10 * np.log10(power[level > -70].mean()) - 10
    return float(-0.691 + 10 * np.log10(power[(level > -70) & (level > gate)].mean()))


def true_peak(x):
    """The peak between the samples too (four times oversampled), in dB."""
    return float(20 * np.log10(max(np.abs(resample_poly(np.asarray(x, np.float64), 4, 1, axis=0)).max(), 1e-9)))


def limit(x, rate, peak):
    """Turns the sound down only around what would pass `peak` dB: 5 ms ahead, then smoothly back; nothing is clipped."""
    top = 10 ** (peak / 20)
    over = np.abs(resample_poly(x, 4, 1, axis=0))[:4 * len(x)].reshape(len(x), -1).max(1)
    need = np.minimum(1, top / np.maximum(over, 1e-9))
    r = round(0.005 * rate)
    down = gaussian_filter1d(minimum_filter1d(need, 4 * r + 1), r / 2)
    return x * (down if x.ndim == 1 else down[:, None])


def master(x, rate, target=TARGET, peak=PEAK):
    """One channel in, two equal channels out; or samples x 2 in and out. At `target` LUFS, never over `peak` dB of true peak, in the packed film too."""
    x, peak = np.asarray(x, np.float64), peak - ROOM
    y, gain = limit(x, rate, peak), 0.0
    for _ in range(6):                                                  # the limiter takes a little loudness back: a few rounds
        miss = target - lufs(np.column_stack([y, y]) if y.ndim == 1 else y, rate)
        if abs(miss) < 0.05:
            break
        gain += miss
        y = limit(x * 10 ** (gain / 20), rate, peak)
    return (np.column_stack([y, y]) if y.ndim == 1 else y).astype(np.float32)


def sound_of(path):
    import av
    with av.open(str(path)) as c:
        rate = c.streams.audio[0].rate
        r = av.AudioResampler("fltp", None, rate)
        x = np.concatenate([f.to_ndarray() for f in (g for d in c.decode(audio=0) for g in r.resample(d))], axis=1).T
    return (x if x.shape[1] == 2 else np.column_stack([x[:, 0], x[:, 0]])), rate, x.shape[1]


def level(source, out):
    """A copy of a finished film with its sound levelled; the picture's packets are copied, not encoded again."""
    import av
    x, rate, _ = sound_of(source)
    y = master(x.mean(1), rate)
    with av.open(str(source)) as a, av.open(str(out), "w", options={"movflags": "+faststart+use_metadata_tags"}) as b:
        for key, value in a.metadata.items():
            if key in ("title", "comment"):
                b.metadata[key] = value
        picture = a.streams.video[0]
        v = b.add_stream_from_template(picture)
        s = b.add_stream("aac", rate=rate, layout="stereo")
        s.bit_rate = 192000
        for packet in a.demux(picture):
            if packet.dts is not None:
                packet.stream = v
                b.mux(packet)
        f = av.AudioFrame.from_ndarray(np.ascontiguousarray(y.T), format="fltp", layout="stereo")
        f.sample_rate, f.pts = rate, 0
        for packet in s.encode(f) + s.encode(None):
            b.mux(packet)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--level"]:
        level(*sys.argv[2:4])
        sys.argv[1:] = sys.argv[3:4]
    for name in sys.argv[1:]:
        x, rate, channels = sound_of(name)
        print(f"{name}: {lufs(x, rate):.1f} LUFS on two loudspeakers, true peak {true_peak(x):.1f} dB, "
              f"{len(x) / rate:.2f} s, {rate} Hz, {channels} channel(s)")
