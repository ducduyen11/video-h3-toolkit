r"""Writes a finished film: the last step of a script that cuts a film, so that all films leave alike.

    import ghi
    n = ghi.write(OUT, pictures, sound, title, fps=24, rate=48000, draft=False)

pictures: PIL images, one after the other; sound: called after the last picture, gives samples x 2 (floats). What it takes care of:

grain    One thin layer over every picture. Filmed takes that are held down (a room after the lamp has gone out) end in
         steps of one or two codes on plain walls; a platform packs the film again and makes rings of them. 1.6 codes of 3 px grain hide
         the steps before and after a second packing (measured), and give filmed scenes and
         drawn product one surface.
colour   BT.709, written and said, as the takes have it.
file     Picture and sound start at 0 without an edit list, a key frame at least every 2 s in closed groups, no second over 18 Mbit: what
         Meta and YouTube ask of files that come to them through their interfaces. Harmless everywhere else.

    ims = ghi.take(CLIP); ghi.keep(CLIP, OUT, ims)

for the tools that change a filmed take before it is sharpened: its pictures (h x w x 3, 0..255), and the changed ones as a new take with the
same sound, as finely saved as video.py saves (10 bit, full colour, crf 4).
"""
from fractions import Fraction

import av
import cv2
import numpy as np

GRAIN = 1.6                                                             # codes of 255, at 1080 px of width
COMMENT = "AI-generated scenes and voices (MiniMax H3)."
PRIMING = 1024                                                          # samples that the AAC packer puts before the sound


def grained(im, i, amount=GRAIN):
    """Picture i (h x w x 3) with its grain: spots of 3 px of a 1080 px wide film, the same for the three colours."""
    a = np.asarray(im, np.float32)
    h, w = a.shape[:2]
    k = w / 360
    n = np.random.default_rng(7000 + i).standard_normal((round(h / k), round(w / k))).astype(np.float32)
    n = cv2.resize(n, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.rint((a + n[..., None] * (amount * 1.5)).clip(0, 255)).astype(np.uint8)    # enlarging takes a third of its strength away


def write(out, pictures, sound, title, fps=24, rate=48000, draft=False, comment=COMMENT):
    """Writes the film; returns the number of its pictures."""
    total, v = 0, None
    video = {"crf": "24", "preset": "fast"} if draft else {"crf": "16", "preset": "slow"}
    video |= {"g": str(2 * fps), "bf": "2", "flags": "+cgop", "maxrate": "18M", "bufsize": "18M"}
    with av.open(str(out), "w", format="mp4", options={"movflags": "+faststart+use_metadata_tags+negative_cts_offsets", "use_editlist": "0"}) as c:
        c.metadata["title"], c.metadata["comment"] = title, comment
        for im in pictures:
            if v is None:
                v = c.add_stream("libx264", rate=fps, options=video)
                v.width, v.height, v.pix_fmt = im.width, im.height, "yuv420p"
                cc = v.codec_context
                cc.colorspace = cc.color_primaries = cc.color_trc = cc.color_range = 1
                a = c.add_stream("aac", rate=rate, layout="stereo")
                a.bit_rate = 192000
            frame = av.VideoFrame.from_ndarray(grained(im, total), format="rgb24")
            for p in v.encode(frame.reformat(format="yuv420p", dst_colorspace="ITU709")):
                c.mux(p)
            total += 1
        for p in v.encode(None):
            c.mux(p)
        x = np.asarray(sound(), np.float32)[PRIMING:]                    # without an edit list nobody skips the priming: the sound would come late
        f = av.AudioFrame.from_ndarray(np.ascontiguousarray(x.T), format="fltp", layout="stereo")
        f.sample_rate, f.pts = rate, 0
        for p in a.encode(f) + a.encode(None):
            c.mux(p)
    return total


def take(clip):
    with av.open(str(clip)) as c:
        return [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]


def keep(clip, out, ims):
    with av.open(str(clip)) as src, av.open(str(out), "w") as c:
        sound = src.streams.audio[0] if src.streams.audio else None
        v = c.add_stream("libx264", Fraction(src.streams.video[0].average_rate))
        v.height, v.width = ims[0].shape[:2]
        v.pix_fmt, v.options = "yuv444p10le", {"crf": "4", "preset": "medium"}
        a = c.add_stream_from_template(sound) if sound else None
        for im in ims:
            for p in v.encode(av.VideoFrame.from_ndarray(im, format="rgb24")):
                c.mux(p)
        for p in v.encode():
            c.mux(p)
        if sound:
            for p in src.demux(sound):
                if p.dts is not None:
                    p.stream = a
                    c.mux(p)
