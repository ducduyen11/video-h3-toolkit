r"""Takes the edit list out of a finished film without packing picture or sound again.

    PY tools\bo-edit-list.py IN.mp4 OUT.mp4

Instagram and YouTube ask for files without one. Same video packets; of the sound only the packet before second 0 is left out, which without an
edit list would push everything 21 ms late. Films written by tools\ghi.py never have one. Decodes both files afterwards and compares them.
"""
import hashlib
import sys

import av
import numpy as np


def look(path):
    h, n = hashlib.md5(), 0
    with av.open(path) as c:
        for f in c.decode(video=0):
            h.update(f.to_ndarray().tobytes())
            n += 1
    with av.open(path) as c:
        fr = list(c.decode(audio=0))
    return (n, h.hexdigest()), float(fr[0].pts * fr[0].time_base), np.concatenate([f.to_ndarray() for f in fr], 1)


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] == sys.argv[2]:
        raise SystemExit(__doc__)
    src, dst = sys.argv[1:]
    flags = {"movflags": "+faststart+use_metadata_tags+negative_cts_offsets", "use_editlist": "0"}
    with av.open(src) as i, av.open(dst, "w", format="mp4", options=flags) as o:
        for k, v in i.metadata.items():
            o.metadata[k] = v
        video, sound = i.streams.video[0], i.streams.audio[0]
        to = {video.index: o.add_stream_from_template(video), sound.index: o.add_stream_from_template(sound)}
        for p in i.demux(video, sound):
            if p.dts is None or p.stream.index == sound.index and p.pts < 0:
                continue
            p.stream = to[p.stream.index]
            o.mux(p)
    (pictures, _, x), (after, start, y) = look(src), look(dst)
    n = min(x.shape[1], y.shape[1])
    by = min(range(-2100, 2101), key=lambda s: float(np.abs(x[0, 100000 + s:104000 + s] - y[0, 100000:104000]).mean()))
    off = float(np.abs(x[:, 2400:n] - y[:, 2400:n]).max()) if not by else None
    if pictures != after or by or start or off > 1e-3:
        raise SystemExit(f"NOT the same film: pictures {pictures == after}, sound moved by {by} samples, starts at {start} s, differs by {off}")
    print(f"{dst}: {after[0]} pictures, all the same; the sound starts at 0 and is the same")
