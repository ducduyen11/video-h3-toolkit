r"""The eyes of every face of a film or a take on one sheet, large and equally bright: do both eyes look at the same point, is the iris dark and round?

    PY tools\soi-mat.py FILM.mp4 OUT.jpg [STEP]

Each field: the second and the width of the face in px of 480; STEP is every how many pictures (9). On the processor, about 15 s for 30 s of film.
Made after a viewer saw eyes that looked two ways in the first second of a finished film; the check sheets of whole pictures had not shown it.
Run it on every small take before it is sharpened, on the sharp one (SeedVR2 painted brown eyes blue) and on the finished film.
"""
import sys

import av
import cv2
import numpy as np

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h3config                                                         # noqa: E402

FACES = str(h3config.YUNET)

if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    film, out, step = sys.argv[1], sys.argv[2], int((sys.argv[3:] or [9])[0])
    find, fields = None, []
    with av.open(film) as c:
        rate = float(c.streams.video[0].average_rate)
        for i, f in enumerate(c.decode(video=0)):
            if i % step:
                continue
            im = f.to_ndarray(format="bgr24")
            k = im.shape[1] / 540
            small = cv2.resize(im, (540, round(im.shape[0] / k)), interpolation=cv2.INTER_AREA)
            find = find or cv2.FaceDetectorYN.create(FACES, "", (small.shape[1], small.shape[0]), 0.6, 0.3, 50)
            seen = find.detect(small)[1]
            for b in [] if seen is None else seen:
                x, y = (b[4] + b[6]) / 2 * k, (b[5] + b[7]) / 2 * k
                w = max(abs(b[6] - b[4]) * 1.25, b[2] * 0.55) * k
                cut = im[int(max(y - 0.42 * w, 0)):int(y + 0.42 * w), int(max(x - w, 0)):int(x + w)]
                if not cut.size:
                    continue
                cut = cv2.resize(cut, (300, 126), interpolation=cv2.INTER_CUBIC).astype(np.float32)
                cut = np.clip(cut * min(3, 110 / max(cut.mean(), 1)), 0, 255).astype(np.uint8)
                cv2.putText(cut, f"{i / rate:.2f}s {b[2] / 540 * 480:.0f}px", (3, 14), 0, 0.45, (0, 0, 255), 1)
                fields.append(cut)
    if not fields:
        raise SystemExit("no face found")
    print(f"{len(fields)} faces -> {out}")
    fields += [np.zeros((126, 300, 3), np.uint8)] * (-len(fields) % 6)
    cv2.imencode(".jpg", np.vstack([np.hstack(fields[i:i + 6]) for i in range(0, len(fields), 6)]), [1, 91])[1].tofile(out)
