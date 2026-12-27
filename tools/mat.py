r"""How much does the person in a clip look like one picture? For takes that must show the same person; on the processor, nothing to install.

    PY tools\mat.py REFERENCE.png CLIP.mp4 [CLIP.mp4 ...]

Per clip up to 40 frames, only faces that look toward the camera, in each frame the one most like the reference; prints the median.
On one scene (480x864, one reference): the same take 0.63 (0.51 to 0.72), other seeds of the same words 0.34 (0.23 to 0.46).
So 0.50 and more = the same person for the eye. It says nothing about helmets, clothes or things.
"""
import sys

import av
import cv2
import numpy as np

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h3config                                                         # noqa: E402


def faces(im, k):
    """(width, looks away, features) of every face in a picture enlarged k times."""
    im = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    find.setInputSize((im.shape[1], im.shape[0]))
    out = []
    for b in (lambda f: [] if f is None else f)(find.detect(im)[1]):
        eyes, left = abs(b[6] - b[4]), min(b[4], b[6])                   # the nose between the eyes, the eyes far enough apart: from the front
        front = 0.25 < (b[8] - left) / (eyes + 1e-6) < 0.75 and eyes > 0.33 * b[2]
        out.append((b[2], not front, same.feature(same.alignCrop(im, b))))
    return out


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    same = cv2.FaceRecognizerSF.create(str(h3config.SFACE), "")
    find = cv2.FaceDetectorYN.create(str(h3config.YUNET), "", (320, 320), 0.7, 0.3, 50)
    ref, *clips = sys.argv[1:]
    im = cv2.imdecode(np.fromfile(ref, np.uint8), cv2.IMREAD_COLOR)
    im = cv2.copyMakeBorder(im, *[max(im.shape[:2]) // 3] * 4, cv2.BORDER_REPLICATE)
    found = faces(im, 640 / max(im.shape[:2]))
    if not found:
        raise SystemExit(f"{ref}: no face found")
    _, away, want = max(found, key=lambda x: x[0])
    if away:
        print(f"{ref}: the face looks away, take another frame")
    for clip in clips:
        with av.open(clip) as c:
            fr = [x.to_ndarray(format="bgr24") for x in c.decode(video=0)]
        got = []
        for i in range(0, len(fr), max(1, len(fr) // 40)):
            s = [same.match(want, f, cv2.FaceRecognizerSF_FR_COSINE) for _, turned, f in faces(fr[i], 2) if not turned]
            got += [max(s)] if s else []
        print(f"{clip}: " + (f"median {np.median(got):.2f} over {len(got)} frames" if got else "no face toward the camera"))
