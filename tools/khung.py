"""Full-size frames of one clip side by side: khung.py out.png clip.mp4 FRAME [FRAME ...]  (first, middle, last: a quick review)."""
import sys

import av
from PIL import Image

out, clip, *idx = sys.argv[1:]
idx = [int(i) for i in idx]
with av.open(clip) as f:
    fr = {i: x.to_image() for i, x in enumerate(f.decode(video=0)) if i in idx}
    n = f.streams.video[0].frames
if gone := [i for i in idx if i not in fr]:
    sys.exit(f"{clip} has no frame {', '.join(map(str, gone))} (0 to {n - 1})")
ims = [fr[i] for i in idx]
w, h = ims[0].size
sh = Image.new("RGB", (w * len(ims) + 4 * (len(ims) - 1), h))
for k, m in enumerate(ims):
    sh.paste(m, (k * (w + 4), 0))
sh.save(out)
print(out, sh.size)
