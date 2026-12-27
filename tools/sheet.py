"""Contact sheet of clips: sheet.py out.png step clip.mp4 [clip.mp4 ...]  (one row per clip, every step-th frame, frame number on top)."""
import sys
import av
from PIL import Image, ImageDraw
out, step, *clips = sys.argv[1:]
rows = []
for c in clips:
    with av.open(c) as f:
        ims = [(i, x.to_image()) for i, x in enumerate(f.decode(video=0)) if i % int(step) == 0]
    h = 330 if ims[0][1].height > ims[0][1].width else 200
    row = Image.new("RGB", (sum(round(m.width * h / m.height) + 3 for _, m in ims), h))
    x = 0
    for i, m in ims:
        m = m.resize((round(m.width * h / m.height), h), Image.LANCZOS)
        ImageDraw.Draw(m).text((4, 2), str(i), fill=(255, 60, 60))
        row.paste(m, (x, 0))
        x += m.width + 3
    rows.append(row)
sh = Image.new("RGB", (max(r.width for r in rows), sum(r.height + 4 for r in rows)))
y = 0
for r in rows:
    sh.paste(r, (0, y))
    y += r.height + 4
sh.save(out)
print(sh.size)
