"""rang.py OUT.png STEM x0,y0,x1,y1 FROM TO : mouth, picture by picture, 12 a row."""
import sys, av
from pathlib import Path
from PIL import Image, ImageDraw
sys.path.insert(0, str(Path(__file__).resolve().parent))
import h3config                                                         # noqa: E402
out,stem,box,a,b=sys.argv[1:]; x0,y0,x1,y1=map(int,box.split(',')); a,b=int(a),int(b)
v=[f.to_image() for f in av.open(str(h3config.OUTPUT / f'{stem}_00001_.mp4')).decode(video=0)]
w=160; h=round(w*(y1-y0)/(x1-x0)); n=min(b,len(v)-1)-a+1; o=Image.new('RGB',(12*(w+3),(n+11)//12*(h+3)),'red'); d=ImageDraw.Draw(o)
for k in range(n): x,y=(k%12)*(w+3),(k//12)*(h+3); o.paste(v[a+k].crop((x0,y0,x1,y1)).resize((w,h),Image.LANCZOS),(x,y)); d.text((x+3,y+2),str(a+k),fill='yellow')
o.save(out); print(o.size,len(v))
