"""Lays a voice over a clip, lowering the clip's own sound: python narrate.py clip.mp4 voice.wav out.mp4 [start_seconds]

The picture is copied untouched; only the sound is encoded again.
"""
import sys

import av
import numpy as np

clip, voice, out = sys.argv[1:4]
start = float(sys.argv[4]) if len(sys.argv) > 4 else 0.5
RATE = 48000


def sound(path):
    with av.open(path) as c:
        r = av.AudioResampler("fltp", "stereo", RATE)
        parts = [f.to_ndarray() for x in c.decode(audio=0) for f in r.resample(x)] + [f.to_ndarray() for f in r.resample(None)]
    return np.concatenate(parts, axis=1)


bed, speech = sound(clip), sound(voice)
at = int(start * RATE)
if at + speech.shape[1] > bed.shape[1]:
    sys.exit(f"The voice ends at {(at + speech.shape[1]) / RATE:.2f} s, after the clip's {bed.shape[1] / RATE:.2f} s")
speech = speech / abs(speech).max() * 0.85
gain = np.ones(bed.shape[1])
gain[at:at + speech.shape[1]] = 0.2
ramp = int(0.15 * RATE)
gain = np.convolve(np.pad(gain, ramp // 2, mode="edge"), np.ones(ramp) / ramp, mode="same")[ramp // 2:ramp // 2 + bed.shape[1]]
mix = bed * gain * 0.5
mix[:, at:at + speech.shape[1]] += speech
mix = np.clip(mix, -0.98, 0.98).astype(np.float32)

with av.open(clip) as src, av.open(out, "w") as dst:
    v_in = src.streams.video[0]
    v_out = dst.add_stream_from_template(v_in)
    a_out = dst.add_stream("aac", rate=RATE, layout="stereo")
    a_out.bit_rate = 192000
    for p in src.demux(v_in):
        if p.dts is not None:
            p.stream = v_out
            dst.mux(p)
    frame = av.AudioFrame.from_ndarray(np.ascontiguousarray(mix), format="fltp", layout="stereo")
    frame.sample_rate = RATE
    frame.pts = 0
    for p in a_out.encode(frame) + a_out.encode(None):
        dst.mux(p)
print(f"{out}: voice from {start:.2f} s to {start + speech.shape[1] / RATE:.2f} s of {bed.shape[1] / RATE:.2f} s")
