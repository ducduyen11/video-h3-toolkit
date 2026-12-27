r"""Even movement: H3's takes run at 24 pictures a second, but what they show moves as in a 30-picture film of which every fifth picture was dropped: three
steps of one length, then one of double length, six times a second (measured on 15 of 15 takes). On faces nobody sees it,
on somebody who walks or a scooter that is pushed out it is a stutter. The cure: a film of 30 pictures a second in which the missing picture is
made from its two neighbours; four of five pictures stay H3's own.

The picture in between is made by RIFE v4.26 (models\frame_interpolation\rife_v4.26.safetensors), 1.2 s each on the processor. OpenCV's optical flow
tore the edges of somebody who walks past, although --thu gave good numbers; with the door's slats it is the other way round. Look at the pictures.

    PY tools\deu.py TAKE.mp4 ...                 prints where the double step lies (0 to 3) and how plain it is (1.0 = no stutter)
    PY tools\deu.py --thu TAKE.mp4 A B           hides every second picture from A to B, makes it anew, says how near it comes (dB; plain mixing beside it)

phase(path) -> p: the step from picture i to i+1 is the double one if i % 4 == p.   Clock(p).at(x) -> (i0, i1, t): the pictures for the moment x, counted in
pictures of the take, and how far it lies from the first to the second; i0 == i1: H3's own.   middle(a, b, t) -> the picture between the two.
Pace(steps): a clock for a stretch that beats otherwise, by the measured lengths of its four steps.
"""
import os
import sys
from functools import lru_cache
from threading import Lock

import av
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import h3config                                                         # noqa: E402

COMFY = str(h3config.COMFY)
RIFE = str(h3config.MODELS / "frame_interpolation" / "rife_v4.26.safetensors")


def grey(path):
    with av.open(str(path)) as c:
        out = []
        for f in c.decode(video=0):
            a = f.to_ndarray(format="gray")
            out.append(cv2.resize(a, (270, round(a.shape[0] * 270 / a.shape[1])), interpolation=cv2.INTER_AREA))
    return out


@lru_cache(None)
def phase(path, tell=False):
    """Where the double step lies. Every step is held against those around it, and only what moves in the picture counts."""
    f = grey(path)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    s = []
    for a, b in zip(f, f[1:]):
        m = np.hypot(*dis.calc(a, b, None).transpose(2, 0, 1))
        s.append(m[m >= np.percentile(m, 80)].mean())
    s = np.array(s)
    near = np.convolve(np.pad(s, (2, 1), mode="edge"), np.ones(4) / 4, "valid")
    share, weight = s / np.maximum(near, 1e-3), np.minimum(near, 2.0)
    by = np.array([(share[p::4] * weight[p::4]).sum() / weight[p::4].sum() for p in range(4)])
    p = int(by.argmax())
    return (p, float(by[p] / np.delete(by, p).mean())) if tell else p


class Clock:
    def __init__(self, p):
        self.p = p

    def when(self, i):
        """The moment that picture i shows, in thirtieths of a second."""
        return i + (i - self.p + 3) // 4

    def at(self, x):
        u = int(np.floor(x * 1.25 + (3 - self.p) / 4 - 0.375 + 0.5 + 1e-6))
        i = max(int(x) - 3, 0)
        while self.when(i + 1) <= u:
            i += 1
        return (i, i, 0.0) if self.when(i) >= u else (i, i + 1, 0.5)


class Pace:
    """A clock from the lengths of the steps after pictures 0, 1, 2, 3 (then again), together 4. A picture of H3's that lies near enough is taken."""

    def __init__(self, steps, near=0.12):
        self.t, self.near = np.concatenate([[0.0], np.cumsum(np.tile(np.array(steps) * 4 / sum(steps), 250))]), near

    def at(self, x):
        i = int(np.searchsorted(self.t, x, "right")) - 1
        t = (x - self.t[i]) / (self.t[i + 1] - self.t[i])
        if min(x - self.t[i], self.t[i + 1] - x) < self.near:
            i, t = i + round(t), 0.0
        return (i, i + (t > 0), float(t))


@lru_cache(None)
def net():
    """RIFE v4.26 with ComfyUI's own code, on the processor: the card stays with whoever has it."""
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    sys.path.append(COMFY)
    import comfy.cli_args
    comfy.cli_args.args.cpu = True
    from comfy_extras.frame_interpolation_models.ifnet import IFNet, detect_rife_config
    from safetensors.torch import load_file
    w = {k: v for k, v in load_file(RIFE).items() if not k.startswith(("teacher.", "caltime."))}
    head, channels = detect_rife_config(w)
    made = IFNet(head_ch=head, channels=channels)
    made.load_state_dict(w)
    return made.eval().float()


ONE = Lock()                                                                 # the net keeps a grid for one size at a time


def middle(a, b, t=0.5):
    """The picture between a and b (0 to 255), as floats."""
    import torch
    with ONE:
        rife = net()
        h, w = a.shape[:2]
        pair = [torch.nn.functional.pad(torch.from_numpy(np.ascontiguousarray(i, np.float32)).permute(2, 0, 1)[None] / 255, (0, -w % 64, 0, -h % 64), mode="reflect")
                for i in (a, b)]
        with torch.inference_mode():
            made = rife(*pair, t)[0, :, :h, :w].permute(1, 2, 0).numpy() * 255
    # carrying and mixing soften: the made picture gets as much fine detail as its neighbours have, or the film's sharpness beats six times a second
    k = max(1.0, w / 540)
    fine = lambda i: float(np.std(i - cv2.GaussianBlur(i, (0, 0), 0.7 * k)))
    lacks = min((fine(a.astype(np.float32)) + fine(b.astype(np.float32))) / 2 / max(fine(made), 1e-9), 1.8) - 1
    return made + (made - cv2.GaussianBlur(made, (0, 0), 0.7 * k)) * max(lacks, 0)


class Even:
    """Things of a take (pictures, or places measured in them) read at any moment, counted in pictures of the take: out[12.8]. pick(i) gives the one of
    picture i, last is the last picture there is; mix(a, b, t) makes the one between two."""

    def __init__(self, clock, pick, last, mix=middle):
        self.clock, self.pick, self.last, self.mix = clock, pick, last, mix

    def __len__(self):
        return self.last + 1

    def __getitem__(self, x):
        a, b, t = self.clock.at(max(float(x), 0.0))
        a, b = min(a, self.last), min(b, self.last)
        return self.pick(a) if a == b else self.mix(self.pick(a), self.pick(b), t)


def pictures(clock, pick, last):
    """Even for pictures of 0 to 255."""
    return Even(clock, pick, last, lambda a, b, t: middle(a, b, t).round().clip(0, 255).astype(np.uint8))


def places(clock, a):
    """Even for an array with one entry per picture."""
    return Even(clock, a.__getitem__, len(a) - 1, lambda p, q, t: p + (q - p) * t)


def trial(path, first, last):
    with av.open(path) as c:
        f = [i.to_ndarray(format="rgb24").astype(np.float32) for j, i in enumerate(c.decode(video=0)) if first <= j <= last]
    p, like = phase(path), lambda a, b: 10 * np.log10(255 ** 2 / ((a.clip(0, 255) - b) ** 2).mean())
    out = []
    for i in range(1, len(f) - 1):
        if (first + i - 1) % 4 != p and (first + i) % 4 != p:             # two single steps: together as long as the double one
            made = middle(f[i - 1], f[i + 1])
            out.append((like(made, f[i]), like((f[i - 1] + f[i + 1]) / 2, f[i]), like(f[i - 1], f[i])))
    print(f"{path}: made anew {np.mean([o[0] for o in out]):.1f} dB (worst {min(o[0] for o in out):.1f}), mixed {np.mean([o[1] for o in out]):.1f}, the one before {np.mean([o[2] for o in out]):.1f}, {len(out)} pictures")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--thu"]:
        trial(sys.argv[2], *map(int, sys.argv[3:5]))
    else:
        for name in sys.argv[1:]:
            print(f"{name}: double step after pictures {phase(name)}, {phase(name) + 4}, ...; {phase(name, True)[1]:.2f} times the others")
