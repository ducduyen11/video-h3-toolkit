r"""Makes only the sound of a finished take anew; the picture stays as it is.

    PY tools\lam-lai-tieng.py TAKE.mp4 NAME --prompt-file P.txt [--image FIRST.png] [--voice WHO.wav] [--seed 1] [--steps 12] [--denoise 0.9] [--size 192x320]

TAKE: a file of ComfyUI's output folder. The words, the first picture and the voice sample are those of the take. H3 runs without the turbo LoRA, over a small
copy of the picture that is frozen (the lips still lead the sound), and begins at its own old sound with --denoise of noise on it. After Thefrizzy1's
workflow h3-ultimate-12gb v3.1.0 (MIT): simple, 12 steps, 0.9, euler, shift 12:3, a picture of about 57,600 px; core nodes only.
Result: output\NAME_00001_.mp4 (the pictures of TAKE copied, not packed again, with the new sound) and output\NAME-tieng_*.flac; logged in runs.jsonl.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shutil  # noqa: E402

import video  # noqa: E402


def graph(a, frames):
    """video.py's own graph for the same words, picture and voice at the small size; then the picture is frozen and only the sound is sampled."""
    argv = [a.name, "--prompt-file", a.prompt_file, "--size", a.size, "--frames", str(frames), "--steps", str(a.steps), "--lora", "0", "--seed", str(a.seed),
            "--sampler", "euler", "--shift", "12:3"]
    for option, value in (("--image", a.image), ("--voice", a.voice)):
        argv += [option, value] if value else []
    g, record = video.build(argv)
    w, h = map(int, a.size.split("x"))
    new = {
        "take": ("LoadVideo", {"file": f"tieng-{a.name}.mp4"}),
        "takeparts": ("GetVideoComponents", {"video": ["take", 0]}),
        "little": ("ImageScale", {"image": ["takeparts", 0], "upscale_method": "area", "width": w, "height": h, "crop": "center"}),
        "picture": ("VAEEncode", {"pixels": ["little", 0], "vae": ["vvae", 0]}),
        "frozen": ("LTXVFreezeLatent", {"latent": ["picture", 0]}),
        "old": ("VAEEncodeAudio", {"audio": ["takeparts", 1], "vae": ["avae", 0]}),
        "both": ("LTXVConcatAVLatent", {"video_latent": ["frozen", 0], "audio_latent": ["old", 0]}),
        "keep": ("SaveAudio", {"audio": ["sound", 0], "filename_prefix": f"{a.name}-tieng"}),
    }
    for k in ("frames", "video", "save"):
        del g[k]
    g |= {k: {"class_type": t, "inputs": i} for k, (t, i) in new.items()}
    g["sigmas"]["inputs"]["denoise"] = a.denoise
    g["sample"]["inputs"]["latent_image"] = ["both", 0]
    return g, record | {"sound_only": a.take, "denoise": a.denoise}


def join(take, sound, out):
    """The take's pictures, copied packet by packet, with another sound."""
    import av
    with av.open(str(take)) as p, av.open(str(sound)) as s, av.open(str(out), "w") as c:
        v = c.add_stream_from_template(p.streams.video[0])
        rate = s.streams.audio[0].rate
        t = c.add_stream("aac", rate=rate, layout="stereo")
        t.bit_rate = 192000
        for packet in p.demux(p.streams.video[0]):
            if packet.dts is not None:
                packet.stream = v
                c.mux(packet)
        to = av.AudioResampler("fltp", "stereo", rate)
        for f in [*s.decode(audio=0), None]:
            for g in to.resample(f):
                for packet in t.encode(g):
                    c.mux(packet)
        for packet in t.encode(None):
            c.mux(packet)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("take")
    p.add_argument("name")
    p.add_argument("--prompt-file", required=True)
    p.add_argument("--image")
    p.add_argument("--voice")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--denoise", type=float, default=0.9)
    p.add_argument("--size", default="192x320")
    a = p.parse_args()
    from upscale import count
    take = video.ROOT / "output" / a.take
    g, record = graph(a, count(take))
    shutil.copyfile(take, video.ROOT / "input" / f"tieng-{a.name}.mp4")
    video.run(g, record)
    sound = sorted((video.ROOT / "output").glob(f"{a.name}-tieng_*.flac"))[-1]
    join(take, sound, video.ROOT / "output" / f"{a.name}_00001_.mp4")
