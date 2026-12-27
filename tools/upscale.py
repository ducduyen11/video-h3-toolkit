r"""Enlarges a finished clip with SeedVR2 3B in the local ComfyUI; the sound is copied.

python upscale.py IN.mp4 NAME --size 1088x1920 [--colour lab] [--seed 1] [--overlap 2] [--chunk 125] [--model FILE] [--detail 1.0]

SeedVR2 restores a whole clip in one step. 124 frames at 1088x1920 fit in 16 GB in one part (about 6 minutes, 16.0 GB). A longer
clip needs --overlap 2: it is split into parts of --chunk frames that share that many latent frames (4 frames each) and are faded
into each other. 125 = 32 latent frames, the largest part this card has proved; 362 frames become exactly three parts.
Never ComfyUI's own chunking_mode "auto": it holds back 10.7 GB, so on this card it cut one long take into parts of 9 frames and
another into single frames, and what is restored alone changes from part to part.
--model relayvsr_x2_lightx2v_int8_convrot.safetensors takes RelayVSR 2x instead (for quick review copies): it draws every 15th
frame and a small decoder carries that through all others, so the clip is never cut; --detail 0..1 is how much it may add. Twice
the size of the take comes out (960x1728 for 480x864); the step to --size is a plain enlargement with the same centre trim as SeedVR2's,
so the copies of both lie on each other. The graph is that of
Comfy's own template (utility_relayvsr_video_x2_upscale). relayvsr_x4_int8_convrot.safetensors: the same at four times the size, then
tools\\on-net.py steadies it; on a card held to 16 GB others saw it spill at larger takes than ours. --model seedvr2_3b_old_int8_convrot.safetensors: the older, smoother one.
The result goes to output\\NAME_*.mp4 (H.264, CRF 10: it is material for the edit) and the run is logged in runs.jsonl.
The night runner (quay-dem\dem.py, kind "hd") builds the same graph with build(). By hand use ComfyUI's Python: it counts the frames.
"""
import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))          # the embedded Python does not look beside the script
from video import ROOT, run  # noqa: E402

MODEL = "seedvr2_3b_int8_convrot.safetensors"
CHUNK = 125
RELAY = "relayvsr_x"                                                      # what the names of RelayVSR files begin with; 2 or 4 follows


def parts(text):
    n = int(text)
    if n < 5 or n % 4 != 1:
        raise argparse.ArgumentTypeError("must be 4n+1 frames, at least 5: 61, 93, 125")
    return n


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("clip")
    p.add_argument("name")
    p.add_argument("--size", required=True)
    p.add_argument("--colour", default="lab", choices=["lab", "wavelet", "adain", "none"])
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--overlap", type=int, default=-1, help="-1: one part; 0 and up: split the clip, with that many latent frames shared")
    p.add_argument("--detail", type=float, default=1.0, help="RelayVSR only: 0..1, how much of the detail it adds is kept")
    p.add_argument("--chunk", type=parts, default=CHUNK, help="frames in a part when the clip is split, 4n+1")
    return p


def copy_name(name):
    """The clip's copy in ComfyUI's input folder, which LoadVideo reads."""
    return f"hd-{name}.mp4"


def build(source, name, size, colour="lab", seed=1, model=MODEL, overlap=-1, chunk=CHUNK, detail=1.0):
    """The graph and its record. source: the clip's file name (only recorded); the graph reads copy_name(name) from input."""
    width, height = map(int, size.split("x"))
    if model.startswith(RELAY):
        return relay(source, name, size, seed, model, detail)
    g = {
        "unet": ("UNETLoader", {"unet_name": model, "weight_dtype": "default"}),
        "vae": ("VAELoader", {"vae_name": "seedvr2_ema_vae_fp16.safetensors"}),
        "load": ("LoadVideo", {"file": copy_name(name)}),
        "parts": ("GetVideoComponents", {"video": ["load", 0]}),
        "big": ("ImageScale", {"image": ["parts", 0], "upscale_method": "lanczos", "width": width, "height": height, "crop": "center"}),
        "pre": ("SeedVR2Preprocess", {"resized_images": ["big", 0]}),
        "latent": ("VAEEncode", {"pixels": ["pre", 0], "vae": ["vae", 0]}),
        "cond": ("SeedVR2Conditioning", {"model": ["unet", 0], "vae_conditioning": ["latent", 0]}),
        "sample": ("KSampler", {"model": ["unet", 0], "positive": ["cond", 0], "negative": ["cond", 1], "latent_image": ["latent", 0],
                                "seed": seed, "steps": 1, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}),
        "frames": ("VAEDecode", {"samples": ["sample", 0], "vae": ["vae", 0]}),
        "post": ("SeedVR2PostProcessing", {"images": ["frames", 0], "original_resized_images": ["big", 0], "color_correction_method": colour}),
        "video": ("CreateVideo", {"images": ["post", 0], "audio": ["parts", 1], "fps": ["parts", 2]}),
        "save": ("SaveVideo", {"video": ["video", 0], "filename_prefix": name, "format": "mp4", "format.codec": "h264",
                               "format.codec.encoding": "re-encode", "format.codec.encoding.crf": 10.0}),
    }
    if overlap >= 0:
        g["split"] = ("SeedVR2TemporalChunk", {"latent": ["latent", 0], "temporal_overlap": overlap, "chunking_mode": "manual",
                                                "chunking_mode.frames_per_chunk": chunk})
        g["cond"][1]["vae_conditioning"] = g["sample"][1]["latent_image"] = ["split", 0]
        g["join"] = ("SeedVR2TemporalMerge", {"latents": ["sample", 0], "temporal_overlap": ["split", 1]})
        g["frames"][1]["samples"] = ["join", 0]
    return ({k: {"class_type": t, "inputs": i} for k, (t, i) in g.items()},
            {"name": name, "model": model, "source": source, "size": size, "colour": colour, "seed": seed, "overlap": overlap,
             "chunk": chunk if overlap >= 0 else None})


def relay(source, name, size, seed, model, detail):
    width, height = map(int, size.split("x"))
    if not 0 <= detail <= 1:
        raise SystemExit(f"--detail {detail}: 0 to 1")
    g = {
        "unet": ("UNETLoader", {"unet_name": model, "weight_dtype": "default"}),
        "vae": ("VAELoader", {"vae_name": f"relayvsr_flash_vae_x{model[len(RELAY)]}_fp32.safetensors"}),
        "load": ("LoadVideo", {"file": copy_name(name)}),
        "parts": ("GetVideoComponents", {"video": ["load", 0]}),
        "cond": ("RelayVSRConditioning", {"model": ["unet", 0], "images": ["parts", 0]}),
        "sample": ("KSampler", {"model": ["unet", 0], "positive": ["cond", 0], "negative": ["cond", 0], "latent_image": ["cond", 1],
                                "seed": seed, "steps": 1, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}),
        "frames": ("VSRDecode", {"vae": ["vae", 0], "samples": ["sample", 0], "images": ["parts", 0], "detail": detail}),
        "big": ("ImageScale", {"image": ["frames", 0], "upscale_method": "lanczos", "width": width, "height": height, "crop": "center"}),
        "video": ("CreateVideo", {"images": ["big", 0], "audio": ["parts", 1], "fps": ["parts", 2]}),
        "save": ("SaveVideo", {"video": ["video", 0], "filename_prefix": name, "format": "mp4", "format.codec": "h264",
                               "format.codec.encoding": "re-encode", "format.codec.encoding.crf": 10.0}),
    }
    return ({k: {"class_type": t, "inputs": i} for k, (t, i) in g.items()},
            {"name": name, "model": model, "source": source, "size": size, "seed": seed, "detail": detail, "overlap": -1, "chunk": None})


def in_one_part(model):
    """RelayVSR goes through a clip of any length by itself; SeedVR2 holds CHUNK frames."""
    return model.startswith(RELAY)


def count(clip):
    import av
    with av.open(str(clip)) as c:
        return c.streams.video[0].frames or sum(1 for _ in c.decode(video=0))


if __name__ == "__main__":
    a = parser().parse_args()
    if a.overlap < 0 and not in_one_part(a.model) and (n := count(a.clip)) > CHUNK:
        raise SystemExit(f"{n} frames do not fit the card in one part: add --overlap 2")
    shutil.copyfile(a.clip, ROOT / "input" / copy_name(a.name))
    run(*build(str(Path(a.clip).name), a.name, a.size, a.colour, a.seed, a.model, a.overlap, a.chunk, a.detail))
