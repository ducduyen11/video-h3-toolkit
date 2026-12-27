r"""One still with MiniMax-H3-Image through ComfyUI: a picture from words, or an edit of pictures. For first pictures of scenes; nothing leaves this PC.

    PY tools\anh.py NAME --prompt-file P.txt [--image A.png [--image B.png]] [--size 1920x3456] [--seed 1]

PY: see the README. --image: names in ComfyUI's input folder; the prompt calls them <Picture 1>,
<Picture 2>, the first is the one to edit. The result goes to output\NAME_00001_.png. The model wants long, exact descriptions, 4 to 20 megapixels, sides that
are multiples of 32 (1920x3456 = four times a small take) and always its 6 steps. tools\download.py image fetches it. It has
its own licence: read it at huggingface.co/MiniMaxAI/MiniMax-H3-Image before you use it for work.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import video                                                            # noqa: E402


def graph(a):
    w, h = map(int, a.size.split("x"))
    assert w % 32 == 0 and h % 32 == 0, "both sides must be multiples of 32"
    g = {
        "unet": ("UNETLoader", {"unet_name": r"anh\minimax_h3_image_pruned_int8_convrot.safetensors", "weight_dtype": "default"}),
        "clip": ("CLIPLoader", {"clip_name": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "type": "minimax", "device": "default"}),
        "vae": ("VAELoader", {"vae_name": r"anh\minimax_h3_image_vae_fp16.safetensors"}),
        "cond": ("MiniMaxH3ImageConditioning", {"clip": ["clip", 0], "vae": ["vae", 0], "prompt": Path(a.prompt_file).read_text(encoding="utf-8").strip(),
                                                "width": w, "height": h}),
        "none": ("ConditioningZeroOut", {"conditioning": ["cond", 0]}),
        "sample": ("KSampler", {"model": ["unet", 0], "positive": ["cond", 0], "negative": ["none", 0], "latent_image": ["cond", 1], "seed": a.seed, "steps": 6,
                                "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}),
        "image": ("VAEDecode", {"samples": ["sample", 0], "vae": ["vae", 0]}),
        "save": ("SaveImage", {"images": ["image", 0], "filename_prefix": a.name}),
    }
    for i, name in enumerate(a.image, 1):
        g[f"load{i}"] = ("LoadImage", {"image": name})
        g["cond"][1][f"images.image_{i}"] = [f"load{i}", 0]
    return {k: {"class_type": t, "inputs": i} for k, (t, i) in g.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--prompt-file", required=True)
    p.add_argument("--image", action="append", default=[])
    p.add_argument("--size", default="1920x3456")
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()
    video.run(graph(a), {"name": a.name, "model": "MiniMax-H3-Image int8", "size": a.size, "seed": a.seed, "image": a.image, "prompt_file": a.prompt_file})
