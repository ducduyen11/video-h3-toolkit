r"""Downloads ComfyUI and the model files, resumable, each checked against its published SHA-256.

    python tools\download.py base      ComfyUI portable 0.48.0 and MiniMax H3 with its 4-step turbo LoRA (37 GB and ComfyUI)
    python tools\download.py sharpen   SeedVR2 3B, the newer and the older weights (7.4 GB)
    python tools\download.py relay     RelayVSR 2x and 4x (10.6 GB)
    python tools\download.py image     MiniMax-H3-Image, for first pictures (22.2 GB)
    python tools\download.py checks    YuNet and SFace: find and compare faces (39 MB)
    python tools\download.py even      RIFE v4.26, for deu.py (20 MB)
    python tools\download.py ear       the Vietnamese speech recogniser of nghe.py (77 MB)
    python tools\download.py more      8-step turbo LoRA, ControlNet for --redraw, latent upscaler for --refine (7.2 GB)
    add --list                         only shows the files and their sizes

Files go to comfy_root of config.json. Every model has its own licence, linked in the README: read it before you download.
"""
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h3config                                                         # noqa: E402

ROOT, MODELS = h3config.ROOT, h3config.MODELS
UA = {"User-Agent": "python-client"}
COMFY_TAG = "v0.48.0"
COMFY_ASSET = "ComfyUI_windows_portable_nvidia.7z"

# (repo, commit, file, folder). Pinned to a commit, so everybody gets the files these tools were tried with.
H3 = "Comfy-Org/MiniMax-H3", "4b53a35191437de05370da548e59aeabe2a5a09a"
SEED = "Comfy-Org/SeedVR2", "a31b4bb015e3c4c5e0f518cfbe071c808e3929ce"
RELAY = "Comfy-Org/RelayVSR", "202c35eb0a5bb64b7017d5a09ea9acea87b7a081"
IMAGE = "Comfy-Org/MiniMax-H3-Image", "bacff39403ac8e4a4cb6e34d5a130455b3da3bf2"
EAR = "csukuangfj/sherpa-onnx-zipformer-vi-int8-2025-04-20", "b2745a435379992ad3f299635468db0c34918e1e"
SETS = {
    "base": [(*H3, name, MODELS / name.split("/")[0]) for name in (
        "diffusion_models/minimax_h3_fl2va_pruned_w6a8.safetensors",
        "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        "vae/minimax_h3_video_vae_int8_convrot.safetensors",
        "vae/minimax_h3_audio_vae_fp32.safetensors",
        "loras/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors")],
    "sharpen": [(*SEED, name, MODELS / name.split("/")[0]) for name in (
        "vae/seedvr2_ema_vae_fp16.safetensors",
        "diffusion_models/seedvr2_3b_int8_convrot.safetensors",
        "diffusion_models/seedvr2_3b_old_int8_convrot.safetensors")],
    "relay": [(*RELAY, name, MODELS / name.split("/")[0]) for name in (
        "diffusion_models/relayvsr_x2_lightx2v_int8_convrot.safetensors", "vae/relayvsr_flash_vae_x2_fp32.safetensors",
        "diffusion_models/relayvsr_x4_int8_convrot.safetensors", "vae/relayvsr_flash_vae_x4_fp32.safetensors")],
    "image": [(*IMAGE, name, MODELS / name.split("/")[0] / "anh") for name in (          # anh.py looks for them in these two subfolders
        "vae/minimax_h3_image_vae_fp16.safetensors", "diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors")],
    "checks": [("opencv/face_detection_yunet", "3cc26e7f1014a5ee5d74a42acee58bafc9d0a310", h3config.YUNET.name, h3config.YUNET.parent),
               ("opencv/face_recognition_sface", "3d7082438a6e4551e840c9b2bb60b71e8da4b524", h3config.SFACE.name, h3config.SFACE.parent)],
    "even": [("Comfy-Org/Frame-Interpolation", "aa7009be4d1471ea0bac91d6fe4d7e4b637cbbfc", "frame_interpolation/rife_v4.26.safetensors",
              MODELS / "frame_interpolation")],
    "ear": [(*EAR, name, h3config.EAR_MODEL) for name in (
        "encoder-epoch-12-avg-8.int8.onnx", "decoder-epoch-12-avg-8.onnx", "joiner-epoch-12-avg-8.int8.onnx", "bpe.model", "tokens.txt", "README.md")],
    "more": [("lightx2v/Minimax-h3-Turbo", "ff0edf44b7a96e1b1b4a0c84287dfe9f6a7d133e", "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors", MODELS / "loras"),
             (*H3, "model_patches/minimax_h3_fun_controlnet_union_2.0_pruned_int8_convrot.safetensors", MODELS / "model_patches"),
             ("LBH-123-AI/Minimax_h3_latent_Upscaler", "ac1ced10fad08fc720546129b2470cbc1d9979dc",
              "minimax_h3_latent_upscaler_3d_conv_v1/minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors", MODELS / "latent_upscale_models")],
}


def get_json(url):
    return json.load(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def blob_sha1(path):
    """Git's own checksum, the only one Hugging Face gives for small files that are not in its large-file store."""
    data = Path(path).read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def fetch(url, dest, size, digest, check=sha256):
    if ONLY_LIST:
        print(f"{size / 1e9:8.3f} GB  {dest}", flush=True)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size == size:
        print(f"have {dest.name}", flush=True)
        return
    part = dest.with_name(dest.name + ".part")
    began = time.time()
    code = subprocess.run(["curl.exe", "-sSfL", "-C", "-", "--retry", "20", "--retry-delay", "5", "--retry-all-errors", "-o", str(part), url]).returncode
    if code:
        sys.exit(f"FAILED {dest.name}: curl exit {code}")
    if part.stat().st_size != size:
        sys.exit(f"FAILED {dest.name}: {part.stat().st_size} bytes, expected {size}")
    if check(part) != digest:
        sys.exit(f"FAILED {dest.name}: checksum differs")
    os.replace(part, dest)
    print(f"ok {dest.name} {size / 1e9:.2f} GB in {time.time() - began:.0f} s, {check.__name__} matches", flush=True)


def fetch_set(rows):
    trees = {}
    for repo, commit, name, folder in rows:
        if (repo, commit) not in trees:
            trees[repo, commit] = {f["path"]: f for f in get_json(f"https://huggingface.co/api/models/{repo}/tree/{commit}?recursive=true")}
        meta = trees[repo, commit][name]
        big = meta.get("lfs")
        fetch(f"https://huggingface.co/{repo}/resolve/{commit}/{name}", folder / Path(name).name, meta["size"],
              big["oid"] if big else meta["oid"], sha256 if big else blob_sha1)


if __name__ == "__main__":
    wanted = [a for a in sys.argv[1:] if a != "--list"]
    ONLY_LIST = "--list" in sys.argv
    if not wanted or any(w not in SETS for w in wanted):
        sys.exit(__doc__)
    for what in wanted:
        if what == "base":
            release = get_json(f"https://api.github.com/repos/Comfy-Org/ComfyUI/releases/tags/{COMFY_TAG}")
            asset = next(a for a in release["assets"] if a["name"] == COMFY_ASSET)
            fetch(asset["browser_download_url"], ROOT / "dl" / COMFY_ASSET, asset["size"], asset["digest"].removeprefix("sha256:"))
        fetch_set(SETS[what])
    if not ONLY_LIST:
        print("DONE", *wanted, flush=True)
