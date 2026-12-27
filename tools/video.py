r"""Runs one MiniMax H3 clip through the local ComfyUI and logs time, peak VRAM and peak RAM.

python video.py NAME --prompt-file p.txt --size 1280x736 --frames 124 [--image a.png] [--last z.png] [--audio a.wav] [--audio-at 0]
                [--steps 8] [--lora 0.8] [--seed 1] [--pin 28:mouth-closed.png]... [--guide-clip 0:before.mp4:22]...
                [--windows 124:39:4] [--refine 736x1280 --refine-steps 4 --refine-denoise 0.35] [--bypass] [--shift 6:3]
                [--ref face.png]... [--voice who.wav]... [--redraw take.mp4:mask.mp4[:1.0]] [--sparse 20] [--sampler euler]

Images, audio and videos are file names in ComfyUI's input folder. Results go to output\NAME_*.mp4 and runs.jsonl.
--lora 0 turns the turbo LoRA off (then use 20 steps). --pin FRAME:IMAGE makes the clip pass through that picture at that
frame (-1 is the last one); repeat it for several pictures. --last IMAGE ends the clip on that picture and, like --image,
shows it to the text encoder too (a pin is latent only). --audio-at FRAME starts the voice guide at that frame.
--guide-clip FRAME:VIDEO[:N] anchors the last N frames of VIDEO (5, 22, 39... frames; 22 if left out), with their sound, at
FRAME of the new clip: at 0 the new clip carries on VIDEO's motion and sound (leave --image out). VIDEO is taken as 24 fps.
--windows LEN:OVERLAP[:SEQSTEPS] samples a long take in overlapping windows of LEN frames (both 17k+5, like 124:39); the
first SEQSTEPS steps go window by window, each carrying on from the one before. Experimental.
--bypass computes the turbo LoRA beside the model. Merged into the 6-bit weights, as without this option, it keeps only 63-83 % of its
effect (the 8-step file 16-40 %) and the weights get noisier (computed on the processor); 0.8 merged is about 0.6 here.
--shift VIDEO:SOUND sets how the steps are shared between rough shapes and fine detail; H3's own is 12:3, the makers trained the 4-step
768p LoRA at 6:3.
--ref IMAGE: a picture of how a face or a thing looks, not of a moment (tight, plain ground, about 0.4 megapixel: small crops must be
enlarged first). The words call them <Picture 1>, <Picture 2>...: first --image, then --last, then every --ref in order.
--voice WAV: how a speaker sounds (2 to 15 s of one voice), not what is said: H3 speaks the line of the prompt itself in that voice. The words call it <Audio 1>,
<Audio 2>... Not together with --audio, which lays a finished recording under the lips. With --voice or --ref the first and last pictures become pins.
--redraw TAKE:MASK[:STRENGTH]: films a region of a finished take anew: white in MASK is new, the rest guides it (H3 Fun ControlNet). Both
are clips of the same length and size; tools\ve-lai.py makes them and lays the region back into the take.
--sparse PERCENT keeps only that share of the links between far picture cells (spark-attn 20): for takes from 226 frames on, not proven yet; on one card 24 to 28 % faster from 141 frames on.
--refine enlarges the finished latent with the H3 latent upscaler and lets H3 redraw the last part of the schedule at that
size: the take stays the same, the detail is new. Pictures, pins and guide clips are encoded again at that size (give
--guide-clip the sharp file); windows apply to both passes. The sound comes from the first pass. Keep the shape of the first
size (480x864 -> 704x1280, 864x480 -> 1280x704): another shape is stretched.
"""
import argparse
import json
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h3config                                                         # noqa: E402

ROOT, URL = h3config.ROOT, h3config.URL
TURBO = "minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors"
FUN = "minimax_h3_fun_controlnet_union_2.0_pruned_int8_convrot.safetensors"


def api(path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    try:
        with urllib.request.urlopen(urllib.request.Request(URL + path, data, {"Content-Type": "application/json"}), timeout=30) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        raise SystemExit(f"ComfyUI answered {e.code}: {e.read().decode()[:3000]}")


def whole(path):
    """Seconds to cut a voice sample to, or None when it needs no cut: ComfyUI 0.48.0 loses the start of a sample whose length is not a
    whole multiple of 0.025 s (one step of H3's sound; ComfyUI issue 15970). Reads the head of a WAV by itself: dem.py runs without av."""
    try:
        with open(path, "rb") as f:
            if f.read(12)[8:] != b"WAVE":
                return None
            rate = block = 0
            while len(head := f.read(8)) == 8:
                size = int.from_bytes(head[4:], "little")
                if head[:4] == b"data":
                    n = size // block
                    return None if n * 40 % rate == 0 else n * 40 // rate / 40
                part = f.read(size + size % 2)
                if head[:4] == b"fmt ":
                    rate, block = int.from_bytes(part[4:8], "little"), int.from_bytes(part[12:14], "little")
    except (OSError, ZeroDivisionError):                               # not there yet, or damaged: ComfyUI will say so
        pass
    return None


def h3_graph(a, width, height, prompt):
    g = {
        "unet": ("UNETLoader", {"unet_name": "minimax_h3_fl2va_pruned_w6a8.safetensors", "weight_dtype": "default"}),
        "clip": ("CLIPLoader", {"clip_name": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "type": "minimax", "device": "default"}),
        "vvae": ("VAELoader", {"vae_name": "minimax_h3_video_vae_int8_convrot.safetensors"}),
        "avae": ("VAELoader", {"vae_name": "minimax_h3_audio_vae_fp32.safetensors"}),
        "cond": ("MiniMaxH3ImageToVideo", {"clip": ["clip", 0], "vae": ["vvae", 0], "prompt": prompt,
                                           "width": width, "height": height, "length": a.frames}),
        "noise": ("RandomNoise", {"noise_seed": a.seed}),
        "sampler": ("KSamplerSelect", {"sampler_name": a.sampler}),
        "sigmas": ("BasicScheduler", {"model": ["unet", 0], "scheduler": "simple", "steps": a.steps, "denoise": 1.0}),
        "guider": ("BasicGuider", {"model": ["unet", 0], "conditioning": ["cond", 0]}),
        "sample": ("SamplerCustomAdvanced", {"noise": ["noise", 0], "guider": ["guider", 0], "sampler": ["sampler", 0],
                                             "sigmas": ["sigmas", 0], "latent_image": ["cond", 1]}),
        "frames": ("VAEDecode", {"samples": ["sample", 0], "vae": ["vvae", 0]}),
        "sound": ("VAEDecodeAudio", {"samples": ["sample", 0], "vae": ["avae", 0]}),
        # 10 bit, full colour, crf 4: the sharpener reads this file. The automatic choice (8 bit 4:2:0 crf 18) lost about a third of
        # the fine detail's exactness and made every value a little too dark (measured); three to five times the size
        "video": ("CreateVideo", {"images": ["frames", 0], "audio": ["sound", 0], "fps": 24.0, "bit_depth": 10, "chroma_subsampling": "444"}),
        "save": ("SaveVideo", {"video": ["video", 0], "filename_prefix": a.name, "format": "mp4", "format.codec": "h264",
                               "format.codec.encoding": "re-encode", "format.codec.encoding.crf": 4.0}),
    }
    if a.lora:
        g["lora"] = ("LoraLoaderBypassModelOnly" if a.bypass else "LoraLoaderModelOnly",
                     {"model": ["unet", 0], "strength_model": a.lora, "lora_name": a.lora_file})
        g["sigmas"][1]["model"] = g["guider"][1]["model"] = ["lora", 0]
    if a.shift:
        picture, sound = map(float, a.shift.split(":"))
        g["shift"] = ("MiniMaxH3SigmaShift", {"model": g["guider"][1]["model"], "shift_video": picture, "shift_audio": sound})
        g["sigmas"][1]["model"] = g["guider"][1]["model"] = ["shift", 0]
    if a.windows:                                                      # a long take, sampled in overlapping windows
        length, overlap, seq = (list(map(int, a.windows.split(":"))) + [0])[:3]
        if length % 17 != 5 or overlap % 17 != 5 or not 5 <= overlap < length:
            raise SystemExit(f"--windows {a.windows}: LEN and OVERLAP must be 17k+5 frames and OVERLAP below LEN, like 124:39")
        g["windows"] = ("MiniMaxH3ContextWindows", {"model": g["guider"][1]["model"], "context_length": length,
                        "context_overlap": overlap, "fuse_method": "pyramid", "freenoise": True,
                        "split_conds_to_windows": False, "sequential_steps": seq, "carry_frames": 5})
        g["guider"][1]["model"] = ["windows", 0]
    if a.sparse:
        g["sparse"] = ("BlockSparseAttention", {"model": g["guider"][1]["model"], "selection": "spark-attn", "selection.keep_percent": a.sparse,
                       "start_percent": 0.2, "end_percent": 1.0, "dense_blocks": "", "min_tokens": 12288, "extra_tokens": 0,
                       "sink_conditioning": "exact_kv_and_rows", "verbose": True})
        g["guider"][1]["model"] = ["sparse", 0]
    if a.voice and a.audio:
        raise SystemExit("--voice lets H3 speak, --audio lays a recording: one of the two")
    if (a.redraw or a.ref or a.voice) and a.refine:
        raise SystemExit("--ref, --voice and --redraw: sharpen with upscale.py, not with --refine")
    if a.redraw:
        take, mask, strength = (a.redraw.split(":") + ["1"])[:3]
        for k, file in (("take", take), ("mask", mask)):
            g[k] = ("LoadVideo", {"file": file})
            g[k + "parts"] = ("GetVideoComponents", {"video": [k, 0]})
        g["region"] = ("ImageToMask", {"image": ["maskparts", 0], "channel": "red"})
        g["fun"] = ("ModelPatchLoader", {"name": FUN})
        g["redraw"] = ("MiniMaxH3FunControlNetApply", {"model": g["guider"][1]["model"], "model_patch": ["fun", 0], "vae": ["vvae", 0],
                       "strength": float(strength), "start_percent": 0.0, "end_percent": 1.0, "mask": ["region", 0], "source_video": ["takeparts", 0]})
        g["guider"][1]["model"] = ["redraw", 0]
    pins = list(a.pin)
    if a.ref or a.voice:                                               # ComfyUI's node for this has no first and last picture: they become pins,
        ends = [(at, image) for at, image in ((0, a.image), (-1, a.last)) if image]                 # and pictures 1 and 2, as the words expect them
        shown = [image for _, image in ends] + a.ref
        if len(shown) > 9:
            raise SystemExit("--ref: H3 takes at most 9 pictures, the first and the last one included")
        g |= {f"ref{k}": ("LoadImage", {"image": image}) for k, image in enumerate(shown)}
        g["cond"] = ("MiniMaxH3ReferenceToVideo", {**g["cond"][1], "ref_image_size": "match",
                                                   **{f"ref_images.ref_image_{k}": [f"ref{k}", 0] for k in range(len(shown))}})
        if a.voice:
            if len(a.voice) > 3:
                raise SystemExit("--voice: H3 takes at most 3 voices")
            for k, v in enumerate(a.voice):
                g[f"who{k}"] = ("LoadAudio", {"audio": v})
                if long := whole(ROOT / "input" / v):
                    g[f"whole{k}"] = ("TrimAudioDuration", {"audio": [f"who{k}", 0], "start_index": 0.0, "duration": long})
                g["cond"][1][f"ref_audios.ref_audio_{k}"] = [f"whole{k}" if long else f"who{k}", 0]
            g["cond"][1]["audio_vae"] = ["avae", 0]
        pins = [f"{at}:{image}" for at, image in ends] + pins
    else:
        if a.image:
            g["image"] = ("LoadImage", {"image": a.image})
            g["cond"][1]["first_frame"] = ["image", 0]
        if a.last:
            g["last"] = ("LoadImage", {"image": a.last})
            g["cond"][1]["last_frame"] = ["last", 0]
    count = max(5, a.frames) + (5 - max(5, a.frames)) % 17             # H3 snaps the length to 17k+5 frames
    clips = []
    for clip in a.guide_clip:
        at, video, n = (clip.split(":") + ["22"])[:3]
        at, n = int(at), int(n)
        start, voice = (f if f >= 0 else count + f for f in (at, a.audio_at))     # negative frames count from the end
        if n % 17 != 5 or n < 5 or not 0 <= start <= count - n or start % 17:                      # off this grid: two grey frames
            raise SystemExit(f"--guide-clip {clip}: N must be 5, 22, 39... frames, start on 0, 17, 34... and fit in the clip's {count} from frame {start}")
        if a.audio and start <= voice < start + n:
            raise SystemExit(f"--guide-clip {clip}: its sound already holds frames {start}-{start + n - 1}; move --audio-at")
        clips.append((at, video, n))

    def guides(positive, latent, again=False):
        """Chains the voice, the pins and the guide clips onto positive, encoded at the size of latent; again: the second pass."""
        s = "_2" if again else ""
        if a.audio:
            if not again:
                g["voice"] = ("LoadAudio", {"audio": a.audio})
            g["guide2" if again else "guide"] = ("MiniMaxH3AddGuide", {"positive": positive, "latent": latent, "audio_vae": ["avae", 0],
                                                                       "audio": ["voice", 0], "frame_idx": a.audio_at})
            positive = ["guide2" if again else "guide", 0]
        for k, pin in enumerate(pins):
            at, image = pin.split(":", 1)
            if not again:
                g[f"pin{k}"] = ("LoadImage", {"image": image})
            g[f"anchor{k}{s}"] = ("MiniMaxH3AddGuide", {"positive": positive, "latent": latent,
                                                        "vae": ["vvae", 0], "image": [f"pin{k}", 0], "frame_idx": int(at)})
            positive = [f"anchor{k}{s}", 0]
        for k, (at, video, n) in enumerate(clips):
            if not again:                                              # the last n frames of the file and their sound
                g[f"clipfile{k}"] = ("LoadVideo", {"file": video})
                g[f"clipparts{k}"] = ("GetVideoComponents", {"video": [f"clipfile{k}", 0]})
                g[f"clipframes{k}"] = ("ImageFromBatch", {"image": [f"clipparts{k}", 0], "batch_index": -n, "length": n})
                g[f"clipsound{k}"] = ("TrimAudioDuration", {"audio": [f"clipparts{k}", 1], "start_index": -n / 24, "duration": n / 24})
            g[f"clipguide{k}{s}"] = ("MiniMaxH3AddGuide", {"positive": positive, "latent": latent, "vae": ["vvae", 0], "audio_vae": ["avae", 0],
                                                           "image": [f"clipframes{k}", 0], "audio": [f"clipsound{k}", 0], "frame_idx": at})
            positive = [f"clipguide{k}{s}", 0]
        return positive

    g["guider"][1]["conditioning"] = guides(["cond", 0], ["cond", 1])
    if a.refine:
        w, h = map(int, a.refine.split("x"))
        if a.image or a.last or a.pin or clips:                        # pictures have to be encoded again at the second size
            if a.image or a.last:
                g["cond2"] = ("MiniMaxH3ImageToVideo", {**g["cond"][1], "width": w, "height": h})
                positive, latent = ["cond2", 0], ["cond2", 1]
            else:                                                      # the words alone do not depend on the size
                positive, latent = ["cond", 0], ["enlarged", 0]
            g["guider2"] = ("BasicGuider", {**g["guider"][1], "conditioning": positive})
            g["guider2"][1]["conditioning"] = guides(positive, latent, again=True)
        g["bigger"] = ("LatentUpscaleModelLoader", {"model_name": "minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors"})
        g["enlarged"] = ("MiniMaxH3LatentUpscaleWithModel", {"model": ["bigger", 0], "samples": ["sample", 0], "width": w, "height": h})
        g["noise2"] = ("RandomNoise", {"noise_seed": a.seed + 1000})
        g["sigmas2"] = ("BasicScheduler", {**g["sigmas"][1], "steps": a.refine_steps, "denoise": a.refine_denoise})
        g["sample2"] = ("SamplerCustomAdvanced", {**g["sample"][1], "guider": ["guider2" if "guider2" in g else "guider", 0], "noise": ["noise2", 0], "sigmas": ["sigmas2", 0], "latent_image": ["enlarged", 0]})
        g["frames"][1]["samples"] = ["sample2", 0]
    return {k: {"class_type": t, "inputs": i} for k, (t, i) in g.items()}


def watch(peak, stop):
    import ctypes

    class Mem(ctypes.Structure):
        _fields_ = [("len", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in
                    ("total", "avail", "tpage", "apage", "tvirt", "avirt", "aext")]
    while not stop.wait(1):
        used = int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                  capture_output=True, text=True).stdout.strip() or 0)
        m = Mem()
        m.len = ctypes.sizeof(m)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        peak["vram_mib"] = max(peak["vram_mib"], used)
        peak["ram_gb"] = max(peak["ram_gb"], round((m.total - m.avail) / 2**30, 1))


def build(argv=None):
    """Reads one argument line; gives the graph and the record for runs.jsonl."""
    argv = list(sys.argv[1:] if argv is None else argv)
    for k in reversed(range(len(argv) - 1)):                           # argparse reads --pin -1:x.png as two options
        if argv[k] in ("--pin", "--guide-clip") and argv[k + 1][:1] == "-" and argv[k + 1][1:2].isdigit():
            argv[k:k + 2] = [f"{argv[k]}={argv[k + 1]}"]
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--prompt-file", required=True)
    p.add_argument("--size", default="1280x736")
    p.add_argument("--frames", type=int, default=124)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--lora", type=float, default=0.8)
    p.add_argument("--lora-file", default=TURBO, help="another turbo LoRA in models\\loras; the 8-step v1.0 wants --lora 1.0")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--image")
    p.add_argument("--audio")
    p.add_argument("--pin", action="append", default=[], metavar="FRAME:IMAGE")
    p.add_argument("--refine", metavar="WxH")
    p.add_argument("--refine-steps", type=int, default=4)
    p.add_argument("--refine-denoise", type=float, default=0.35)
    p.add_argument("--last", metavar="IMAGE")
    p.add_argument("--audio-at", type=int, default=0, metavar="FRAME")
    p.add_argument("--guide-clip", action="append", default=[], metavar="FRAME:VIDEO[:N]")
    p.add_argument("--windows", metavar="LEN:OVERLAP[:SEQSTEPS]")
    p.add_argument("--bypass", action="store_true")
    p.add_argument("--shift", metavar="VIDEO:SOUND")
    p.add_argument("--ref", action="append", default=[], metavar="IMAGE")
    p.add_argument("--voice", action="append", default=[], metavar="WAV")
    p.add_argument("--redraw", metavar="TAKE:MASK[:STRENGTH]")
    p.add_argument("--sparse", type=float, default=0, metavar="KEEP_PERCENT")
    p.add_argument("--sampler", default="res_multistep")
    a = p.parse_args(argv)
    width, height = map(int, a.size.split("x"))
    prompt = Path(a.prompt_file).read_text(encoding="utf-8").strip()
    graph = h3_graph(a, width, height, prompt)
    record = {"name": a.name, "model": "MiniMax H3 w6a8", "size": a.size, "frames": a.frames, "steps": a.steps, "lora": a.lora,
              "seed": a.seed, "image": a.image, "audio": a.audio, "pin": a.pin,
              "refine": a.refine and [a.refine, a.refine_steps, a.refine_denoise]}
    record |= {k: v for k, v in (("last", a.last), ("audio_at", a.audio_at), ("guide_clip", a.guide_clip), ("windows", a.windows), ("bypass", a.bypass), ("shift", a.shift),
                                 ("ref", a.ref), ("voice", a.voice), ("redraw", a.redraw), ("sparse", a.sparse), ("sampler", a.sampler != "res_multistep" and a.sampler),
                                 ("lora_file", a.lora_file != TURBO and a.lora_file)) if v}
    return graph, record


def main():
    run(*build())


def patience(record):
    """Seconds after which a job counts as hung: 20 minutes for 124 frames, growing with the length as in quay-dem\\dem.py."""
    return int(20 * 60 * max(1.0, (record.get("frames") or 362) / 124) ** 1.7)


def cancel(job):
    """Takes one job off ComfyUI's queue. Both answers have an empty body."""
    for path, body in (("/queue", {"delete": [job]}), ("/interrupt", {"prompt_id": job})):
        request = urllib.request.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
        urllib.request.urlopen(request, timeout=30).close()


def run(graph, record):
    """Sends one graph, waits for it, adds time, peaks and files to the record, prints it and logs it in runs.jsonl."""
    peak, stop = {"vram_mib": 0, "ram_gb": 0}, threading.Event()
    threading.Thread(target=watch, args=(peak, stop), daemon=True).start()
    began = time.time()
    job = api("/prompt", {"prompt": graph})["prompt_id"]
    while not (history := api(f"/history/{job}")):
        if time.time() - began > patience(record):               # a hung job must not hold the card for ever
            cancel(job)
            raise SystemExit(f"FAILED: not ready after {patience(record) // 60} min, cancelled")
        time.sleep(1)
    wall = time.time() - began
    stop.set()
    result = history[job]
    if result["status"]["status_str"] != "success":
        errors = [m[1] for m in result["status"]["messages"] if m[0] == "execution_error"]
        raise SystemExit(f"FAILED after {wall:.0f} s: " + "; ".join(f"{e['node_type']}: {e['exception_message']}" for e in errors))
    files = [f"{i['subfolder']}/{i['filename']}".lstrip("/") for out in result["outputs"].values() for v in out.values()
             if isinstance(v, list) for i in v if isinstance(i, dict) and "filename" in i]
    record |= {"seconds": round(wall, 1), **peak, "files": files, "at": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(ROOT / "runs.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(json.dumps(record, ensure_ascii=False))


if __name__ == "__main__":
    main()
