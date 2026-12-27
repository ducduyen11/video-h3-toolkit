# video-h3-toolkit

**[Tiếng Việt](README.vi.md)**

Tools for making short films with the open video model **MiniMax H3** on one Windows PC with a consumer graphics card: film a take, listen to it and measure it by script,
repair it, sharpen it, and let a list of takes run through the night. Everything runs locally through ComfyUI; the only thing that goes online is the download of the models.

It grew out of real short films with Vietnamese dialogue. [docs/lessons.md](docs/lessons.md) is perhaps the most useful part: about a hundred failures of H3, what we saw,
and what helped or did not.

> A working toolbox, not a product. It was tried on **one** PC (Windows 11, RTX 5060 Ti 16 GB, ComfyUI portable 0.48.0). File names are Vietnamese
> without accents; the tables below say what each one does.

## What you need

- Windows 11 and an NVIDIA card. Only 16 GB has been tried.
- Roughly 50 GB of disk for ComfyUI and H3, 100 GB with every model here.
- [ComfyUI portable](https://github.com/Comfy-Org/ComfyUI/releases/tag/v0.48.0) 0.48.0. No custom nodes.

## Start

`PY` below stands for ComfyUI's own Python: `comfyui\app\ComfyUI_windows_portable\python_embeded\python.exe -X utf8`. Run everything in the folder of this repository.

1. Get ComfyUI and H3 (any Python 3.10 or newer; downloads resume, and every file is checked against its published checksum when it arrives):

   ```powershell
   python tools\download.py base
   ```

2. Unpack `comfyui\dl\ComfyUI_windows_portable_nvidia.7z` with 7-Zip into `comfyui\app`, so that there is a `comfyui\app\ComfyUI_windows_portable`.

3. The checking tools need OpenCV in the same Python:

   ```powershell
   PY -m pip install opencv-python-headless
   ```

4. Start ComfyUI (127.0.0.1 only) and film the example, about two minutes a take:

   ```powershell
   powershell -ExecutionPolicy Bypass -File .\comfyui.ps1 start
   ```

   ```powershell
   PY tools\video.py hello --prompt-file examples\spoken.txt --size 480x864 --frames 107 --seed 1
   ```

   The take is `comfyui\output\hello_00001_.mp4`. The example shows the form of a prompt; this exact text has not been filmed by us.

5. Sharpen the take you choose to 1088x1920:

   ```powershell
   python tools\download.py sharpen
   ```

   ```powershell
   PY tools\upscale.py comfyui\output\hello_00001_.mp4 hello-sharp --size 1088x1920 --model seedvr2_3b_old_int8_convrot.safetensors
   ```

Your ComfyUI is somewhere else? Copy `config.example.json` to `config.json` and set `comfy_root`: the folder that holds `app`, `models`, `input` and `output`.

## The tools

Every file begins with a description of its options.

**Filming**

| File | What |
|---|---|
| `tools\video.py` | One take: first and last picture, pins, reference pictures, voice sample, sound guide, long takes in windows, a region filmed anew |
| `tools\anh.py` | One still, or an edit of stills, with MiniMax-H3-Image (`download.py image`) |
| `tools\do-dai.py` | How many pictures a take needs for its line (Vietnamese, 0.32 s a syllable) |
| `tools\lam-lai-tieng.py` | Makes only the sound of a take anew |
| `tools\ve-lai.py` | Films one region of a take anew and lays it back (`download.py more`). In 3 of our 4 tries the edge stayed visible |
| `tools\wait.py` | Waits until ComfyUI's queue is empty |

**Looking and listening**

| File | What |
|---|---|
| `tools\nghe.py` | Reads voice files back to text and compares them with the script (Vietnamese, `download.py ear`) |
| `tools\kiem-canh.py` | Listens to every take, the silent ones too, and counts the people in it (`download.py ear checks`) |
| `tools\soi-mat.py`, `rang.py`, `mouth.py` | Sheets of the eyes (`download.py checks`), the teeth, the lips against the sound |
| `tools\mat.py` | Is it the same face? (`download.py checks`) |
| `tools\sheet.py`, `khung.py`, `pho.py` | Contact sheet, full-size frames, spectrogram |
| `tools\do-net.py` | What a sharpening method did to a take |
| `tools\kiem-phim.py` | Checks a finished film by numbers: file, sound level, held pictures, banding |

**Repairing and finishing**

| File | What |
|---|---|
| `tools\upscale.py` | SeedVR2 or RelayVSR (`download.py sharpen`, `relay`) |
| `tools\on-net.py` | Steadies what RelayVSR 4x sharpened |
| `tools\deu.py` | Finds H3's double step, a stutter six times a second. As a module it makes the missing pictures (`download.py even`) |
| `tools\theo.py`, `xoa-vet.py` | Follows a mark, takes it out of a small take before it is sharpened |
| `tools\phong.py`, `loudness.py`, `narrate.py` | Room sound under the cuts (a module for your own cutting script), one loudness (-16 LUFS), a voice over a clip |
| `tools\ghi.py`, `bo-edit-list.py` | Writes the finished file the way platforms ask for it (a module); takes an edit list out of an old one |
| `tools\say.py` | A Vietnamese voice line with [VieNeu-TTS](https://github.com/pnnbao97/VieNeu-TTS) (install it yourself) |

**Filming at night:** [quay-dem/README.md](quay-dem/README.md). A list of takes, checked by day, filmed between 22:00 and 04:20, with a summary in the morning. If another AI
normally uses the card, the runner stops it and brings it back.

**The ear** (`nghe.py`) runs in its own small Python; `kiem-canh.py` runs with `PY` and calls it:

```powershell
python -m venv ear\venv; ear\venv\Scripts\python.exe -m pip install sherpa-onnx numpy soundfile
```

## Numbers from one PC

RTX 5060 Ti 16 GB, 480x864, 24 pictures a second, 8 steps with the 4-step turbo LoRA:

| | |
|---|---|
| Take of 124 pictures (5.2 s) | about 110 s |
| Take of 243 pictures (10 s) | about 6 min |
| Take of 362 pictures (15 s, the longest) | about 11.5 min |
| SeedVR2, 124 pictures to 1088x1920 | about 6 min |

Two things we learned late: in a blind listening test (one listener, four lines) the turbo LoRA computed beside the model (`--bypass --lora 0.6`) won two lines, and
the usual way, merged into it at 0.8, none, although both are about equally strong by our calculation. And six rounds of AI judging put the picture last that the human picked first. Let machines throw out, and people choose.

## Tests

No card is used and ComfyUI does not run; only its Python with OpenCV is needed. The second one takes 4 to 7 minutes.

```powershell
PY tools\thu\test_tools.py
```

```powershell
PY quay-dem\thu\test_dem.py
```

## Licences

The code here is under the [MIT licence](LICENSE). **The models are not part of it.** Each has its own licence, and some limit where and by whom films may be used. Read them first:
[MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3), [MiniMax-H3-Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image), [SeedVR2](https://huggingface.co/Comfy-Org/SeedVR2),
[RelayVSR](https://huggingface.co/Comfy-Org/RelayVSR), [RIFE](https://huggingface.co/Comfy-Org/Frame-Interpolation), [YuNet](https://huggingface.co/opencv/face_detection_yunet),
[SFace](https://huggingface.co/opencv/face_recognition_sface), [the recogniser](https://huggingface.co/csukuangfj/sherpa-onnx-zipformer-vi-int8-2025-04-20).
`deu.py` and `kiem_comfy.py` load code of your own ComfyUI installation, which has [its own licence](https://github.com/Comfy-Org/ComfyUI/blob/master/LICENSE).

Tell your viewers that a film is made with AI, and use a voice sample only with the consent of the person it belongs to.

Thanks to MiniMax, the ComfyUI team, and Thefrizzy1, whose workflow `lam-lai-tieng.py` follows.
