r"""Where things are on this PC, for all tools.

Copy config.example.json (beside the README) to config.json and change what differs; what config.json leaves out keeps the value of the example.
A path may be absolute or relative to the repository.
"""
import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def read(repo=REPO):
    values = json.loads((repo / "config.example.json").read_text(encoding="utf-8"))
    own = repo / "config.json"
    if own.is_file():
        mine = json.loads(own.read_text(encoding="utf-8-sig"))
        values |= mine | {"engine": values["engine"] | mine.get("engine", {})}
    return values


C = read()
ROOT = REPO / C["comfy_root"]                                            # holds app, models, input, output, logs and runs.jsonl
URL = C["comfy_url"].rstrip("/")
COMFY = ROOT / "app" / "ComfyUI_windows_portable" / "ComfyUI"
INPUT, OUTPUT, MODELS = ROOT / "input", ROOT / "output", ROOT / "models"
YUNET = MODELS / "soi" / "yunet" / "face_detection_yunet_2023mar.onnx"   # finds faces
SFACE = MODELS / "soi" / "sface" / "face_recognition_sface_2021dec.onnx" # compares them
EAR_PYTHON, EAR_MODEL = REPO / C["ear_python"], REPO / C["ear_model"]    # the speech recogniser and the Python it runs in
