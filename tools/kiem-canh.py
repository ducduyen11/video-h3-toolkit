r"""Listens to every take, the silent ones too, and counts the people in it.

    PY tools\kiem-canh.py DIR JOBS.json        JOBS: {take: {"line": "what is said, or empty", "people": [1, 1, 1]}}
    PY tools\kiem-canh.py DIR quay-dem\viec\NIGHT.json      a night's list: its small takes that were filmed, the lines out of their prompts (<d>...</d>)
    PY tools\kiem-canh.py DIR TAKE[=LINE] ...  TAKE: p1-hello-t1-small, a file of ComfyUI's output folder without _00001_.mp4

H3 mumbles lines that nobody wrote, also in shots where nobody speaks, and lets people come and go. For every take this writes DIR\TAKE.wav, reads it back
(tools\nghe.py) and compares it with the line: a take without a line must stay without words. Then it counts the faces in the first, the middle and the last
picture, against "people" or, without it, against each other. A back or a blurred cheek is no face: give the number of faces that YuNet can see.
It only throws out, it never ranks: between two takes that are nearly alike a machine is right about half the time. Exit code 1 when anything is to be looked at.
"""
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

os.environ["OPENCV_LOG_LEVEL"] = "ERROR"                                  # read when cv2 is loaded
import av
import cv2
import numpy as np
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h3config                                                         # noqa: E402

OUT, FACES = h3config.OUTPUT, str(h3config.YUNET)
BREATH = {"ừ", "ừm", "ờ", "ờm", "à", "ơ", "hừ", "hừm", "hả", "ha"}                # chewing and breathing are heard like this: not a word
EAR = str(h3config.EAR_PYTHON)


def file_of(take):
    found = sorted(OUT.glob(f"{take}_0*.mp4"))
    if not found:
        raise SystemExit(f"no take {take} in {OUT}")
    return found[-1]


def faces(im):
    k = 540 / im.shape[1]
    small = cv2.resize(im, (540, round(im.shape[0] * k)), interpolation=cv2.INTER_AREA)
    seen = cv2.FaceDetectorYN.create(FACES, "", (small.shape[1], small.shape[0]), 0.6, 0.3, 50).detect(small)[1]
    return 0 if seen is None else len(seen)


def report(text):
    """What nghe.py says, without the silent takes in which only a breath was heard; and how many are left."""
    left, n = [], 0
    for block in re.findall(r"^\S+ \((?:said|silent)\).*\n    script:.*\n    heard: .*$|^\S+: no .*$", text, re.M):
        heard = block.rpartition("heard:")[2].split()
        if " (silent)" in block and set(heard) <= BREATH:
            continue
        left.append(block)
        n += 1
    return left, n


def look(path):
    """Faces in the first, the middle and the last picture; the sound (mono) and its rate."""
    with av.open(str(path)) as c:
        ims = [f.to_ndarray(format="bgr24") for f in c.decode(video=0)]
    with av.open(str(path)) as c:
        rate = c.streams.audio[0].rate
        x = np.concatenate([f.to_ndarray().mean(0) for f in c.decode(audio=0)])
    return [faces(ims[i]) for i in (0, len(ims) // 2, len(ims) - 1)], x.astype(np.float32), rate


def wrong_people(seen, wanted=None):
    if wanted:
        return seen != list(wanted)
    return len(set(seen)) > 1


def of_night(jobs):
    """The small takes of a night's list that lie in the output folder -> what is said in them."""
    out = {}
    for j in jobs:
        take = f"p{j['film']}-{j['scene']}-t{j['try']}-small"
        if j["kind"] != "small" or not any(OUT.glob(f"{take}_0*.mp4")):
            continue
        args = j["args"] if isinstance(j["args"], list) else shlex.split(j["args"])
        said = re.findall(r"<d>(?:\[[^\]]*\])?\s*(.*?)\s*</d>", Path(args[args.index("--prompt-file") + 1]).read_text(encoding="utf-8"), re.S)
        out[take] = {"line": " ".join(said)}
    return out


def main(argv):
    to = Path(argv[0])
    to.mkdir(parents=True, exist_ok=True)
    if len(argv) == 2 and argv[1].endswith(".json"):
        jobs = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
        jobs = of_night(jobs) if isinstance(jobs, list) else jobs
    else:
        jobs = {t: {"line": line} for t, _, line in (a.partition("=") for a in argv[1:])}
    flags = 0
    for take, job in jobs.items():
        seen, x, rate = look(file_of(take))
        wavfile.write(to / f"{take}.wav", rate, x)
        if wrong_people(seen, job.get("people")):
            flags += 1
            print(f"{take}: faces {seen}" + (f", wanted {job['people']}" if job.get("people") else ", they should not change"))
    (to / "loi.json").write_text(json.dumps({t: ["said" if j.get("line") else "silent", j.get("line", "")] for t, j in jobs.items()}, ensure_ascii=False, indent=1), encoding="utf-8")
    heard = subprocess.run([EAR, "-X", "utf8", str(Path(__file__).with_name("nghe.py")), str(to / "loi.json"), str(to), *jobs], capture_output=True, text=True, encoding="utf-8")
    if "lines heard as written" not in heard.stdout:
        raise SystemExit("nghe.py failed: " + heard.stderr.strip()[-600:])
    blocks, n = report(heard.stdout)
    print("\n".join([*blocks, f"{len(jobs)} takes, {n} to listen to, {flags} with other people than wanted"]))
    return 1 if flags or n else 0


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    sys.exit(main(sys.argv[1:]))
