r"""Listens to voice lines and compares them with the script: python nghe.py LOI.json FOLDER [NAME ...]

    EAR_PYTHON -X utf8 tools\nghe.py lines.json voices        (EAR_PYTHON: its own small venv, see the README)

LOI.json: {name: [voice, line]}; FOLDER holds name.wav. Prints each line that is not heard as written, exit code 1 if any.
Model: VietASR Zipformer (Apache-2.0) through sherpa-onnx, on the CPU, fetched by tools\download.py ear.

What it proves: that no word is missing, added or repeated. What it does not: how a line sounds (tone, feeling, a wrong pause),
so somebody still has to listen. A line that differs is a flag to listen to, not a verdict: the recogniser itself mishears short
words, so near-misses are shown with both texts.
"""
import difflib
import json
import re
import sys
import unicodedata
from pathlib import Path

import sherpa_onnx

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h3config                                                         # noqa: E402

M = h3config.EAR_MODEL
RATE = 16000


def words(text):
    """Lower case, no punctuation, the tone mark always on the same vowel (hoà = hòa)."""
    t = unicodedata.normalize("NFC", text.lower())
    for a, b in (("oà", "òa"), ("oá", "óa"), ("oả", "ỏa"), ("oã", "õa"), ("oạ", "ọa"), ("uỳ", "ùy"), ("uý", "úy"), ("uỷ", "ủy"), ("uỹ", "ũy"), ("uỵ", "ụy")):
        t = re.sub(a + r"\b", b, t)
    return re.findall(r"\w+", t)


def load():
    return sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=str(M / "encoder-epoch-12-avg-8.int8.onnx"), decoder=str(M / "decoder-epoch-12-avg-8.onnx"),
        joiner=str(M / "joiner-epoch-12-avg-8.int8.onnx"), tokens=str(M / "tokens.txt"), num_threads=4, sample_rate=RATE,
        feature_dim=80, decoding_method="modified_beam_search")


def heard(model, path):
    x, rate = sf.read(str(path), dtype="float32", always_2d=True)
    x = x.mean(1)
    if rate != RATE:                                                    # through the spectrum: no aliasing, no extra package
        n = round(len(x) * RATE / rate)
        s = np.fft.rfft(x)
        keep = n // 2 + 1
        s = s[:keep] if len(s) >= keep else np.pad(s, (0, keep - len(s)))
        x = (np.fft.irfft(s, n) * n / len(x)).astype(np.float32)
    x = np.concatenate([np.zeros(RATE // 3, np.float32), x, np.zeros(RATE // 2, np.float32)])
    stream = model.create_stream()
    stream.accept_waveform(RATE, x)
    model.decode_stream(stream)
    return stream.result.text


def main():
    lines = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    folder, only = Path(sys.argv[2]), sys.argv[3:]
    model, same, off = load(), 0, 0
    for name, (voice, line) in lines.items():
        path = folder / f"{name}.wav"
        if only and name not in only:
            continue
        if not path.is_file():
            print(f"{name}: no {path.name}")
            off += 1
            continue
        said = heard(model, path)
        a, b = words(line), words(said)
        if a == b:
            same += 1
            continue
        off += 1
        diff = [f"{' '.join(a[i:j]) or '-'} -> {' '.join(b[k:l]) or '-'}" for op, i, j, k, l in difflib.SequenceMatcher(None, a, b, False).get_opcodes() if op != "equal"]
        print(f"{name} ({voice}): {'; '.join(diff)}\n    script: {line}\n    heard:  {said.lower()}")
    print(f"{same} lines heard as written, {off} to listen to")
    return 1 if off else 0


if __name__ == "__main__":
    sys.exit(main())
