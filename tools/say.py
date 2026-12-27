"""Vietnamese text to WAV on the CPU with VieNeu-TTS v3 Turbo.

python say.py "VOICE" out.wav "Câu cần đọc."
"""
import sys
import time

from vieneu import Vieneu

voice, out, text = sys.argv[1:4]
began = time.time()
tts = Vieneu(backend="onnx")
loaded = time.time()
audio = tts.infer(text, voice=voice)
tts.save(audio, out)
done = time.time()

import soundfile as sf

seconds = sf.info(out).duration
print(f"{out}: {seconds:.2f} s of speech, load {loaded - began:.1f} s, speak {done - loaded:.1f} s")
