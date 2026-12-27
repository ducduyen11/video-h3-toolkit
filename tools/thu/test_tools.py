r"""Tests of the small tools and of the options of video.py and upscale.py. No card, no ComfyUI.

    PY tools\thu\test_tools.py
"""
import importlib.util
import sys
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
import loudness  # noqa: E402
import phong  # noqa: E402
import upscale  # noqa: E402
import video  # noqa: E402


def tool(name):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), TOOLS / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def wav(path, samples, rate):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(rate)
        w.writeframes(np.zeros(samples, np.int16).tobytes())


class Voice(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        (self.dir / "input").mkdir()
        (self.dir / "p.txt").write_text("she speaks", encoding="utf-8")
        self.root, video.ROOT = video.ROOT, self.dir

    def tearDown(self):
        video.ROOT = self.root

    def graph(self, *more):
        return video.build(["x", "--prompt-file", str(self.dir / "p.txt"), "--size", "480x864", *more])

    def test_whole(self):
        for samples, rate, want in ((290400, 48000, None), (210400, 32000, None), (348480, 48000, 7.25), (44100 * 3 + 7, 44100, 3.0)):
            wav(self.dir / "a.wav", samples, rate)
            self.assertEqual(video.whole(self.dir / "a.wav"), want)
        self.assertIsNone(video.whole(self.dir / "not-there.wav"))
        (self.dir / "b.wav").write_bytes(b"RIFF")
        self.assertIsNone(video.whole(self.dir / "b.wav"))

    def test_only_an_uneven_sample_is_cut(self):
        wav(self.dir / "input" / "even.wav", 290400, 48000)
        wav(self.dir / "input" / "odd.wav", 348480, 48000)
        g, _ = self.graph("--voice", "even.wav")
        self.assertNotIn("whole0", g)
        self.assertEqual(g["cond"]["inputs"]["ref_audios.ref_audio_0"], ["who0", 0])
        g, record = self.graph("--voice", "even.wav", "--voice", "odd.wav")
        self.assertEqual(g["whole1"]["inputs"], {"audio": ["who1", 0], "start_index": 0.0, "duration": 7.25})
        self.assertEqual(g["cond"]["inputs"]["ref_audios.ref_audio_1"], ["whole1", 0])
        self.assertEqual(record["voice"], ["even.wav", "odd.wav"])

    def test_sampler(self):
        g, record = self.graph()
        self.assertEqual(g["sampler"]["inputs"]["sampler_name"], "res_multistep")
        self.assertNotIn("sampler", record)
        g, record = self.graph("--sampler", "euler")
        self.assertEqual((g["sampler"]["inputs"]["sampler_name"], record["sampler"]), ("euler", "euler"))


class Relay(unittest.TestCase):
    def test_the_decoder_follows_the_model(self):
        for n in "24":
            g, _ = upscale.build("a.mp4", "a", "1088x1920", model=f"relayvsr_x{n}_int8_convrot.safetensors")
            self.assertEqual(g["vae"]["inputs"]["vae_name"], f"relayvsr_flash_vae_x{n}_fp32.safetensors")
            self.assertTrue(upscale.in_one_part(f"relayvsr_x{n}_int8_convrot.safetensors"))
        self.assertIn("split", upscale.build("a.mp4", "a", "1088x1920", overlap=2)[0])


class Length(unittest.TestCase):
    def test_grid(self):
        t = tool("do-dai")
        self.assertEqual(t.syllables("Ồ, hôm nay trời mưa mà em vẫn đi à?"), 10)
        self.assertEqual(t.frames("Ồ, hôm nay trời mưa mà em vẫn đi à?"), 90)
        self.assertEqual(t.frames("Alô? Trời mưa rồi à?"), 56)
        for after in (0, 0.5, 1, 3):
            self.assertEqual(t.frames("Thôi, em mang ô đi cho chắc!", after) % 17, 5)
        with self.assertRaises(ValueError):
            t.frames("Số 12 đây")


class Loudness(unittest.TestCase):
    def test_two_channels(self):
        rate = 48000
        rng = np.random.default_rng(1)
        mono = rng.standard_normal(rate * 3) * 0.05
        mono[rate:rate + 200] *= 12                                        # a peak for the limiter
        one = loudness.master(mono, rate)
        two = loudness.master(np.column_stack([mono, mono]), rate)
        self.assertTrue(np.allclose(one, two, atol=1e-6))
        wide = loudness.master(np.column_stack([mono, mono * 0.7]), rate)
        self.assertEqual(wide.shape, (rate * 3, 2))
        self.assertAlmostEqual(loudness.lufs(wide, rate), loudness.TARGET, delta=0.1)
        self.assertLessEqual(loudness.true_peak(wide), loudness.PEAK)
        self.assertTrue(np.allclose(wide[:, 1], wide[:, 0] * 0.7, atol=1e-6))              # the picture of the room is not bent


class Steady(unittest.TestCase):
    def test_colour_and_detail_come_back(self):
        t = importlib.import_module("on-net")
        rng = np.random.default_rng(1)
        small = np.full((216, 120, 3), (150, 90, 80), np.uint8)
        noise = rng.normal(0, 6, (480, 272, 1))
        clip = [(np.full((480, 272, 3), (156, 88, 92), float) + noise * k).clip(0, 255).astype(np.uint8) for k in ([1.4] + [1.0] * 14) * 3]
        g = t.gains([t.fine(im) for im in clip])
        out = [t.steady(im, small, k) for im, k in zip(clip, g)]
        d = np.array([t.fine(im) for im in out])
        self.assertLess(d.max() / d.min(), 1.06)
        self.assertLess(np.abs(out[0].mean((0, 1)) - (150, 90, 80)).max(), 1.5)


class Room(unittest.TestCase):
    def setUp(self):
        rng, n = np.random.default_rng(3), 3 * phong.RATE
        self.x = rng.standard_normal((n, 2)) * 0.001                       # -57 dB of room, a "line" from 1.0 to 2.0 s, a laugh from 2.5 s
        for a, b in ((1.0, 2.0), (2.5, 2.7)):
            i = np.arange(round(a * phong.RATE), round(b * phong.RATE))
            self.x[i] += 0.2 * np.sin(2 * np.pi * 220 * i / phong.RATE)[:, None]

    def test_quiet_is_found_and_speech_is_not(self):
        q = phong.quiet(self.x)
        self.assertEqual(len(q), 3)
        for a, b in q:
            self.assertLess(abs(self.x[a:b]).max(), 0.01)

    def test_tone(self):
        t = phong.tone([self.x], phong.RATE * 2, 1, -50)
        self.assertEqual(t.shape, (phong.RATE * 2, 2))
        self.assertAlmostEqual(20 * np.log10(np.sqrt((t.mean(1) ** 2).mean())), -50, delta=0.1)
        self.assertFalse(np.allclose(t[:, 0], t[:, 1]))
        with self.assertRaises(ValueError):
            phong.tone([np.zeros((phong.RATE, 2))], 100)

    def test_line_stops_before_the_next_sound(self):
        R = phong.RATE
        v, before = phong.line(self.x, R, 2 * R, 0.35, 0.8)
        self.assertEqual(before, round(0.35 * R))
        self.assertLess(len(v), before + R + round(0.52 * R))             # the laugh at 2.5 s is not in it
        self.assertLess(abs(v[0]).max() + abs(v[-1]).max(), 1e-4)
        self.assertTrue(np.allclose(v[before + 100:before + R - 100], self.x[R + 100:2 * R - 100]))

    def test_rooms_follow_each_other(self):
        n = 2 * phong.RATE
        one, two = np.ones((n, 2)), np.full((n, 2), -1.0)
        m = phong.over(n, [(0, 1, one), (1, 2, two)])
        self.assertTrue(np.allclose(m[:round(0.9 * phong.RATE)], 1) and np.allclose(m[round(1.1 * phong.RATE):], -1))


class Takes(unittest.TestCase):
    def test_people_and_breath(self):
        t = tool("kiem-canh")
        self.assertFalse(t.wrong_people([1, 1, 1]))
        self.assertTrue(t.wrong_people([1, 2, 1]))
        self.assertFalse(t.wrong_people([0, 1, 1], [0, 1, 1]))
        self.assertTrue(t.wrong_people([1, 1, 1], [1, 1, 2]))
        text = ("a-t1 (silent): - -> ừ\n    script: \n    heard:  ừ\nb-t1 (silent): - -> trời hôm nay\n    script: \n    heard:  trời hôm nay\n"
                "c-t1 (said): ô -> ổ\n    script: ô\n    heard:  ổ\nd-t1: no d-t1.wav\n1 lines heard as written, 4 to listen to\n")
        left, n = t.report(text)
        self.assertEqual((n, [b.split()[0] for b in left]), (3, ["b-t1", "c-t1", "d-t1:"]))


if __name__ == "__main__":
    unittest.main()
