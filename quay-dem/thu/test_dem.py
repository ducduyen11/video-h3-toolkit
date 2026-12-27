r"""Tests of the night runner and the 04:40 check, with stand-ins only (gia.py).

    PY quay-dem\thu\test_dem.py
"""
import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import time
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import chung
import dem
import gia
import kiem

NIGHT = "2026-12-18"
AT = datetime.fromisoformat
REAL_START = chung.start


def guarded(command):
    """No test may reach a real command, whatever mistake is made in a Config."""
    line = " ".join(map(str, command))
    assert "gia" in line and "comfyui.ps1" not in line, line
    return REAL_START(command)


def scene(name, kind="small", film="1", n=1, args=None):
    return {"film": film, "scene": name, "try": n, "kind": kind,
            "args": args or "--prompt-file {P} --size 480x864" + (" --refine 704x1280" if kind == "sharp" else "")}


class Night(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="quay-dem-thu-"))
        self.clock = gia.Clock(AT(f"{NIGHT}T22:00:00"))
        self.world = gia.World(self.dir, self.clock)
        self.cfg = gia.config(self.dir, self.clock)
        for port in (8188, 8080):
            self.assertNotIn(f":{port}/", self.cfg.comfy_url + "/ " + self.cfg.health_url)
        (self.dir / "input").mkdir()
        (self.dir / "p.txt").write_text("a street in the rain", encoding="utf-8")
        self.cfg.approval.write_text(json.dumps({"nights": [NIGHT], "words": "test"}))
        gia.spawn("gia-engine", self.dir)                     # The engine is on when the evening begins
        for p in (mock.patch.object(chung, "start", guarded), mock.patch.object(chung, "real", side_effect=AssertionError("real() in a test"))):
            p.start()
            self.addCleanup(p.stop)

    def tearDown(self):
        for who in chung.find([str(self.dir)]):
            chung.kill(who)
        self.world.close()
        shutil.rmtree(self.dir, ignore_errors=True)

    # helpers
    def list(self, *scenes, night=NIGHT):
        self.cfg.jobs.mkdir(exist_ok=True)
        text = json.dumps(scenes).replace("{P}", (self.dir / "p.txt").as_posix())
        (self.cfg.jobs / f"{night}.json").write_text(text, encoding="utf-8")

    def run_night(self):
        with contextlib.redirect_stdout(io.StringIO()):
            return dem.run_night(self.cfg)

    def runner(self, at, pause):
        p, out = chung.start([sys.executable, str(HERE / "gia.py"), "runner", str(self.dir), at, str(pause)])
        out.close()
        self.addCleanup(p.wait)
        return p

    def until(self, what, seconds=20):
        end = time.time() + seconds
        while not what():
            self.assertLess(time.time(), end, "did not happen in time")
            time.sleep(0.05)

    def state(self):
        return chung.load_state(self.cfg)

    def rows(self):
        return [(r["name"], r["result"]) for r in chung.results(self.cfg, NIGHT)]

    def summary(self, night=NIGHT):
        return (self.cfg.logs / night / "tom-tat.md").read_text(encoding="utf-8")

    def log(self):
        return (self.cfg.logs / NIGHT / "nhat-ky.log").read_text(encoding="utf-8")

    def comfy(self):
        return gia.there("gia-comfy-main", self.dir)

    def assert_back(self):
        """The promise of every ending: ComfyUI gone, the engine on, asked, and the key in no file."""
        self.assertFalse(self.comfy(), "ComfyUI still holds the card")
        self.assertTrue(gia.there("gia-engine", self.dir), "The engine is not on")
        self.assertEqual(self.state()["engine"]["result"], "ok")
        self.assertIn("đã trả lời đúng", self.summary())
        for f in self.cfg.logs.rglob("*"):
            if f.is_file():
                self.assertNotIn(b"SECRET", f.read_bytes())

    def untouched(self):
        self.assertEqual(self.world.events(), [])
        self.assertTrue(gia.there("gia-engine", self.dir))

    # the main cases
    def test_normal_night(self):
        self.list(scene("mua", "sharp"), scene("cua"), scene("cua", n=2))
        self.world.does = {"p1-mua-t1-sharp": 354}
        self.assertEqual(self.run_night(), 0)
        self.assertEqual(self.rows(), [("p1-mua-t1-sharp", "ok"), ("p1-cua-t1-small", "ok"), ("p1-cua-t2-small", "ok")])
        self.assertEqual(self.world.events(), ["engine-stop", "comfy-start", "engine-start", "ask"])
        self.assert_back()
        text = self.summary()
        self.assertIn("3 được, 0 hỏng, 0 chưa quay", text)
        self.assertIn("Quay hết danh sách", text)
        self.assertRegex(text, r"\| 1 \| mua \| 1 \| nét \| 22:00 \| 5:5\d \| được \| p1-mua-t1-sharp_00001_.mp4 \|")
        self.assertEqual(len(self.cfg.runs.read_text(encoding="utf-8").splitlines()), 3)

    def test_hung_job_is_cancelled_alone(self):
        for kind, minutes in (("small", 8), ("sharp", 20)):
            with self.subTest(kind):
                self.setUp() if kind == "sharp" else None
                self.list(scene("treo", kind), scene("sau"))
                self.world.does = {f"p1-treo-t1-{kind}": "hang"}
                self.clock.plan = [(AT(f"{NIGHT}T22:03:00"), lambda: self.world.pending.append(("somebody-else", "other")))]
                self.assertEqual(self.run_night(), 0)
                first, second = chung.results(self.cfg, NIGHT)
                self.assertEqual((first["result"], second["result"]), ("timeout", "ok"))
                self.assertAlmostEqual(first["seconds"], minutes * 60, delta=5)
                self.assertIn("somebody-else", self.world.history)  # the other job was left alone and ran
                hung = next(b for p, b in self.world.calls if p == "/prompt")
                self.assertEqual({b["prompt_id"] for p, b in self.world.calls if p == "/interrupt"}, {hung})
                self.assertEqual({j for p, b in self.world.calls if p == "/queue" for j in b["delete"]}, {hung})
                self.assertEqual(self.world.events().count("comfy-start"), 1)
                self.assertIn("treo, đã hủy", self.summary())
                self.assert_back()
                if kind == "small":
                    self.tearDown()

    def test_long_scene_gets_more_time(self):
        # a 15 s master (362 frames) takes about 11.5 min: the 8 min of a 124-frame scene would cut it off
        self.list(scene("dai", args="--prompt-file {P} --size 480x864 --frames 362"), scene("sau"))
        self.world.does = {"p1-dai-t1-small": "hang"}
        self.assertEqual(self.run_night(), 0)
        first, second = chung.results(self.cfg, NIGHT)
        self.assertEqual((first["result"], second["result"]), ("timeout", "ok"))
        self.assertAlmostEqual(first["seconds"], 8 * 60 * (362 / 124) ** 1.7, delta=5)
        self.assert_back()

    def make_clip(self, name, n=12):
        """A real little clip in the fake output folder: the list reader counts its frames."""
        import av
        import numpy as np
        (self.dir / "output").mkdir(exist_ok=True)
        with av.open(str(self.dir / "output" / name), "w") as c:
            s = c.add_stream("mpeg4", rate=24)
            s.width, s.height, s.pix_fmt = 32, 32, "yuv420p"
            for _ in range(n):
                c.mux(s.encode(av.VideoFrame.from_ndarray(np.zeros((32, 32, 3), np.uint8), format="rgb24")))
            c.mux(s.encode())

    def test_hd_scene(self):
        # chosen small takes are sharpened with SeedVR2 at night; the clip is copied into input when its turn comes
        self.make_clip("p1-a-t1-small_00001_.mp4", 362)
        self.list(scene("a", kind="hd", args="p1-a-t1-small_00001_.mp4 --size 1088x1920 --overlap 2"), scene("sau"))
        self.world.does = {"p1-a-t1-hd": "hang"}
        self.assertEqual(self.run_night(), 0)
        first, second = chung.results(self.cfg, NIGHT)
        self.assertEqual((first["kind"], first["result"], second["result"]), ("hd", "timeout", "ok"))
        self.assertAlmostEqual(first["seconds"], 15 * 60 * (362 / 124) ** 1.7, delta=5)
        self.assertTrue((self.dir / "input" / "hd-p1-a-t1-hd.mp4").is_file())
        (job, _), bad = dem.read_jobs(self.cfg.jobs / f"{NIGHT}.json", self.cfg.inputs, self.cfg.outputs)
        graph = job["graph"]
        self.assertEqual((bad, job["record"]["frames"]), ([], 362))
        self.assertEqual(graph["load"]["inputs"]["file"], "hd-p1-a-t1-hd.mp4")
        self.assertEqual(graph["save"]["inputs"]["filename_prefix"], "p1-a-t1-hd")
        # "auto" cut long clips into parts of 9 frames and 1 frame on this card
        self.assertEqual({k: graph["split"]["inputs"][k] for k in ("temporal_overlap", "chunking_mode", "chunking_mode.frames_per_chunk")},
                         {"temporal_overlap": 2, "chunking_mode": "manual", "chunking_mode.frames_per_chunk": 125})
        self.assert_back()

    def makes_files(self, frames=192):
        """The stand-in only names its films; here every finished scene leaves a real little clip, frame i with the grey level i."""
        import av
        import numpy as np
        real = dem.film

        def film(cfg, state, job):
            files = real(cfg, state, job)
            cfg.outputs.mkdir(exist_ok=True)
            with av.open(str(cfg.outputs / files[0]), "w") as c:
                s = c.add_stream("mpeg4", rate=24, options={"qscale": "1"})
                s.width, s.height, s.pix_fmt = 96, 96, "yuv420p"
                for i in range(frames):
                    im = np.full((96, 96, 3), i, np.uint8)
                    im[:, 48:] = 250 - i                           # the right half is another grey: a crop can be told
                    c.mux(s.encode(av.VideoFrame.from_ndarray(im, format="rgb24")))
                c.mux(s.encode())
            return files
        p = mock.patch.object(dem, "film", film)
        p.start()
        self.addCleanup(p.stop)

    def test_takes_are_sharpened_in_the_same_night(self):
        # 22:00 to 04:20 is enough for filming and sharpening; a take that failed has no copy, and that is no failure
        hd = lambda n: scene("a", kind="hd", n=n, args=f"p1-a-t{n}-small_00001_.mp4 --size 1088x1920 --overlap 2")
        film = lambda n: scene("a", n=n, args="--prompt-file {P} --size 480x864 --frames 192")
        self.list(film(1), film(2), hd(1), hd(2), scene("sau"))
        self.makes_files()
        jobs, bad = dem.read_jobs(self.cfg.jobs / f"{NIGHT}.json", self.cfg.inputs, self.cfg.outputs)
        self.assertEqual((bad, [j["record"]["frames"] for j in jobs]), ([], [192, 192, 192, 192, 124]))
        self.world.does = {"p1-a-t2-small": "error"}
        self.assertEqual(self.run_night(), 0)
        self.assertEqual(self.rows(), [("p1-a-t1-small", "ok"), ("p1-a-t2-small", "failed"), ("p1-a-t1-hd", "ok"), ("p1-a-t2-hd", "skipped"),
                                       ("p1-sau-t1-small", "ok")])
        self.assertTrue((self.dir / "input" / "hd-p1-a-t1-hd.mp4").is_file())
        self.assertIn("no clip: p1-a-t2-small_00001_.mp4", self.log())
        self.assertIn("1 bỏ qua", self.summary())
        self.assert_back()
        # the copy has to come after its take, and a long one is still split
        for scenes, fault in (((hd(1), film(1)), "not filmed before it"),
                              ((film(3), scene("a", kind="hd", n=3, args="p1-a-t3-small_00001_.mp4 --size 1088x1920")), "add --overlap 2")):
            self.list(*scenes)
            for f in self.cfg.outputs.glob("*.mp4"):
                f.unlink()
            jobs, bad = dem.read_jobs(self.cfg.jobs / f"{NIGHT}.json", self.cfg.inputs, self.cfg.outputs)
            self.assertEqual((len(jobs), len(bad)), (1, 1))
            self.assertIn(fault, bad[0])

    def test_start_picture_out_of_a_sharp_copy(self):
        # the close-up of the two hands begins from a part of one frame of another take's sharp copy
        from PIL import Image
        self.make_clip("p1-a-t1-small_00001_.mp4", 60)
        still = {"name": "sp-gan.png", "frame": 41, "crop": [0.5, 0, 1, 0.5], "size": [48 * 2, 96 * 2]}
        copy = scene("a", kind="hd", args="p1-a-t1-small_00001_.mp4 --size 1088x1920")
        self.list(copy | {"still": still}, scene("gan", args="--prompt-file {P} --size 480x864 --image sp-gan.png"), scene("sau"))
        (self.dir / "input" / "sp-gan.png").write_text("an old one")
        self.makes_files(60)
        self.assertEqual(self.run_night(), 0)
        self.assertEqual([r for _, r in self.rows()], ["ok"] * 3)
        with Image.open(self.dir / "input" / "sp-gan.png") as im:
            self.assertEqual(im.size, (96, 192))
            self.assertAlmostEqual(im.convert("L").getpixel((60, 90)), 250 - 41, delta=4)      # frame 41, its right half
        self.assert_back()
        for wrong in ({"frame": 60}, {"crop": [0.5, 0, 0.4, 1]}, {"crop": [0, 0, 1]}, {"size": [100, 200]}, {"name": "gan.png"}, {"what": 1}):
            self.list(copy | {"still": still | wrong})
            jobs, bad = dem.read_jobs(self.cfg.jobs / f"{NIGHT}.json", self.cfg.inputs, self.cfg.outputs)
            self.assertEqual((len(jobs), len(bad)), (0, 1), wrong)

    def test_start_picture_is_missing_when_the_copy_failed(self):
        self.make_clip("p1-a-t1-small_00001_.mp4", 60)
        copy = scene("a", kind="hd", args="p1-a-t1-small_00001_.mp4 --size 1088x1920") | {"still": {"name": "sp-gan.png", "frame": 41}}
        self.list(copy, scene("gan", args="--prompt-file {P} --size 480x864 --image sp-gan.png"), scene("sau"))
        (self.dir / "input" / "sp-gan.png").write_text("an old one")
        self.world.does = {"p1-a-t1-hd": "error"}
        self.assertEqual(self.run_night(), 0)
        self.assertEqual([r for _, r in self.rows()], ["failed", "skipped", "ok"])
        self.assertIn("no start picture: sp-gan.png", self.log())
        self.assert_back()

    def test_long_hd_scene_must_be_split(self):
        self.make_clip("dai.mp4", 362)
        for args, fault in (("dai.mp4 --size 1088x1920", "add --overlap 2"), ("dai.mp4 --size 1088x1920 --overlap 2 --chunk 120", "4n+1")):
            self.list(scene("a", kind="hd", args=args))
            jobs, bad = dem.read_jobs(self.cfg.jobs / f"{NIGHT}.json", self.cfg.inputs, self.cfg.outputs)
            self.assertEqual(jobs, [])
            self.assertIn(fault, bad[0])

    def test_other_models(self):
        # RelayVSR takes a long clip whole; a turbo LoRA of another name is written in the record
        self.make_clip("dai.mp4", 362)
        relay = "dai.mp4 --size 1088x1920 --model relayvsr_x2_lightx2v_int8_convrot.safetensors"
        self.list(scene("a", kind="hd", args=relay + " --detail 0.6"), scene("b", args=scene("b")["args"] + " --lora 1.0 --lora-file khac.safetensors"), scene("c"))
        (a, b, c), bad = dem.read_jobs(self.cfg.jobs / f"{NIGHT}.json", self.cfg.inputs, self.cfg.outputs)
        self.assertEqual((bad, a["record"]["frames"], a["record"]["detail"]), ([], 362, 0.6))
        self.assertEqual(a["graph"]["frames"]["inputs"]["detail"], 0.6)
        self.assertEqual(a["graph"]["load"]["inputs"]["file"], "hd-p1-a-t1-hd.mp4")
        self.assertEqual((b["graph"]["lora"]["inputs"]["lora_name"], b["record"]["lora_file"]), ("khac.safetensors", "khac.safetensors"))
        self.assertEqual(c["graph"]["lora"]["inputs"]["lora_name"], "minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors")
        self.assertNotIn("lora_file", c["record"])
        self.list(scene("a", kind="hd", args=relay + " --detail 1.5"))
        self.assertIn("0 to 1", dem.read_jobs(self.cfg.jobs / f"{NIGHT}.json", self.cfg.inputs, self.cfg.outputs)[1][0])

    def test_night_with_other_models(self):
        # the whole way of such a night, from the list to the summary and the card given back
        self.make_clip("dai.mp4", 362)
        self.list(scene("a", kind="hd", args="dai.mp4 --size 1088x1920 --model relayvsr_x2_lightx2v_int8_convrot.safetensors --detail 0.6"),
                  scene("b", args=scene("b")["args"] + " --lora 1.0 --lora-file khac.safetensors"), scene("c"))
        self.world.does = {"p1-a-t1-hd": "error"}
        self.assertEqual(self.run_night(), 0)
        self.assertEqual([r for _, r in self.rows()], ["failed", "ok", "ok"])
        self.assert_back()
        self.world.does = {}
        runs = [json.loads(line) for line in self.cfg.runs.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([r.get("lora_file") for r in runs], ["khac.safetensors", None])
        self.assertIn("p1-b-t1-small", self.summary())

    def test_relay_scene_logged(self):
        self.make_clip("dai.mp4", 362)
        self.list(scene("a", kind="hd", args="dai.mp4 --size 1088x1920 --model relayvsr_x2_lightx2v_int8_convrot.safetensors"))
        self.assertEqual(self.run_night(), 0)
        run = [json.loads(line) for line in self.cfg.runs.read_text(encoding="utf-8").splitlines()][-1]
        self.assertEqual((run["name"], run["frames"], run["detail"], run["chunk"]), ("p1-a-t1-hd", 362, 1.0, None))
        self.assertIn("p1-a-t1-hd", self.summary())
        self.assert_back()

    def test_hd_scene_logged(self):
        self.make_clip("x.mp4")
        self.list(scene("a", kind="hd", args="x.mp4 --size 1088x1920"))
        self.assertEqual(self.run_night(), 0)
        run = [json.loads(line) for line in self.cfg.runs.read_text(encoding="utf-8").splitlines()][-1]
        self.assertEqual((run["name"], run["source"], run["frames"], run["overlap"]), ("p1-a-t1-hd", "x.mp4", 12, -1))
        self.assertIn("nét SeedVR2", self.summary())

    def test_three_failures_in_a_row(self):
        self.list(*[scene(f"c{k}") for k in range(5)])
        self.world.does = {"p1-c0-t1-small": "error", "p1-c1-t1-small": "hang", "p1-c2-t1-small": "refuse"}
        self.assertEqual(self.run_night(), 3)
        self.assertEqual([r for _, r in self.rows()], ["failed", "timeout", "failed"])
        self.assertIn("Ba cảnh lỗi liên tiếp", self.summary())
        self.assertIn("Chưa quay: p1-c3-t1-small, p1-c4-t1-small", self.summary())
        self.assertIn("out of memory", self.summary())
        self.assert_back()

    def test_deadline_in_the_middle(self):
        self.clock.t = AT("2026-12-19T04:16:00").timestamp()
        self.list(*[scene(f"c{k}") for k in range(4)])              # 2.5 min each: 4:16, 4:18.5, then it is past 4:20
        self.assertEqual(self.run_night(), 0)
        self.assertEqual(len(self.rows()), 2)
        self.assertGreater(self.clock.t, AT("2026-12-19T04:20:00").timestamp())   # the one that had begun was finished
        self.assertIn("không nhận cảnh mới", self.summary())
        self.assertIn("2 được, 0 hỏng, 2 chưa quay", self.summary())
        self.assert_back()

    def test_runner_killed_then_check(self):
        self.list(scene("treo", "sharp"), scene("sau"))
        self.world.does = {"p1-treo-t1-sharp": "hang"}
        bystander = gia.spawn("bystander", self.dir)
        p = self.runner(f"{NIGHT}T23:00:00", 0.3)
        self.until(lambda: self.state().get("phase") == "filming" and self.state().get("job"))
        p.kill()
        p.wait()
        self.assertTrue(self.comfy(), "this is what the check is for")
        self.assertFalse(gia.there("gia-engine", self.dir))
        self.clock.t = AT("2026-12-19T04:40:00").timestamp()
        self.assertEqual(kiem.check(self.cfg), 0)
        self.assert_back()
        self.assertIsNone(bystander.poll(), "the check ended a process that the runner had not written down")
        self.assertIn("chết hoặc bị tắt giữa chừng", self.summary())
        self.assertIn("Chưa quay: p1-treo-t1-sharp, p1-sau-t1-small", self.summary())

    # what lies between them
    def test_two_failures_then_a_good_one_goes_on(self):
        self.list(*[scene(f"c{k}") for k in range(6)])
        self.world.does = {f"p1-c{k}-t1-small": "error" for k in (0, 1, 3, 4)}
        self.assertEqual(self.run_night(), 0)
        self.assertEqual(len(self.rows()), 6)

    def test_deaf_job_restarts_comfyui(self):
        self.list(scene("diec"), scene("sau"))
        self.world.does = {"p1-diec-t1-small": "deaf"}
        self.assertEqual(self.run_night(), 0)
        self.assertEqual([r for _, r in self.rows()], ["timeout", "ok"])
        self.assertEqual(self.world.events().count("comfy-start"), 2)
        self.assert_back()

    def test_comfyui_dies(self):
        self.list(scene("chet"), scene("sau"))
        self.world.does = {"p1-chet-t1-small": "die"}
        self.assertEqual(self.run_night(), 0)
        self.assertEqual([r for _, r in self.rows()], ["failed", "ok"])
        self.assert_back()

    def test_comfyui_never_starts(self):
        (self.dir / "comfy-fails").touch()
        self.list(scene("a"))
        self.assertEqual(self.run_night(), 3)
        self.assertIn("ComfyUI không bật lên được", self.summary())
        self.assert_back()

    def test_comfyui_starts_at_the_second_try(self):
        (self.dir / "comfy-fails").write_text("1")
        self.list(scene("a"))
        self.assertEqual(self.run_night(), 0)
        self.assertEqual([r for _, r in self.rows()], ["ok"])
        log = self.log()
        self.assertIn("ComfyUI did not start (try 1), exit 1: The engine is using the card. Stop it first.", log)
        self.assertIn("ComfyUI ready", log)
        self.assertEqual(self.world.events().count("comfy-start"), 2)
        self.assert_back()

    def test_comfyui_start_waits_for_the_card(self):
        self.list(scene("a"))
        holders = iter([[4242], [4242], [4242]])
        with mock.patch.object(chung, "card_holders", side_effect=lambda cfg: next(holders, [])):
            self.assertEqual(self.run_night(), 0)
        self.assertIn("card let go after 3 s", self.log())
        self.assertEqual([r for _, r in self.rows()], ["ok"])

    def test_ctrl_c_and_a_bug_bring_engine_back(self):
        def stop():
            raise KeyboardInterrupt
        self.list(scene("a"), scene("b"))
        self.clock.plan = [(AT(f"{NIGHT}T22:01:00"), stop)]
        self.assertEqual(self.run_night(), 3)
        self.assertIn("Có người dừng", self.summary())
        self.assert_back()
        with mock.patch.object(dem, "film", side_effect=RuntimeError("a bug")):
            self.assertEqual(self.run_night(), 3)
        self.assertIn("RuntimeError: a bug", self.summary())
        self.assert_back()

    def test_notes_that_cannot_be_written_do_not_keep_engine_off(self):
        self.list(scene("a"))
        real = chung.write

        def full(path, text, **more):
            if '"phase": "restoring"' in text:
                raise OSError("disk full")
            real(path, text, **more)
        with mock.patch.object(chung, "write", full):
            self.assertEqual(self.run_night(), 0)
        self.assert_back()

    def test_state_read_while_it_is_replaced(self):
        chung.save_state(self.cfg, {}, night=NIGHT)
        real, times = Path.read_text, []

        def busy(path, *a, **k):
            times.append(1)
            if len(times) < 4:
                raise PermissionError(13, "Permission denied")
            return real(path, *a, **k)
        with mock.patch.object(Path, "read_text", busy):
            self.assertEqual(chung.load_state(self.cfg)["night"], NIGHT)

    def test_engine_comes_back_in_the_middle(self):
        self.list(scene("a", "sharp"), scene("b"))
        self.world.does = {"p1-a-t1-sharp": 600}
        self.clock.plan = [(AT(f"{NIGHT}T22:02:00"), lambda: gia.spawn("gia-engine", self.dir))]
        self.assertEqual(self.run_night(), 3)
        self.assertIn("nhường card", self.summary())
        self.assertEqual(self.rows(), [], "it must stop during the scene, not after it")
        self.assertEqual(self.world.events().count("engine-stop"), 1)
        self.assertNotIn("engine-start", self.world.events())
        self.assert_back()

    def test_engine_cannot_be_stopped(self):
        (self.dir / "engine-stays").touch()
        self.list(scene("a"))
        self.assertEqual(self.run_night(), 3)
        self.assertNotIn("comfy-start", self.world.events())
        self.assert_back()

    def test_engine_starts_at_the_second_try(self):
        (self.dir / "engine-fails").write_text("1")
        self.list(scene("a"))
        self.assertEqual(self.run_night(), 0)
        self.assertEqual(self.world.events().count("engine-start"), 2)
        self.assert_back()

    def test_engine_does_not_come_back(self):
        for flag, word in (("engine-mute", "KHÔNG TRẢ LỜI ĐÚNG"), ("never-loads", "CHƯA CHẠY")):
            with self.subTest(flag):
                (self.dir / flag).touch()
                self.list(scene(flag))
                self.assertEqual(self.run_night(), 1)
                self.assertIn(word, self.summary())
                self.assertEqual(self.world.events().count("engine-stop"), 1, "restoring must never stop the engine")
                self.assertFalse(self.comfy())
                (self.dir / flag).unlink()
                (self.dir / "events.txt").unlink()

    def test_second_start_goes_on_with_the_rest(self):
        self.list(scene("a"), scene("b"))
        self.world.does = {"p1-b-t1-small": "error"}
        self.run_night()
        self.world.does = {}
        self.assertEqual(self.run_night(), 0)
        self.assertEqual(self.rows(), [("p1-a-t1-small", "ok"), ("p1-b-t1-small", "failed"), ("p1-b-t1-small", "ok")])

    # the list may change while the night runs
    def while_filming(self, name, change):
        """Calls change() while the scene is being filmed."""
        film = dem.film

        def filming(cfg, state, job):
            if job["name"] == name:
                change()
            return film(cfg, state, job)
        p = mock.patch.object(dem, "film", filming)
        p.start()
        self.addCleanup(p.stop)

    def test_list_grows_in_the_night(self):
        self.list(scene("a"), scene("b"))
        self.while_filming("p1-a-t1-small", lambda: self.list(scene("a"), scene("c"), scene("b"), scene("d")))
        self.assertEqual(self.run_night(), 0)
        self.assertEqual(self.rows(), [(f"p1-{n}-t1-small", "ok") for n in "acbd"])
        self.assertIn("4 được, 0 hỏng, 0 chưa quay", self.summary())
        self.assertIn("the list has changed: 4 scenes", self.log())
        self.assert_back()

    def test_scene_dropped_in_the_night(self):
        self.list(scene("a"), scene("b"), scene("c"))
        self.while_filming("p1-a-t1-small", lambda: self.list(scene("a"), scene("c")))
        self.assertEqual(self.run_night(), 0)
        self.assertEqual(self.rows(), [("p1-a-t1-small", "ok"), ("p1-c-t1-small", "ok")])
        self.assertIn("2 được, 0 hỏng, 0 chưa quay", self.summary())

    def test_faulty_change_is_ignored(self):
        for text in ("[{", "[]", json.dumps([scene("x", args="--prompt-file not-there.txt")])):
            with self.subTest(text):
                self.list(scene("a"), scene("b"))
                self.while_filming("p1-a-t1-small", lambda: (self.cfg.jobs / f"{NIGHT}.json").write_text(text, encoding="utf-8"))
                self.assertEqual(self.run_night(), 0)
                self.assertEqual(self.rows(), [("p1-a-t1-small", "ok"), ("p1-b-t1-small", "ok")])
                self.assertIn("the changed list has faults", self.log())
                self.assert_back()
                self.tearDown()
                self.setUp()

    def test_failed_scene_is_not_tried_again(self):
        self.list(scene("a"), scene("b"))
        self.world.does = {"p1-a-t1-small": "error"}
        self.while_filming("p1-b-t1-small", lambda: self.list(scene("a"), scene("b"), scene("c")))
        self.assertEqual(self.run_night(), 0)
        self.assertEqual(self.rows(), [("p1-a-t1-small", "failed"), ("p1-b-t1-small", "ok"), ("p1-c-t1-small", "ok")])

    # stills
    def clip(self, name):
        import av
        import numpy as np
        (self.dir / "output").mkdir(exist_ok=True)
        with av.open(str(self.dir / "output" / f"{name}_00001_.mp4"), "w") as c:
            s = c.add_stream("mpeg4", rate=24)
            s.width, s.height, s.pix_fmt = 64, 96, "yuv420p"
            for level in (20, 120, 220):                           # only the last frame is bright
                for p in s.encode(av.VideoFrame.from_ndarray(np.full((96, 64, 3), level, "u1"), format="rgb24")):
                    c.mux(p)
            for p in s.encode():
                c.mux(p)

    def chain(self):
        self.list(scene("a") | {"still": "sp-a.png"}, scene("b", args="--prompt-file {P} --image sp-a.png"), scene("c"))

    def test_still_of_the_last_frame(self):
        from PIL import Image
        self.chain()
        self.clip("p1-a-t1-small")
        (self.dir / "input" / "sp-a.png").write_text("an old one")
        self.assertEqual(self.run_night(), 0)
        self.assertEqual([r for _, r in self.rows()], ["ok"] * 3)
        with Image.open(self.dir / "input" / "sp-a.png") as im:
            self.assertEqual(im.size, (64, 96))
            self.assertGreater(im.convert("L").getpixel((30, 40)), 200)

    def test_scene_without_its_still_is_skipped(self):
        for broken in (False, True):                               # the scene before it failed / its clip cannot be read
            with self.subTest(broken):
                self.setUp() if broken else None
                self.chain()
                (self.dir / "input" / "sp-a.png").write_text("an old one")
                if not broken:
                    self.world.does = {"p1-a-t1-small": "error"}
                self.assertEqual(self.run_night(), 0)
                self.assertEqual([r for _, r in self.rows()], ["ok" if broken else "failed", "skipped", "ok"])
                self.assertNotIn("p1-b-t1-small", str(self.world.history))
                self.assertIn("bỏ qua", self.summary())
                self.assert_back()
                if not broken:
                    self.tearDown()

    # nothing is touched
    def test_without_permission(self):
        self.list(scene("a"))
        for text in (None, "{}", '{"nights": ["2026-12-19"]}', "broken"):
            self.cfg.approval.unlink(missing_ok=True)
            if text:
                self.cfg.approval.write_text(text)
            self.assertEqual(self.run_night(), 2)
        self.untouched()

    def test_daytime(self):
        self.list(scene("a"))
        for at in (f"{NIGHT}T09:00:00", f"{NIGHT}T21:54:00", "2026-12-19T04:20:00", "2026-12-19T04:40:00"):
            self.clock.t = AT(at).timestamp()
            self.assertEqual(self.run_night(), 2, at)
        self.untouched()

    def test_faulty_lists(self):
        (self.dir / "input" / "there.png").touch()
        self.make_clip("there.mp4")
        P = "--prompt-file {P} "
        faults = [scene("a", kind="big"), scene("Mưa"), scene("a", args="--prompt-file C:/not/there.txt"), scene("a", args=P + "--what 1"),
                  scene("a", args=P + "--image gone.png"), scene("a", kind="sharp", args=P), scene("a", args=P + "--refine 704x1280"),
                  scene("a") | {"still": "there.png"}, scene("a", args=P + "--image sp-a.png") | {"still": "sp-a.png"},
                  {"film": "1"}, "text", scene("a", args=P + "--guide-clip 0:gone.mp4"),
                  scene("a", args=P + "--last gone.png"),  # a sharp take may have pins
                  scene("a", kind="hd", args="gone.mp4 --size 1088x1920"), scene("a", kind="hd", args="there.mp4"),
                  scene("a", kind="hd", args="there.mp4 --size 1088x1920") | {"still": "sp-a.png"}]
        for f in faults:
            self.list(scene("good"), f)
            jobs, bad = dem.read_jobs(self.cfg.jobs / f"{NIGHT}.json", self.cfg.inputs)
            self.assertEqual((len(jobs), len(bad)), (1, 1), f"{f} {bad}")
            self.assertEqual(self.run_night(), 2)
        self.list(scene("a"), scene("a"))
        self.assertEqual(self.run_night(), 2)
        self.list()
        self.assertEqual(self.run_night(), 2)
        (self.cfg.jobs / f"{NIGHT}.json").unlink()
        self.assertEqual(self.run_night(), 2)
        self.untouched()

    def test_foreign_comfyui(self):
        stranger = gia.spawn("gia-comfy-main", self.dir)
        self.list(scene("a"))
        self.assertEqual(self.run_night(), 2)
        self.untouched()
        self.clock.t = AT("2026-12-19T04:40:00").timestamp()
        self.assertEqual(kiem.check(self.cfg), 0)                   # The engine is on: fine
        chung.kill(json.loads((self.dir / "gia-engine.json").read_text()))
        self.assertEqual(kiem.check(self.cfg), 1)                   # off, and a stranger on the card: only reported
        self.assertIsNone(stranger.poll())
        self.assertIn("ComfyUI khác", self.summary())

    def test_window(self):
        for at, night in (("2026-12-18T21:55:00", NIGHT), ("2026-12-18T23:59:59", NIGHT), ("2026-12-19T00:00:00", NIGHT),
                          ("2026-12-19T04:19:59", NIGHT), ("2027-01-01T01:00:00", "2026-12-31")):
            self.assertEqual(dem.window(AT(at))[0], night)
        for at in ("2026-12-18T21:54:59", "2026-12-19T04:20:00", "2026-12-18T12:00:00"):
            self.assertIsNone(dem.window(AT(at)))

    def test_early_start_waits_for_ten(self):
        self.clock.t = AT(f"{NIGHT}T21:57:00").timestamp()
        self.list(scene("a"))
        self.run_night()
        self.assertEqual(self.state()["began"], f"{NIGHT} 22:00:00")

    # the check, in other weather
    def test_check_ends_a_runner_that_still_films(self):
        self.list(scene("treo", "sharp"))
        self.world.does = {"p1-treo-t1-sharp": "hang"}
        p = self.runner(f"{NIGHT}T23:00:00", 0.3)
        self.until(lambda: self.state().get("phase") == "filming")
        self.clock.t = AT("2026-12-19T04:40:00").timestamp()
        self.assertEqual(kiem.check(self.cfg), 0)
        self.assertIsNotNone(p.poll())
        self.assertIn("bài kiểm tra đã dừng", self.summary())
        self.assert_back()

    def test_check_waits_for_a_restore_under_way(self):
        (self.dir / "engine-slow").touch()
        self.list(scene("a"))
        self.world.does = {"p1-a-t1-small": 0}
        p = self.runner("2026-12-19T04:19:00", 0.01)
        self.until(lambda: self.state().get("phase") == "restoring")
        self.clock.t, self.clock.pause = AT("2026-12-19T04:40:00").timestamp(), 0.1
        self.assertEqual(kiem.check(self.cfg), 0)
        self.assertEqual(p.wait(10), 0, "the runner must be left to finish")
        self.assertEqual(self.world.events().count("engine-start"), 1)
        self.assertIn("Quay hết danh sách", self.summary())
        self.assert_back()

    def test_check_ends_a_restore_that_hangs(self):
        self.list(scene("a"))
        self.world.does = {"p1-a-t1-small": 0}
        (self.dir / "engine-slow").touch()
        p = self.runner("2026-12-19T04:19:00", 0.01)
        self.until(lambda: self.state().get("phase") == "restoring")
        self.clock.t, self.cfg.lock_wait = AT("2026-12-19T04:40:00").timestamp(), 0
        self.assertEqual(kiem.check(self.cfg), 0)
        self.assertIsNotNone(p.poll())
        self.assert_back()

    def test_runner_killed_while_comfyui_starts(self):
        (self.dir / "comfy-slow").touch()
        self.list(scene("a"))
        p = self.runner(f"{NIGHT}T23:00:00", 0.1)
        self.until(self.comfy)
        p.kill()
        p.wait()
        state = self.state()
        chung.save_state(self.cfg, state, comfy=None)               # the worst moment: born, but not written down yet
        self.clock.t = AT("2026-12-19T04:40:00").timestamp()
        self.assertEqual(kiem.check(self.cfg), 0)
        self.assert_back()

    def test_used_again_number_is_left_alone(self):
        bystander = gia.spawn("bystander", self.dir)
        wrong = {"pid": bystander.pid, "born": 1.0}
        chung.save_state(self.cfg, {}, night=NIGHT, phase="filming", runner=wrong, comfy=wrong, starter=None, list=["x"])
        self.clock.t = AT("2026-12-19T04:40:00").timestamp()
        self.assertEqual(kiem.check(self.cfg), 0)
        self.assertIsNone(bystander.poll())

    def test_check_on_a_night_without_filming(self):
        self.clock.t = AT("2026-12-19T04:40:00").timestamp()
        self.assertEqual(kiem.check(self.cfg), 0)
        self.assertEqual(self.world.events(), ["ask"])              # on already: one question, no start
        self.assertIn("đêm này không quay", self.summary())

    def test_check_starts_engine_on_a_night_without_filming(self):
        chung.kill(json.loads((self.dir / "gia-engine.json").read_text()))
        self.clock.t = AT("2026-12-19T04:40:00").timestamp()
        self.assertEqual(kiem.check(self.cfg), 0)
        self.assertEqual(self.world.events(), ["engine-start", "ask"])
        self.assert_back()

    def test_second_runner_is_turned_away(self):
        self.list(scene("a"))
        with chung.lock(self.cfg, "runner"):
            self.assertEqual(self.run_night(), 2)
        self.untouched()

    # from a code audit
    def test_late_check_leaves_a_healthy_night_alone(self):
        """Windows runs a missed 04:40 check when the PC is back: at 22:10 that must not end the runner."""
        self.list(scene("dai", "sharp"))
        self.world.does = {"p1-dai-t1-sharp": "hang"}
        p = self.runner(f"{NIGHT}T22:00:00", 0.3)
        self.until(lambda: self.state().get("phase") == "filming" and self.comfy())
        for at in (f"{NIGHT}T22:10:00", "2026-12-19T03:00:00"):
            self.clock.t = AT(at).timestamp()
            self.assertEqual(kiem.check(self.cfg), 0)
            self.assertIsNone(p.poll(), "the check ended a runner in its own hours")
            self.assertTrue(self.comfy())
        self.assertNotIn("engine-start", self.world.events())
        self.clock.t = AT("2026-12-19T04:40:00").timestamp()       # the same runner at the usual time: ended
        self.assertEqual(kiem.check(self.cfg), 0)
        self.assertIsNotNone(p.poll())
        self.assert_back()

    def test_check_after_noon_belongs_to_the_night_before(self):
        self.list(scene("treo"))
        self.world.does = {"p1-treo-t1-small": "hang"}
        p = self.runner(f"{NIGHT}T23:00:00", 0.3)
        self.until(lambda: self.state().get("phase") == "filming" and self.state().get("job"))
        p.kill()
        p.wait()
        self.clock.t = AT("2026-12-19T13:00:00").timestamp()
        self.assertEqual(kiem.check(self.cfg), 0)
        self.assertIn("chết hoặc bị tắt giữa chừng", self.summary())
        self.assertFalse((self.cfg.logs / "2026-12-19").exists(), "a night that has not begun got a summary")
        self.assert_back()

    def test_names_of_programs_count(self):
        """A shell or an editor that only names the paths is neither the engine nor ComfyUI."""
        self.assertTrue(chung.engine_there(self.cfg))
        self.cfg.engine_names = [Path(sys.executable).name]
        self.assertTrue(chung.engine_there(self.cfg))
        self.cfg.engine_names, self.cfg.comfy_names = ["engine.exe"], ["khac.exe"]
        gia.spawn("gia-comfy-main", self.dir)
        self.assertFalse(chung.engine_there(self.cfg))
        self.assertFalse(chung.comfy_there(self.cfg))
        self.assertEqual(chung.named([Path(sys.executable).name.upper()]).count(os.getpid()), 1)

    def test_waits_for_another_program_on_the_card(self):
        self.list(scene("a"))
        until = AT(f"{NIGHT}T22:40:00").timestamp()
        with mock.patch.object(chung, "strangers", side_effect=lambda cfg: [4242] if self.clock.t < until else []):
            self.assertEqual(self.run_night(), 0)
        self.assertGreaterEqual(self.state()["began"], f"{NIGHT} 22:40:00")
        self.assertIn("[4242]: waiting up to 2 h", self.log())
        self.assert_back()

    def test_another_program_that_stays_on_the_card(self):
        self.list(scene("a"))
        with mock.patch.object(chung, "strangers", return_value=[4242]):
            self.assertEqual(self.run_night(), 2)
            self.untouched()
            chung.kill(json.loads((self.dir / "gia-engine.json").read_text()))
            self.clock.t = AT("2026-12-19T04:40:00").timestamp()
            self.assertEqual(kiem.check(self.cfg), 1)               # The engine is off and does not fit beside it: only reported
        self.assertNotIn("engine-start", self.world.events())
        self.assertIn("đang giữ card", self.summary())

    def test_silent_comfyui_is_started_once_more(self):
        self.list(scene("a"))
        real, heard = chung.comfy_answers, iter([False, False])     # before the night: none; the first start: alive but silent
        with mock.patch.object(chung, "comfy_answers", side_effect=lambda cfg: next(heard, None) is None and real(cfg)):
            self.assertEqual(self.run_night(), 0)
        self.assertEqual(self.world.events().count("comfy-start"), 2)
        self.assert_back()

    def test_summary_held_open_does_not_end_the_night(self):
        self.list(scene("a"), scene("b"))
        real = os.replace

        def held(new, path):
            if Path(path).name == "tom-tat.md" and self.clock.t < AT(f"{NIGHT}T22:04:00").timestamp():
                raise PermissionError(13, "held open")
            return real(new, path)
        with mock.patch.object(os, "replace", held):
            self.assertEqual(self.run_night(), 0)
        self.assertEqual([r for _, r in self.rows()], ["ok", "ok"])
        self.assertIn("tom-tat.md was not written", self.log())
        self.assertEqual(list((self.cfg.logs / NIGHT).glob("*.new")), [])
        self.assert_back()

    def test_summary_counts_a_scene_by_its_last_try(self):
        self.list(scene("a"), scene("b"))
        self.world.does = {"p1-b-t1-small": "error"}
        self.assertEqual(self.run_night(), 0)
        self.assertIn("1 được, 1 hỏng, 0 chưa quay", self.summary())
        self.world.does = {}
        self.assertEqual(self.run_night(), 0)
        self.assertIn("2 được, 0 hỏng, 0 chưa quay", self.summary())

    def test_powershell_start_like_comfyui_ps1(self):
        """The real start script leaves ComfyUI behind with Start-Process and redirected output: is it found, and do we not wait for it?"""
        ps1 = self.dir / "gia-start.ps1"
        ps1.write_text(f"""Start-Process '{sys.executable}' -ArgumentList @('"{HERE / 'gia.py'}"','gia-comfy-main','"{self.dir}"') -WindowStyle Hidden `
  -RedirectStandardOutput '{self.dir}\\o.log' -RedirectStandardError '{self.dir}\\e.log'
Start-Sleep 2
'Ready'""", encoding="utf-8")
        self.cfg.comfy_start = [shutil.which("pwsh") or "powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps1)]
        state, began = {}, time.time()
        with mock.patch.object(chung, "comfy_answers", return_value=True):
            self.assertTrue(dem.comfy_on(self.cfg, state, NIGHT))
        self.assertLess(time.time() - began, 20)
        self.assertEqual([state["comfy"]], chung.find(self.cfg.comfy_marks))
        self.assertTrue(chung.free_card(self.cfg, state, NIGHT))
        self.assertEqual(chung.find(self.cfg.comfy_marks), [])


if __name__ == "__main__":
    unittest.main(verbosity=2, warnings="ignore")
