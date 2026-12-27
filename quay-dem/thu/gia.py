"""Stand-ins for the tests: a ComfyUI, an engine and a clock. No graphics card, no real port, no real command.

As a program (python gia.py WHAT FOLDER ...) it plays the commands that the runner calls. The long-lived "processes" are real
ones that only sleep, so ending them by number is tested for real. World answers for both over HTTP, on free ports.
"""
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import chung


class Clock:
    """Time that only passes when somebody sleeps. `plan` holds (moment, function) to run when that moment is reached."""

    def __init__(self, at, pause=0.001):
        self.t, self.pause, self.plan = at.timestamp(), pause, []

    def time(self):
        return self.t

    def sleep(self, seconds):
        self.t += seconds
        time.sleep(self.pause)
        for item in [p for p in self.plan if p[0].timestamp() <= self.t]:
            self.plan.remove(item)
            item[1]()


def config(folder, clock):
    """The Config of the stand-ins. Everything lives in one temporary folder, whose name is in every command line."""
    folder, me = Path(folder), [sys.executable, str(HERE / "gia.py")]
    ports = json.loads((folder / "ports.json").read_text())
    return chung.Config(
        comfy_url=f"http://127.0.0.1:{ports[0]}", health_url=f"http://127.0.0.1:{ports[1]}/health",
        comfy_start=[*me, "comfy-start", str(folder)], comfy_marks=["gia-comfy-main", str(folder)],
        engine_start=[*me, "engine-start", str(folder)], engine_stop=[*me, "engine-stop", str(folder)],
        engine_marks=["gia-engine", str(folder)], ask=[*me, "ask", str(folder)],
        logs=folder / "nhat-ky", jobs=folder / "viec", approval=folder / "duyet.json", inputs=folder / "input", outputs=folder / "output",
        runs=folder / "runs.jsonl", clock=clock)


def spawn(what, folder):
    p, out = chung.start([sys.executable, str(HERE / "gia.py"), what, str(folder)])
    out.close()
    (Path(folder) / f"{what}.json").write_text(json.dumps(chung.identity(p.pid)))
    return p


def there(what, folder):
    try:
        return chung.alive(json.loads((Path(folder) / f"{what}.json").read_text()))
    except (FileNotFoundError, ValueError):
        return False


class World:
    """The fake ComfyUI and the engine as their HTTP answers. `does` says what happens to a scene, by the name of its film file."""

    def __init__(self, folder, clock):
        self.folder, self.clock, self.does = Path(folder), clock, {}
        self.running, self.pending, self.history, self.calls, self.life = None, [], {}, [], None
        self.guard = threading.RLock()
        world = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def answer(self, body, code=200):
                data = b"" if body is None else json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.path == "/health":
                    return self.answer({"loaded": there("gia-engine", world.folder) and not (world.folder / "never-loads").exists()})
                with world.guard:
                    if not world.comfy_lives():
                        return self.connection.close()
                    world.work()
                    if self.path.startswith("/history/"):
                        job = self.path.rsplit("/", 1)[1]
                        return self.answer({job: world.history[job]} if job in world.history else {})
                    if self.path == "/queue":
                        return self.answer({"queue_running": [[0, world.running[0]]] if world.running else [],
                                            "queue_pending": [[0, j[0]] for j in world.pending]})
                    self.answer({})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with world.guard:
                    if not world.comfy_lives():
                        return self.connection.close()
                    world.work()
                    world.calls.append((self.path, body if self.path != "/prompt" else body["prompt_id"]))
                    if self.path == "/prompt":
                        name = body["prompt"]["save"]["inputs"]["filename_prefix"]
                        if world.does.get(name) == "refuse":
                            return self.answer({"error": "bad node"}, 400)
                        world.pending.append((body["prompt_id"], name))
                        world.work()
                        return self.answer({"prompt_id": body["prompt_id"]})
                    if self.path == "/queue":
                        world.pending = [j for j in world.pending if j[0] not in body.get("delete", [])]
                    if self.path == "/interrupt" and world.running and world.running[0] == body.get("prompt_id") \
                            and world.does.get(world.running[1]) != "deaf":
                        world.finish("error", [["execution_interrupted", {}]])
                    self.answer(None)                             # like the real one: 200 and an empty body

        self.servers = [ThreadingHTTPServer(("127.0.0.1", 0), Handler) for _ in range(2)]
        for s in self.servers:
            threading.Thread(target=s.serve_forever, args=(0.05,), daemon=True).start()
        (self.folder / "ports.json").write_text(json.dumps([s.server_port for s in self.servers]))

    def comfy_lives(self):
        if not there("gia-comfy-main", self.folder):
            return False
        life = (self.folder / "gia-comfy-main.json").read_text()
        if life != self.life:                                      # a new ComfyUI knows nothing of the old one's jobs
            self.life, self.running, self.pending, self.history = life, None, [], {}
        return True

    def finish(self, status, messages=(), outputs=None):
        self.history[self.running[0]] = {"status": {"status_str": status, "messages": list(messages)}, "outputs": outputs or {}}
        self.running = None

    def work(self):
        if not self.running and self.pending:
            self.running = (*self.pending.pop(0), self.clock.time())
        if not self.running:
            return
        _, name, since = self.running
        does = self.does.get(name, 150)
        if does == "error":
            self.finish("error", [["execution_error", {"node_type": "SamplerCustomAdvanced", "exception_message": "out of memory"}]])
        elif does == "die":
            chung.kill(json.loads((self.folder / "gia-comfy-main.json").read_text()))
        elif isinstance(does, (int, float)) and self.clock.time() - since >= does:
            self.finish("success", outputs={"save": {"images": [{"subfolder": "", "filename": f"{name}_00001_.mp4"}], "animated": [True]}})

    def events(self):
        try:
            return (self.folder / "events.txt").read_text(encoding="utf-8").split()
        except FileNotFoundError:
            return []

    def close(self):
        for s in self.servers:
            s.shutdown()
            s.server_close()


def play(what, folder, *rest):
    folder = Path(folder)
    if what in ("gia-comfy-main", "gia-engine", "bystander"):
        time.sleep(600)
        return 0
    if what == "runner":
        import dem
        from datetime import datetime
        return dem.run_night(config(folder, Clock(datetime.fromisoformat(rest[0]), float(rest[1]))))
    with open(folder / "events.txt", "a", encoding="utf-8") as f:
        f.write(what + "\n")
    if what == "comfy-start":
        fails = folder / "comfy-fails"                             # empty: always; a number: that many times
        if fails.exists():
            print("The engine is using the card. Stop it first.")
            if left := fails.read_text().strip():
                fails.write_text(str(int(left) - 1)) if int(left) > 1 else fails.unlink()
            return 1
        spawn("gia-comfy-main", folder)
        if (folder / "comfy-slow").exists():
            time.sleep(30)
    elif what == "engine-stop":
        with_engine = folder / "gia-engine.json"
        if with_engine.exists() and not (folder / "engine-stays").exists():
            chung.kill(json.loads(with_engine.read_text()))
    elif what == "engine-start":
        if (folder / "engine-slow").exists():
            time.sleep(4)
        fails = folder / "engine-fails"
        if fails.exists():
            left = int(fails.read_text()) - 1
            fails.write_text(str(left)) if left else fails.unlink()
            return 1
        if not there("gia-engine", folder):
            spawn("gia-engine", folder)
    elif what == "ask":
        print("api key: SECRET-123")                               # must never reach a file
        print("Error: model not found" if (folder / "engine-mute").exists() else "Thủ đô của Việt Nam là Hà Nội.")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(play(*sys.argv[1:]))
