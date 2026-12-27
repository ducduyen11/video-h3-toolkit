"""Shared by the night runner (dem.py) and the 04:40 check (kiem.py): settings, the state file, processes, and the way back to the engine.

Nothing here runs at import. real() is the only place that names the real ComfyUI, the real engine and their ports;
the tests build their own Config and never call real().
"""
import contextlib
import json
import msvcrt
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import psutil

HERE = Path(__file__).resolve().parent
QUESTION = "Thủ đô của Việt Nam là thành phố nào? Trả lời một câu ngắn."
ANSWER = ("hà nội", "hanoi")
NO_WINDOW = 0x08000000


@dataclass
class Config:
    comfy_url: str
    health_url: str
    comfy_start: list            # command that starts ComfyUI and returns when it answers
    comfy_marks: list            # all of these are in the command line of the ComfyUI process
    engine_start: list             # The engine is another AI that normally holds the card; leave the four lists empty when there is none
    engine_stop: list
    engine_marks: list             # in the command line of the engine processes
    ask: list                    # command that asks the engine; the question is added at the end
    logs: Path                   # one folder per night, and now.json
    jobs: Path                   # one list per night: YYYY-MM-DD.json
    approval: Path               # {"nights": ["YYYY-MM-DD", ...], "words": "..."}; without it nothing is stopped
    inputs: Path                 # ComfyUI's input folder
    outputs: Path                # and its output folder
    runs: Path                   # runs.jsonl
    clock: object = time         # anything with time() and sleep()
    limits: dict = field(default_factory=lambda: {"small": 8 * 60, "sharp": 20 * 60, "hd": 15 * 60})   # up to 124 frames
    poll: float = 2
    cancel_wait: float = 45      # how long a cancelled job may take to leave the card
    load_wait: float = 300       # how long the engine may take to load
    lock_wait: float = 15 * 60   # how long the check waits for a restore that is already under way
    card_names: list = field(default_factory=list)   # names of processes that hold the card while they exist
    card_wait: float = 90        # how long the card may take to be let go after the stop of the engine
    comfy_tries: int = 3         # starts of ComfyUI that end with an error and leave nothing behind are tried again
    engine_names: list = field(default_factory=list)   # program names that may be the engine or ComfyUI; empty: any. The marks alone also
    comfy_names: list = field(default_factory=list)  # fit a shell or an editor that only names those paths
    stranger_names: list = field(default_factory=list)  # other programs that fill the card: never ended, only waited for
    stranger_wait: float = 2 * 3600   # how long the evening waits for them


def real():
    """The settings of this PC, out of config.json (tools/h3config.py)."""
    sys.path.insert(0, str(HERE.parent / "tools"))
    import h3config
    engine, shell = h3config.C["engine"], shutil.which("pwsh") or "powershell"
    return Config(
        comfy_url=h3config.URL, health_url=engine["health_url"],
        comfy_start=[shell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(HERE.parent / "comfyui.ps1"), "start"],
        comfy_marks=["ComfyUI_windows_portable", "main.py"], comfy_names=["python.exe"],
        engine_start=engine["start"], engine_stop=engine["stop"], engine_marks=engine["marks"], ask=engine["ask"],
        engine_names=engine["names"], card_names=engine["card_names"], stranger_names=h3config.C["stranger_programs"],
        logs=HERE / "nhat-ky", jobs=HERE / "viec", approval=HERE / "duyet.json", inputs=h3config.INPUT, outputs=h3config.OUTPUT, runs=h3config.ROOT / "runs.jsonl")


# ---- time, files

def now(cfg):
    return datetime.fromtimestamp(cfg.clock.time())


def stamp(cfg):
    return now(cfg).strftime("%Y-%m-%d %H:%M:%S")


def log(cfg, night, text):
    folder = cfg.logs / night
    with contextlib.suppress(OSError):           # a line that cannot be written must not keep the engine off
        folder.mkdir(parents=True, exist_ok=True)
        with open(folder / "nhat-ky.log", "a", encoding="utf-8") as f:
            f.write(f"{stamp(cfg)}  {text}\n")


def write(path, text, wait=2):
    """Replaces a file in one step, so a killed writer never leaves half of it. Tries for `wait` seconds while somebody reads it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    new = path.with_name(f"{path.name}.{os.getpid()}.new")
    new.write_text(text, encoding="utf-8")
    until = time.time() + wait
    while True:
        try:
            return os.replace(new, path)
        except PermissionError:                  # somebody is reading it
            if time.time() >= until:
                new.unlink(missing_ok=True)
                raise
            time.sleep(0.1)


def write_summary(cfg, night, text):
    """The summary is for people: a file that cannot be written now must not end the night."""
    try:
        write(cfg.logs / night / "tom-tat.md", text)
    except OSError as e:
        log(cfg, night, f"tom-tat.md was not written: {type(e).__name__}: {e}")


def load_state(cfg):
    for _ in range(50):
        try:
            return json.loads((cfg.logs / "now.json").read_text(encoding="utf-8"))
        except PermissionError:                  # the runner is replacing it this very moment
            time.sleep(0.1)
        except (OSError, ValueError):
            break
    return {}


def save_state(cfg, state, **changes):
    state.update(changes)
    try:
        write(cfg.logs / "now.json", json.dumps(state, ensure_ascii=False, indent=1), wait=5 if state.get("phase") == "restoring" else 30)
    except OSError:
        if state.get("phase") != "restoring":    # on the way back, the engine matters more than the notes
            raise


@contextlib.contextmanager
def lock(cfg, name, wait=0):
    """One holder at a time. Windows lets go of it when the holder dies. Gives False when it is still taken after `wait` seconds."""
    cfg.logs.mkdir(parents=True, exist_ok=True)
    with open(cfg.logs / f"{name}.lock", "a+b") as f:
        until, held = cfg.clock.time() + wait, False
        while not held:
            try:
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                held = True
            except OSError:
                if cfg.clock.time() >= until:
                    break
                cfg.clock.sleep(2)
        try:
            yield held
        finally:
            if held:
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)


# ---- processes: a number alone is not enough, Windows gives it out again, so the time of birth goes with it

def identity(pid):
    try:
        return {"pid": pid, "born": psutil.Process(pid).create_time()}
    except psutil.Error:
        return None


def alive(who):
    try:
        return bool(who) and abs(psutil.Process(who["pid"]).create_time() - who["born"]) < 0.01
    except psutil.Error:
        return False


def kill(who):
    """Ends exactly the recorded process and waits until it is gone. True when it is no longer there."""
    if not alive(who):
        return True
    try:
        p = psutil.Process(who["pid"])
        p.kill()
        p.wait(20)
    except psutil.NoSuchProcess:
        pass
    except psutil.Error:
        return False
    return not alive(who)


def find(marks, born_after=0.0, born_before=float("inf"), names=()):
    """Processes whose command line holds every mark and, when names are given, whose program is one of them."""
    found, names = [], {n.lower() for n in names}
    for p in psutil.process_iter(["name", "cmdline", "create_time"]):
        line = " ".join(p.info["cmdline"] or [])
        if names and (p.info["name"] or "").lower() not in names:
            continue
        if p.pid != os.getpid() and all(m in line for m in marks) and born_after <= (p.info["create_time"] or 0) <= born_before:
            found.append({"pid": p.pid, "born": p.info["create_time"]})
    return found


def start(command):
    """Starts a command with its output in a file. A pipe would stay open in ComfyUI, which inherits it, and we would wait for ever."""
    out = tempfile.TemporaryFile()
    return subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, creationflags=NO_WINDOW), out


def call(command, seconds):
    """Runs a command: (exit code, or None after the time limit; its output). Ends the command and its children at the limit."""
    p, out = start(command)
    with out:
        try:
            code = p.wait(seconds)
        except subprocess.TimeoutExpired:
            code = None
            with contextlib.suppress(psutil.Error):
                for child in psutil.Process(p.pid).children(recursive=True):
                    with contextlib.suppress(psutil.Error):
                        child.kill()
            p.kill()
            p.wait()
        out.seek(0)
        return code, out.read().decode("utf-8", "replace")


# ---- ComfyUI

def get(url, seconds=10):
    with urllib.request.urlopen(url, timeout=seconds) as r:
        return json.load(r)


def comfy_answers(cfg):
    try:
        get(cfg.comfy_url + "/system_stats", 5)
        return True
    except (OSError, ValueError):
        return False


def newborn_comfy(cfg, starter):
    """The ComfyUI that our own start command made: born during that command. The runner made sure that none was there before."""
    return find(cfg.comfy_marks, starter["born"], starter["born"] + 120, cfg.comfy_names)


def comfy_there(cfg):
    return bool(find(cfg.comfy_marks, names=cfg.comfy_names))


def free_card(cfg, state, night):
    """Ends the ComfyUI that the runner recorded, and nothing else."""
    mine = [state.get("comfy")]
    starter = state.get("starter")
    if starter:                                  # killed while ComfyUI was starting: its number may not be written down yet
        kill(starter)
        mine += [c for c in newborn_comfy(cfg, starter) if c != mine[0]]
    gone = True
    for who in mine:
        if alive(who):
            ok = kill(who)
            gone &= ok
            log(cfg, night, f"ComfyUI {who['pid']}: " + ("ended" if ok else "COULD NOT BE ENDED"))
    if gone:
        save_state(cfg, state, comfy=None, starter=None)
    return gone


# ---- the engine

def named(names):
    names = {n.lower() for n in names}
    return [p.pid for p in psutil.process_iter(["name"]) if (p.info["name"] or "").lower() in names]


def card_holders(cfg):
    """Processes that hold the card, found by name: a dying engine may no longer show its command line."""
    return named(cfg.card_names)


def strangers(cfg):
    """Programs of somebody else that fill the card (a model server of another project). Not ours to end."""
    return named(cfg.stranger_names)


def engine_there(cfg):
    return bool(cfg.engine_marks) and bool(find(cfg.engine_marks, names=cfg.engine_names))


def loaded(cfg):
    try:
        return bool(get(cfg.health_url, 5).get("loaded"))
    except (OSError, ValueError, AttributeError):
        return False


def answers(cfg):
    """Asks one question. The output is only searched, never kept: it comes from a program that knows the key."""
    _, out = call([*cfg.ask, QUESTION], 300)
    return any(a in out.lower() for a in ANSWER)


def restore(cfg, state, night, who):
    """Card free, the engine on, one question answered. Safe to run twice. Call it with the "restore" lock held.

    Gives "ok" or what is wrong. It only ever starts the engine: an engine that is there but does not answer is reported, not restarted.
    """
    if not free_card(cfg, state, night):
        result = "card-not-free"
    elif not cfg.engine_start:
        result = "none"                          # nothing to bring back: the card is free, that is all
    elif not loaded(cfg) and comfy_there(cfg):
        result = "foreign-comfyui"               # somebody else's: not ours to end, and both together do not fit on the card
    elif not loaded(cfg) and strangers(cfg):
        result = "card-taken"
    else:
        result = "not-loaded"
        for k in range(3):
            if not loaded(cfg):
                code, _ = call(cfg.engine_start, 400)
                log(cfg, night, f"{who}: start of the engine, try {k + 1}, exit {code}")
                until = cfg.clock.time() + cfg.load_wait
                while not loaded(cfg) and engine_there(cfg) and cfg.clock.time() < until:
                    cfg.clock.sleep(5)
            if loaded(cfg):
                if answers(cfg):
                    result = "ok"
                    break
                result = "no-answer"
            cfg.clock.sleep(10)
    log(cfg, night, f"{who}: the engine {result}")
    save_state(cfg, state, engine={"result": result, "at": stamp(cfg), "by": who})
    return result


# ---- the morning summary

WHY = {"done": "Quay hết danh sách.", "deadline": "Đến 4:20, không nhận cảnh mới.", "three-failures": "Ba cảnh lỗi liên tiếp nên dừng cả đêm.",
       "engine-back": "AI chính được bật lại giữa chừng nên nhường card.", "comfy-dead": "ComfyUI không bật lên được.",
       "engine-not-stopped": "Không tắt được AI chính nên không quay.", "killed": "Chương trình quay chết hoặc bị tắt giữa chừng.",
       "check": "Lúc kiểm tra 4:40 vẫn chưa xong nên bài kiểm tra đã dừng chương trình quay.", "stopped": "Có người dừng chương trình.",
       "error": "Chương trình quay gặp lỗi."}
ENGINE = {"none": "không dùng, card đã trả lại", "ok": "đang chạy, đã trả lời đúng một câu hỏi thử", "not-loaded": "CHƯA CHẠY, bật ba lần không được",
        "no-answer": "ĐANG CHẠY NHƯNG KHÔNG TRẢ LỜI ĐÚNG câu hỏi thử", "card-not-free": "CHƯA BẬT, không tắt được ComfyUI",
        "foreign-comfyui": "CHƯA BẬT, một ComfyUI khác đang chạy mà không phải của đêm quay",
        "card-taken": "CHƯA BẬT, một chương trình khác không phải của đêm quay đang giữ card"}
RESULT = {"ok": "được", "timeout": "treo, đã hủy", "failed": "lỗi", "skipped": "bỏ qua, thiếu ảnh mẫu"}


def results(cfg, night):
    try:
        text = (cfg.logs / night / "results.jsonl").read_text(encoding="utf-8")
    except FileNotFoundError:
        return []
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def summarize(cfg, state, night):
    rows = results(cfg, night)
    last = {r["name"]: r["result"] for r in rows}                                 # a scene tried twice counts once, by its last try
    left = [n for n in state.get("list", []) if n not in last]
    good, skipped = (sum(v == what for v in last.values()) for what in ("ok", "skipped"))
    engine, end = state.get("engine"), state.get("end")
    out = [f"# Đêm quay {night}", "",
           f"- **AI chính:** {ENGINE[engine['result']] + ', lúc ' + engine['at'][11:16] if engine else 'đang tắt để quay'}",
           f"- **Cảnh:** {good} được, {len(last) - good - skipped} hỏng, {f'{skipped} bỏ qua, ' if skipped else ''}{len(left)} chưa quay",
           f"- **Kết thúc:** {WHY[end] if end else 'đang quay'}"]
    if state.get("error"):
        out.append(f"- **Lỗi chương trình:** {state['error']}")
    if rows:
        out += ["", "| Phim | Cảnh | Lần | Loại | Bắt đầu | Mất | Kết quả | Tệp hoặc lỗi |", "|---|---|---|---|---|---|---|---|"]
        for r in rows:
            note = (", ".join(r.get("files", [])) or r.get("why", "")).replace("|", "/").replace("\n", " ")[:300]
            out.append(f"| {r['film']} | {r['scene']} | {r['try']} | {'nét' if r['kind'] == 'sharp' else 'nét SeedVR2' if r['kind'] == 'hd' else 'thử'} | {r['began'][11:16]} | "
                       f"{int(r['seconds'] // 60)}:{int(r['seconds'] % 60):02d} | {RESULT[r['result']]} | {note} |")
    if left:
        out += ["", "Chưa quay: " + ", ".join(left)]
    write_summary(cfg, night, "\n".join(out) + "\n")
