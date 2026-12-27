r"""Films one night's list: 22:00 the engine off, scenes one by one, no new scene after 04:20, then the engine on again and one question asked.

    PY quay-dem\dem.py            tonight's list, quay-dem\viec\YYYY-MM-DD.json (the date of the evening)
    PY quay-dem\dem.py --check    only reads the list and says what is wrong with it; works at any hour

It touches nothing unless duyet.json names the night: that file is your own permission to stop the engine and use the card.
The engine is another AI program that normally holds the card (config.json, "engine"). Without one the runner only films.
A scene: {"film": "1", "scene": "mua-to", "try": 1, "kind": "small" or "sharp", "args": "the argument line of tools/video.py without the name"}
Kind "hd" sharpens a chosen clip with SeedVR2 (tools/upscale.py), args "CLIP --size 1088x1920 [--overlap 2 past 124 frames] [--colour lab] [--seed 1]":
CLIP is a file in ComfyUI's output folder (or a full path); it is copied into the input folder when its turn comes. It may also be
the clip of an earlier scene of the same list (NAME_00001_.mp4), so that takes are filmed and sharpened in one night.
With "still": "sp-name.png" the last frame of the finished clip is saved in ComfyUI's input folder, so that a later scene of the same
list can begin from it (--image sp-name.png) and keep the person and the place. Of an hd scene the still is one chosen frame, or a part
of it: "still": {"name": "sp-name.png", "frame": 139, "crop": [x0, y0, x1, y1], "size": [480, 864]}, the crop in shares 0..1 of the picture.
A scene whose still or clip was never made is skipped.
"""
import argparse
import contextlib
import ctypes
import io
import json
import os
import re
import shlex
import shutil
import sys
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timedelta
from datetime import time as hour
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "tools")]           # the embedded Python does not look beside the script
import chung
import upscale
import video
from chung import alive, log, save_state, stamp

OPEN, LAST = hour(22, 0), hour(4, 20)


class JobFailed(Exception):
    result = "failed"


class JobTimeout(JobFailed):
    result = "timeout"


class NightOver(Exception):
    """Ends the night; the argument is a key of chung.WHY."""


def window(at):
    """(date of the evening, first moment, last moment for a new scene), or None in the daytime. Opens five minutes early, to wait."""
    evening = at.date() if at.time() >= hour(12) else at.date() - timedelta(days=1)
    first, last = datetime.combine(evening, OPEN), datetime.combine(evening + timedelta(days=1), LAST)
    return (evening.isoformat(), first, last) if first - timedelta(minutes=5) <= at < last else None


# ---- the list

def read_jobs(path, inputs, outputs=None):
    """Reads and proves the whole list before anything is stopped. Gives (jobs, problems)."""
    outputs = outputs or inputs.parent / "output"
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(raw, list) or not raw:
            raise ValueError("must be a list with at least one scene")
    except (OSError, ValueError) as e:
        return [], [f"{path.name}: {e}"]
    jobs, bad, made, clips = [], [], set(), {}                   # made: stills; clips: file name -> frames, both of earlier scenes
    for k, r in enumerate(raw, 1):
        said = io.StringIO()
        try:
            job = {"film": str(r["film"]), "scene": str(r["scene"]), "try": int(r["try"]), "kind": r["kind"]}
            if job["kind"] not in ("small", "sharp", "hd"):
                raise ValueError("kind must be small, sharp or hd")
            job["name"] = f"p{job['film']}-{job['scene']}-t{job['try']}-{job['kind']}"
            if not re.fullmatch(r"[a-z0-9-]+", job["name"]):
                raise ValueError(f"film and scene may only have a-z, 0-9 and -: {job['name']}")
            if job["name"] in {j["name"] for j in jobs}:
                raise ValueError(f"twice in the list: {job['name']}")
            args = r["args"] if isinstance(r["args"], list) else shlex.split(r["args"])
            if job["kind"] == "hd":
                jobs.append(read_hd(job, args, r, outputs, said, clips, made))
                continue
            with contextlib.redirect_stderr(said):
                job["graph"], job["record"] = video.build([job["name"], *args])
            record = job["record"]
            if bool(record["refine"]) != (job["kind"] == "sharp"):
                raise ValueError("a sharp scene needs --refine, a small one must not have it")
            used = [record["image"], record["audio"], record.get("last"), *(p.split(":", 1)[1] for p in record["pin"]),
                    *(c.split(":")[1] for c in record.get("guide_clip", [])),        # FRAME:VIDEO[:N]
                    *record.get("ref", []), *(record.get("redraw") or "").split(":")[:2]]               # TAKE:MASK[:STRENGTH]
            if missing := [f for f in used if f and f not in made and not (inputs / f).is_file()]:
                raise ValueError("not in ComfyUI's input folder: " + ", ".join(missing))
            job["needs"] = [f for f in used if f in made]
            if still := r.get("still"):
                if not re.fullmatch(r"sp-[a-z0-9-]+\.png", still) or still in made:
                    raise ValueError(f"still must be a new name like sp-name.png: {still}")
                made.add(still)
            job["still"] = {"name": still} if still else None
            jobs.append(job)
            clips[f"{job['name']}_00001_.mp4"] = record["frames"]
        except (KeyError, ValueError, TypeError, AttributeError, OSError, IndexError) as e:
            bad.append(f"scene {k}: {type(e).__name__}: {e}")
        except SystemExit as e:                                  # argparse, or h3_graph refusing a combination
            lines = said.getvalue().strip().splitlines()
            bad.append(f"scene {k}: {lines[-1] if lines else e}")
    return jobs, bad


def allowed(cfg, night):
    try:
        return night in json.loads(cfg.approval.read_text(encoding="utf-8-sig"))["nights"]
    except (OSError, ValueError, KeyError, TypeError):
        return False


# ---- ComfyUI

def post(cfg, path, body):
    request = urllib.request.Request(cfg.comfy_url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=30) as r:
        return r.read()


def card_let_go(cfg, night):
    """Waits until no process that holds the card is left. A stop command may answer when the command lines are gone,
    but a large engine takes seconds longer to end, and comfyui.ps1 refuses to start while it sees it."""
    began = cfg.clock.time()
    while (left := chung.card_holders(cfg)) and cfg.clock.time() - began < cfg.card_wait:
        cfg.clock.sleep(1)
    waited = round(cfg.clock.time() - began)
    if left:
        log(cfg, night, f"card still held after {waited} s by {left}")
    elif waited:
        log(cfg, night, f"card let go after {waited} s")


def comfy_on(cfg, state, night):
    """Starts ComfyUI once the card is free. A start that ends with an error and leaves no ComfyUI is tried again; one that is
    there but does not answer is ended (ours only) and tried once more."""
    silent = 0
    for k in range(cfg.comfy_tries):
        if k:
            cfg.clock.sleep(15)
        card_let_go(cfg, night)
        ready, code = comfy_start(cfg, state, night, k + 1)
        if ready:
            return True
        if code in (0, None) or state.get("comfy"):
            silent += 1
            if silent == 2 or not chung.free_card(cfg, state, night):
                return False
    return False


def comfy_start(cfg, state, night, n):
    """One start. Writes the number of ComfyUI down as soon as it is born. Gives (ready, exit code of the start command)."""
    p, out = chung.start(cfg.comfy_start)
    starter = chung.identity(p.pid)
    save_state(cfg, state, starter=starter)
    until = time.time() + 150                                    # real time: this is a real program, also in the tests
    while True:
        code = p.poll()
        if starter and not state.get("comfy") and (new := chung.newborn_comfy(cfg, starter)):
            save_state(cfg, state, comfy=new[0])
        if code is not None or time.time() > until:
            break
        time.sleep(0.3)
    if code is None:
        chung.kill(starter)
    out.seek(0)
    said = " | ".join(line.strip() for line in out.read().decode("utf-8", "replace").splitlines() if line.strip())[-300:]
    out.close()
    ready = code == 0 and alive(state.get("comfy")) and chung.comfy_answers(cfg)
    if ready:
        save_state(cfg, state, starter=None)
    log(cfg, night, f"ComfyUI ready, {state['comfy']['pid']}" if ready else f"ComfyUI did not start (try {n}), exit {code}: {said}")
    return ready, code


def cancel(cfg, job_id):
    """Cancels this job only. True when it has left the queue; a job stuck inside one long step does not listen."""
    until = cfg.clock.time() + cfg.cancel_wait
    while True:
        try:
            post(cfg, "/queue", {"delete": [job_id]})
            post(cfg, "/interrupt", {"prompt_id": job_id})
            q = chung.get(cfg.comfy_url + "/queue")
            if job_id not in [i[1] for i in q["queue_running"] + q["queue_pending"]]:
                return True
        except (OSError, ValueError, KeyError):
            pass
        if cfg.clock.time() >= until:
            return False
        cfg.clock.sleep(3)


def limit(cfg, job):
    """Seconds a scene may take before it counts as hung: the kind's limit up to 124 frames, growing with the length as H3's
    time does (measured: 124 frames 110 s, 243 frames 365 s, 362 frames 685 s, so time grows about as frames ** 1.7)."""
    return int(cfg.limits[job["kind"]] * max(1.0, job["record"]["frames"] / 124) ** 1.7)


def read_hd(job, args, r, outputs, said, clips, made):
    """A scene that sharpens: its clip must be there now, or be filmed by an earlier scene; its frame count sets the time limit."""
    import av
    with contextlib.redirect_stderr(said):
        a = upscale.parser().parse_args([*args, job["name"]])
    clip = Path(a.clip) if Path(a.clip).is_absolute() else outputs / a.clip
    if clip.is_file():
        with av.open(str(clip)) as c:
            frames = c.streams.video[0].frames or sum(1 for _ in c.decode(video=0))
    elif a.clip in clips:
        frames = clips[a.clip]
    else:
        raise ValueError(f"not in ComfyUI's output folder and not filmed before it in this list: {a.clip}")
    if still := r.get("still"):
        still = read_still(still, frames)
        if still["name"] in made:
            raise ValueError(f"twice in the list: {still['name']}")
        made.add(still["name"])
    job["graph"], job["record"] = upscale.build(clip.name, job["name"], a.size, a.colour, a.seed, a.model, a.overlap, a.chunk, a.detail)
    if frames > upscale.CHUNK and a.overlap < 0 and not upscale.in_one_part(a.model):
        raise ValueError(f"{frames} frames do not fit the card in one part: add --overlap 2")
    job["record"]["frames"] = frames
    return job | {"copy": (clip, upscale.copy_name(job["name"])), "needs": [], "still": still or None}


def read_still(s, frames):
    """The still of an hd scene: which frame, which part of it, how large."""
    if not isinstance(s, dict) or set(s) - {"name", "frame", "crop", "size"} or not re.fullmatch(r"sp-[a-z0-9-]+\.png", str(s.get("name"))):
        raise ValueError('the still of an hd scene is {"name": "sp-name.png", "frame": 139, "crop": [x0, y0, x1, y1], "size": [480, 864]}')
    crop, size, frame = s.get("crop", [0, 0, 1, 1]), s.get("size"), int(s["frame"])
    if not 0 <= frame < frames:
        raise ValueError(f"still: the clip has no frame {frame}, only 0..{frames - 1}")
    if len(crop) != 4 or not (0 <= crop[0] < crop[2] <= 1 and 0 <= crop[1] < crop[3] <= 1):
        raise ValueError(f"still: crop must be x0, y0, x1, y1 in shares 0..1: {crop}")
    if size is not None and (len(size) != 2 or min(size) < 64 or any(v % 16 for v in size)):
        raise ValueError(f"still: size must be two multiples of 16: {size}")
    return {"name": s["name"], "frame": frame, "crop": crop, "size": size}


def film(cfg, state, job):
    """Films one scene and gives its files. Raises JobFailed, JobTimeout, or NightOver when the engine is back."""
    job_id, began = str(uuid.uuid4()), cfg.clock.time()          # our own number: known even if the answer to the order gets lost
    save_state(cfg, state, job={"id": job_id, "name": job["name"]})
    if copy := job.get("copy"):
        try:
            shutil.copyfile(copy[0], cfg.inputs / copy[1])
        except OSError as e:
            raise JobFailed(f"the clip could not be copied: {e}")
    try:
        post(cfg, "/prompt", {"prompt": job["graph"], "prompt_id": job_id})
    except urllib.error.HTTPError as e:
        raise JobFailed(f"ComfyUI refused it, {e.code}: {e.read().decode('utf-8', 'replace')[:300]}")
    except OSError as e:
        raise JobFailed(f"ComfyUI does not answer: {e}")
    looked = began
    while True:
        try:
            history = chung.get(f"{cfg.comfy_url}/history/{job_id}")
        except (OSError, ValueError):
            history = {}
            if not alive(state["comfy"]):
                raise JobFailed("ComfyUI died")
        if job_id in history:
            break
        if cfg.clock.time() - began >= limit(cfg, job):
            raise JobTimeout(f"not ready after {limit(cfg, job) // 60} min")
        if cfg.clock.time() - looked >= 15:
            looked = cfg.clock.time()
            if chung.engine_there(cfg):
                raise NightOver("engine-back")
        cfg.clock.sleep(cfg.poll)
    done = history[job_id]
    if done["status"]["status_str"] != "success":
        errors = [m[1] for m in done["status"]["messages"] if m[0] == "execution_error"]
        raise JobFailed("; ".join(f"{e['node_type']}: {e['exception_message']}" for e in errors) or done["status"]["status_str"])
    files = [f"{i['subfolder']}/{i['filename']}".lstrip("/") for out in done["outputs"].values() for v in out.values()
             if isinstance(v, list) for i in v if isinstance(i, dict) and "filename" in i]
    if not files:
        raise JobFailed("finished without a file")
    return files


def save_still(cfg, film_file, still):
    """The last frame of a finished clip, or the one the still names, as a start picture for later scenes."""
    import av
    frame = None
    with av.open(str(cfg.outputs / film_file)) as c:
        for i, frame in enumerate(c.decode(video=0)):
            if i == still.get("frame"):
                break
    if frame is None:
        raise ValueError("a clip without pictures")
    im = frame.to_image()
    if crop := still.get("crop"):
        im = im.crop([round(v * im.size[k % 2]) for k, v in enumerate(crop)])
    if size := still.get("size"):
        im = im.resize(tuple(size), 1)                           # 1: Lanczos
    im.save(cfg.inputs / still["name"])


def newest(cfg, state, night, jobs, seen):
    """The list as it is now, and its text. It is read again before every scene: a start picture made in the night wants an eye on it before
    takes begin from it, so scenes may be added, moved or dropped while the night runs. A list with a fault changes nothing."""
    path = cfg.jobs / f"{night}.json"
    try:
        text = path.read_bytes()
    except OSError:
        return jobs, seen
    if text == seen:
        return jobs, seen
    new, bad = read_jobs(path, cfg.inputs, cfg.outputs)
    if bad:
        log(cfg, night, "the changed list has faults, the last good one goes on:\n" + "\n".join(bad))
        return jobs, text
    if seen is not None:
        log(cfg, night, f"the list has changed: {len(new)} scenes")
    save_state(cfg, state, list=[j["name"] for j in new])
    return new, text


def film_all(cfg, state, night, jobs, last):
    failures, seen = 0, None
    tried = {r["name"] for r in chung.results(cfg, night) if r["result"] == "ok"}        # by an earlier start in the same night
    while True:
        jobs, seen = newest(cfg, state, night, jobs, seen)
        job = next((j for j in jobs if j["name"] not in tried), None)
        if job is None:
            break
        tried.add(job["name"])
        if chung.now(cfg) >= last:
            raise NightOver("deadline")
        if chung.engine_there(cfg):
            raise NightOver("engine-back")
        row = {k: job[k] for k in ("name", "film", "scene", "try", "kind")} | {"began": stamp(cfg)}
        began = cfg.clock.time()
        gone = ["no start picture: " + f for f in job["needs"] if not (cfg.inputs / f).is_file()]
        if job.get("copy") and not job["copy"][0].is_file():
            gone.append(f"no clip: {job['copy'][0].name}")
        if gone:                                                 # not a failure: nothing was tried
            row |= {"result": "skipped", "why": ", ".join(gone), "seconds": 0}
            with open(cfg.logs / night / "results.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            log(cfg, night, f"{job['name']}: skipped, {row['why']}")
            chung.summarize(cfg, state, night)
            continue
        if job["still"]:
            (cfg.inputs / job["still"]["name"]).unlink(missing_ok=True)       # one from an earlier night must not be taken for this one
        log(cfg, night, f"{job['name']}: begins")
        try:
            row |= {"result": "ok", "files": film(cfg, state, job)}
        except JobFailed as e:
            row |= {"result": e.result, "why": str(e)}
        row["seconds"] = round(cfg.clock.time() - began, 1)
        with open(cfg.logs / night / "results.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        log(cfg, night, f"{job['name']}: {row['result']}, {row['seconds']:.0f} s {row.get('why', '')}")
        chung.summarize(cfg, state, night)
        if row["result"] == "ok":
            failures = 0
            if job["still"]:
                try:
                    save_still(cfg, row["files"][0], job["still"])
                except Exception as e:                           # the clip is good; only the scenes after it are skipped
                    log(cfg, night, f"{job['still']['name']} was not made: {type(e).__name__}: {e}")
            with open(cfg.runs, "a", encoding="utf-8") as f:
                f.write(json.dumps(job["record"] | {"seconds": row["seconds"], "files": row["files"], "at": stamp(cfg)}, ensure_ascii=False) + "\n")
            continue
        failures += 1
        if failures == 3:
            raise NightOver("three-failures")
        left = cancel(cfg, state["job"]["id"])
        if not left or not alive(state["comfy"]) or not chung.comfy_answers(cfg):
            log(cfg, night, "the job does not let go, or ComfyUI is gone: ComfyUI starts again")
            if not chung.free_card(cfg, state, night) or not comfy_on(cfg, state, night):
                raise NightOver("comfy-dead")
    raise NightOver("done")


def run_night(cfg):
    """One night. Gives 0 when the engine answers at the end, 1 when not, 2 when nothing was begun, 3 when the engine answers but no scene
    was filmed."""
    with chung.lock(cfg, "runner") as mine:
        if not mine:
            print("Another runner is at work.")
            return 2
        if not (tonight := window(chung.now(cfg))):
            print("Not between 22:00 and 04:20: nothing done.")
            return 2
        night, first, last = tonight

        def refuse(why):
            log(cfg, night, f"nothing begun, the engine not touched: {why}")
            print(why)
            return 2

        if not allowed(cfg, night):
            return refuse(f"{cfg.approval.name} does not name {night}: this night is not allowed")
        jobs, bad = read_jobs(cfg.jobs / f"{night}.json", cfg.inputs, cfg.outputs)
        if bad:
            return refuse("the list has faults:\n" + "\n".join(bad))
        def filmed():
            return {r["name"] for r in chung.results(cfg, night) if r["result"] == "ok"}
        before = filmed()
        jobs = [j for j in jobs if j["name"] not in before]      # a second start in the same night goes on with the rest
        if not jobs:
            return refuse("every scene of the list is filmed")
        while chung.now(cfg) < first:
            cfg.clock.sleep(1)
        began, told = cfg.clock.time(), False
        while others := chung.strangers(cfg):                    # another project's model on the card: wait for it, never end it
            if not told:
                told = True
                log(cfg, night, f"{cfg.stranger_names} holds the card, process {others}: waiting up to {cfg.stranger_wait / 3600:.0f} h")
            if cfg.clock.time() - began >= cfg.stranger_wait or chung.now(cfg) >= last:
                return refuse("another program still holds the card; it is not ours to end")
            cfg.clock.sleep(30)
        if chung.comfy_there(cfg) or chung.comfy_answers(cfg):
            return refuse("a ComfyUI is already running; if an earlier night left it, kiem.py ends it")

        state, engine = {}, None
        save_state(cfg, state, night=night, phase="starting", runner=chung.identity(os.getpid()), began=stamp(cfg),
                   list=[j["name"] for j in jobs], comfy=None, starter=None, engine=None)          # written before the engine is stopped
        end, error = "stopped", None
        try:
            if cfg.engine_stop:
                code, _ = chung.call(cfg.engine_stop, 120)
                log(cfg, night, f"stop of the engine, exit {code}")
            if chung.engine_there(cfg):
                raise NightOver("engine-not-stopped")
            if not comfy_on(cfg, state, night):
                raise NightOver("comfy-dead")
            save_state(cfg, state, phase="filming")
            film_all(cfg, state, night, jobs, last)
        except NightOver as e:
            end = str(e)
        except KeyboardInterrupt:
            pass
        except Exception as e:                                   # whatever it is, the engine comes back first
            end, error = "error", f"{type(e).__name__}: {e}"
        finally:
            with chung.lock(cfg, "restore", cfg.lock_wait):
                save_state(cfg, state, phase="restoring", end=end, error=error, job=None)
                log(cfg, night, f"end: {end} {error or ''}")
                engine = chung.restore(cfg, state, night, "runner")
                save_state(cfg, state, phase="over")
                chung.summarize(cfg, state, night)
        return 1 if engine not in ("ok", "none") else 0 if filmed() - before else 3


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true", help="only read the list")
    p.add_argument("--night", help="with --check: YYYY-MM-DD, otherwise today")
    a = p.parse_args()
    cfg = chung.real()
    if a.check:
        night = a.night or datetime.now().date().isoformat()
        jobs, bad = read_jobs(cfg.jobs / f"{night}.json", cfg.inputs, cfg.outputs)
        print("\n".join(bad) or f"{night}: {len(jobs)} scenes, all in order")
        print("This night allowed in duyet.json: " + ("yes" if allowed(cfg, night) else "NO, the night will not begin"))
        return 1 if bad else 0
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)   # the PC stays awake while this runs
    return run_night(cfg)


if __name__ == "__main__":
    sys.exit(main())
