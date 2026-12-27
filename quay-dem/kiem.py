r"""The 04:40 check: whatever became of the night, the card is free and the engine answers.

    PY quay-dem\kiem.py

It ends only processes that the runner wrote down (number and time of birth) or that its start command just made, and it never stops or restarts the engine.
Windows runs a missed check as soon as the PC is back, at any hour: in the filming hours a runner at work is left alone.
Exit 0: the engine answered. Exit 1: it did not, the reason is in quay-dem\nhat-ky\NIGHT\tom-tat.md.
"""
import sys
from datetime import time as hour
from datetime import timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import chung
from chung import alive, kill, log, save_state


FIRST, LAST = hour(21, 55), hour(4, 30)                         # a runner at work between these two is healthy


def check(cfg):
    state, at = chung.load_state(cfg), chung.now(cfg)
    over = (at - timedelta(days=1, hours=LAST.hour, minutes=LAST.minute)).date().isoformat()      # the last evening that is over by now
    evening = max(over, state.get("night") or "")                # or the one that the runner began since
    if (at.time() >= FIRST or at.time() < LAST) and alive(state.get("runner")) and state.get("phase") in ("starting", "filming"):
        log(cfg, evening, "check: the runner is at work in its own hours, nothing touched")
        return 0
    filmed = bool(state.get("runner")) and state.get("night") == evening          # did the runner begin this night at all?
    runner, end, result = state.get("runner"), "killed", None
    log(cfg, evening, f"check: runner {'alive' if alive(runner) else 'not there'}, phase {state.get('phase') if filmed else 'none tonight'}")
    if alive(runner) and state.get("phase") in ("starting", "filming"):
        kill(runner)
        end = "check"
    for wait in (cfg.lock_wait, 30):                             # a runner that is bringing the engine back right now may finish
        with chung.lock(cfg, "restore", wait) as mine:
            if mine:
                state = chung.load_state(cfg)
                if state.get("phase") in ("starting", "filming"):
                    state["end"] = end
                state.setdefault("night", evening)
                state["phase"] = "restoring"
                result = chung.restore(cfg, state, evening, "check")
                save_state(cfg, state, phase="over")
                break
        log(cfg, evening, "check: the runner's restore hangs, it is ended")
        kill(runner)
    if filmed:
        chung.summarize(cfg, state, evening)
    else:
        chung.write_summary(cfg, evening, f"# Đêm quay {evening}\n\n- **AI chính:** {chung.ENGINE.get(result, 'CHƯA KIỂM ĐƯỢC')}\n"
                    "- **Cảnh:** đêm này không quay. Nếu có đặt lịch, lý do nằm trong nhat-ky.log.\n")
    return 0 if result in ("ok", "none") else 1


if __name__ == "__main__":
    sys.exit(check(chung.real()))
