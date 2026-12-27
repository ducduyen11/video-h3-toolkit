"""Waits until ComfyUI's queue is empty."""
import json
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h3config                                                         # noqa: E402

while True:
    q = json.load(urllib.request.urlopen(h3config.URL + "/queue", timeout=30))
    if not q["queue_running"] and not q["queue_pending"]:
        break
    time.sleep(1)
