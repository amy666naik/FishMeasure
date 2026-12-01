"""Run ``scripts/quick_run.sh`` in the background (for Colab) and watch its progress.

The run is started in its own process session, so a dropped browser connection or a restarted
Python kernel does not stop it. Calling ``start()`` again is safe: it never starts a second copy.

    import sys; sys.path.insert(0, "/content/FishMeasure/scripts")
    import background_run as bg
    bg.start()            # returns immediately
    bg.watch(minutes=15)  # prints progress every minute; run again until it says FINISHED

Also usable from a shell: ``python scripts/background_run.py start|status|watch``.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PID = ROOT / "quick_run.pid"
LOG = ROOT / "quick_run.log"
DONE = re.compile(r"^=== \S+ done ===\s*$", re.M)


def running() -> bool:
    """True while the background run is alive (a finished, unreaped child does not count)."""
    try:
        pid = int(PID.read_text().strip())
        stat = Path(f"/proc/{pid}/stat").read_text()
    except (OSError, ValueError):
        return False
    return stat.rsplit(")", 1)[1].split()[0] != "Z"


def _tail(n_bytes: int = 4000) -> str:
    if not LOG.exists():
        return ""
    with LOG.open("rb") as f:
        f.seek(max(0, LOG.stat().st_size - n_bytes))
        return f.read().decode(errors="ignore")


def finished() -> bool:
    return DONE.search(_tail()) is not None


def start(script: str = "scripts/quick_run.sh", force: bool = False) -> None:
    if running():
        print("Already running; use watch() to follow it.")
        return
    if finished() and not force:
        print("Already finished; print the results (or start(force=True) to run again).")
        return
    with LOG.open("a") as log:
        p = subprocess.Popen(["bash", script], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                             start_new_session=True, env=os.environ.copy())
    PID.write_text(str(p.pid))
    print(f"Started in the background (pid {p.pid}); log: {LOG}")


def status() -> str:
    step = ""
    if LOG.exists():
        out = subprocess.run(["grep", "-a", "^===", str(LOG)], capture_output=True, text=True).stdout.strip().splitlines()
        step = out[-1] if out else ""
    parts = [s.strip() for s in re.split(r"[\r\n]+", _tail(3000)) if s.strip()]
    last = parts[-1][-160:] if parts else ""
    state = "running" if running() else ("FINISHED" if finished() else "STOPPED")
    return f"{time.strftime('%H:%M:%S')} {state} | {step} | {last}"


def watch(minutes: float = 15, every: float = 60) -> None:
    end = time.time() + 60 * minutes
    while True:
        print(status(), flush=True)
        if not running():
            if not finished():
                print("The run stopped before the end. Last lines of the log:\n" + _tail(2500), flush=True)
            break
        if time.time() + every > end:
            print("Still running: run this cell again to keep watching.", flush=True)
            break
        time.sleep(every)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    {"start": start, "watch": watch}.get(cmd, lambda: print(status()))()
