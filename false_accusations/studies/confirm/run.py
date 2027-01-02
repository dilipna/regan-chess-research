"""Run the collection stages in order. Every stage resumes where it stopped, so rerunning this is always safe."""
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
STAGES = [["s1_frame.py"], ["s2_fetch.py"], ["s3_maia.py"], ["s4_stockfish.py"], ["s4_stockfish.py", "--check"]]

ATTEMPTS = 6  # a stage that dies is restarted; it picks up from what it had saved


def only_one_run():
    """Two runs at once would write the same files. The lock is released by the system when this process ends."""
    data = Path(os.environ.get("LIMITS_DATA") or Path.home() / "chess-limits-data")
    data.mkdir(parents=True, exist_ok=True)
    fh = open(data / "run.lock", "a")
    try:
        if sys.platform == "win32":
            import msvcrt
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        sys.exit("the collection is already running; nothing to do")
    return fh


lock = only_one_run()

for stage in STAGES:
    for attempt in range(1, ATTEMPTS + 1):
        print(f"=== {' '.join(stage)}  {time.strftime('%H:%M:%S')}", flush=True)
        code = subprocess.run([sys.executable, "-u", str(HERE / stage[0]), *stage[1:]], cwd=HERE).returncode
        if not code:
            break
        if attempt == ATTEMPTS:
            sys.exit(f"{stage[0]} failed {ATTEMPTS} times; last exit code {code}")
        print(f"{stage[0]} exited with code {code}; restarting in {attempt} min", flush=True)
        time.sleep(60 * attempt)
print(f"=== all stages finished {time.strftime('%H:%M:%S')}", flush=True)
