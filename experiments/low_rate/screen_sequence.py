"""Follow the locked physical count rule, with no selector input."""

import argparse
from contextlib import suppress

import psutil

from .design import HW, MD, OUT
from .screen_gate import audit


def follow(platform, workers, wait_pid=None):
    scene, level = (HW if platform == "highway" else MD), "base"
    if wait_pid is not None and psutil.pid_exists(wait_pid):
        # The screen may finish between the PID check and opening its process handle.
        with suppress(psutil.NoSuchProcess):
            process = psutil.Process(wait_pid)
            module = "highway_screen" if platform == "highway" else "md_screen"
            if f"experiments.low_rate.{module}" not in process.cmdline():
                raise ValueError("The supplied PID does not belong to the registered screen")
            process.wait()
    if platform == "highway":
        from .highway_screen import run
    else:
        from .md_screen import run
    while True:
        root = OUT / "screen" / scene / level
        if not (root / "trials.json.gz").exists():
            if (root / "registration.json").exists():
                raise RuntimeError(f"Review interrupted job before resuming {root}")
            print("Collecting", scene, level, flush=True)
            run(scene, level, workers)
        result = audit(scene, level)
        action = result["next_step"]
        print(scene, level, result["history_union"], result["core"], result["reasons"], action, flush=True)
        if not isinstance(action, list) or result.get("ippo_swap") == "review":
            break
        scene, level = action


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("platform", choices=("highway", "metadrive"))
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--wait-pid", type=int)
    follow(**vars(parser.parse_args()))
