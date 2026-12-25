"""Read local progress or supervise the remaining isolated replays through final verification."""
import argparse
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import psutil

from experiments.storage import read_json, sha256_file

from .evaluate import frozen
from .evidence_controls import TABLES
from .evidence_replay import CONTROLS, COUNTS, DEFAULT_WORKERS, REFERENCES, ROOT, receipt_entry
from .folds import OUT

MODULE = "experiments.manifold_transfer.evidence_replay"
LOGS = ROOT / "logs"
PARALLEL = {"pooled": 1, "discovery": 8, "regression_b": 6, "regression_a": 4}
SERIAL = ("serial_a", "serial_b")


def running(*, exclusive=False):
    active = {}
    for proc in psutil.process_iter(["name"]):
        if not (proc.info["name"] or "").lower().startswith("python"):
            continue
        try:
            args = proc.cmdline()
            if (exclusive and proc.pid != os.getpid() and "--run" in args
                    and "experiments.manifold_transfer.evidence_queue" in args and Path(proc.cwd()) == Path.cwd()):
                raise RuntimeError(f"Replay supervisor already active, pid={proc.pid}")
            if MODULE not in args or Path(proc.cwd()) != Path.cwd():
                continue
            phase = args[args.index(MODULE) + 1]
            if phase in COUNTS:
                if phase in active:
                    raise RuntimeError(f"Multiple processes for {phase}")
                active[phase] = proc
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return active


def index(phase):
    return ROOT / (phase + ".json.gz")


def validate(phase):
    data = read_json(index(phase))
    assert data["phase"] == phase and data["new_physical_calls"] == 0
    assert data["calibration"] == frozen()[0] and data["timing"] == "independent replay only"
    refs = {**REFERENCES, **CONTROLS} if phase in TABLES else REFERENCES
    assert refs == data["references"]
    for name, digest in refs.items():
        assert sha256_file(OUT / name) == digest, name
    receipts = data["receipts"]
    assert len(receipts) == COUNTS[phase]
    for name, spec in receipts.items():
        path = Path(name)
        assert path.resolve().is_relative_to(OUT.resolve())
        assert receipt_entry(path) == spec, path
    return receipts


def progress(phase):
    log = max(LOGS.glob(phase + "-*.log"), default=None)
    if not log:
        return 0, 0
    text = log.read_text(encoding="utf8", errors="replace")
    numbers = re.findall(rf"Verified {re.escape(phase)} (\d+) /", text)
    return max(map(int, numbers), default=0), text.count("FAILED ")


def status():
    active = running()
    for phase, count in COUNTS.items():
        checked, failed = progress(phase)
        if phase in active:
            state = f"running pid={active[phase].pid}"
        elif index(phase).exists():
            state = "indexed"
            checked = len(read_json(index(phase))["receipts"])
        else:
            state = "incomplete" if checked or failed else "pending"
        print(phase, state, f"{checked}/{count}", "failed", failed)


def launch(phase, workers):
    tag = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    cmd = [sys.executable, "-B", "-u", "-m", MODULE, phase, "--workers", str(workers)]
    print("Starting", phase, tag, flush=True)
    with (LOGS / f"{phase}-{tag}.log").open("xb") as out, (LOGS / f"{phase}-{tag}.err").open("xb") as err:
        subprocess.run(cmd, check=True, stdout=out, stderr=err,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def ensure(phase, workers):
    try:
        proc = running().get(phase)
        if proc is not None:
            print(f"Following {phase} pid={proc.pid}", flush=True)
            proc.wait()
        if not index(phase).exists():
            launch(phase, workers)
        validate(phase)
        print("Validated", phase, flush=True)
        return True
    except Exception:
        from traceback import print_exc

        print_exc()
        print("Incomplete", phase, flush=True)
        return False


def supervise():
    running(exclusive=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(len(PARALLEL)) as pool:
        jobs = {phase: pool.submit(ensure, phase, n) for phase, n in PARALLEL.items()}
        # Keep one device queue. Use the CPU workers for the next study as a group.
        outcomes = [job.result() for phase, job in jobs.items() if phase != "pooled"]
        outcomes.extend(ensure(phase, DEFAULT_WORKERS) for phase in TABLES)
        outcomes.append(jobs["pooled"].result())
    # One selector at a time for the independently remeasured controlled runs.
    outcomes.extend(ensure(phase, 1) for phase in SERIAL)
    if not all(outcomes):
        raise SystemExit("Incomplete phases. Inspect replay logs before resuming.")


def audit():
    seen, total = set(), 0
    for phase in COUNTS:
        entries = validate(phase)
        assert seen.isdisjoint(entries)
        seen.update(entries)
        total += sum(v["queries"] for v in entries.values())
    print("Audited independent replays", len(seen), "paid queries", total, "new physical calls", 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--run", action="store_true", help="continue unfinished phases and audit")
    options.add_argument("--audit", action="store_true", help="require and verify all replay indexes")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Replay checks require assertions enabled")
    if args.run:
        supervise()
    if args.run or args.audit:
        audit()
    else:
        status()


if __name__ == "__main__":
    main()
