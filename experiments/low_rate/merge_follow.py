"""Continue HW-S2 after the initial screen sequence. Only physical gates determine admission."""
import argparse
from pathlib import Path

import psutil

from experiments.storage import freeze, sha256_file

from . import merge_bank, merge_screen
from .merge_strata import SCREEN, preregister


def run(workers,wait_pid):
    preregister()
    freeze(SCREEN/"continuation.json",dict(code=sha256_file(Path(__file__)),
        collector=sha256_file(Path(merge_bank.__file__)),screen=sha256_file(SCREEN/"registration.json"),
        rule="If a registered screen passes, preserve all admitted actors. When both original candidates "
             "are exhausted, use the supplemental registration. A documented leader-merger background "
             "crash without ego contact invalidates the delayed-braking candidate. Other physical "
             "flags must be diagnosed separately before resumption."))
    if wait_pid is not None and psutil.pid_exists(wait_pid):
        p = psutil.Process(wait_pid)
        if "experiments.low_rate.screen_sequence" not in p.cmdline() or "highway" not in p.cmdline():
            raise RuntimeError("Not the registered HighwayEnv screening process")
        p.wait()
    accepted,_ = merge_bank.original()
    if accepted is None:
        merge_screen.run(workers,False)
    merge_bank.run(workers)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=16)
    parser.add_argument("--wait-pid",type=int)
    run(**vars(parser.parse_args()))
