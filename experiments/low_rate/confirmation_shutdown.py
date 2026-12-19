"""Registered Windows selector shutdown grace period, with unchanged query transport."""
import argparse
import multiprocessing as mp
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from experiments import query
from experiments.storage import freeze,sha256_file,read_json
from .confirmation_evaluation import run,BANKS

GRACE = 120
BASE = mp.get_context("spawn")


class GracefulProcess(BASE.Process):
    def join(self,timeout=None):
        # Query transport closes its pipe before joining. This only affects final cleanup.
        return super().join(timeout=GRACE if timeout==5 else timeout)


def context(name):
    if name!="spawn":
        raise ValueError("Only spawn is registered")
    return SimpleNamespace(Pipe=BASE.Pipe,Process=GracefulProcess)


def register():
    source = Path(query.__file__)
    digest = read_json(BANKS/"registration.json")["selector_sources"]["experiments/query.py"]
    if sha256_file(source)!=digest:
        raise ValueError("Changed query transport")
    return freeze(BANKS/"shutdown.json",dict(script=sha256_file(Path(__file__)),transport=digest,
        source=sha256_file(BANKS/"registration.json"),original_s=5,grace_s=GRACE,
        reason="Windows PermissionError at process.terminate after the evaluator closed the paid query pipe.",
        change="Allow a longer natural exit after the pipe is closed. Use spawn, identical selector inputs, "
               "budgets, feedback, limits and post-return audit. Do not suppress an exception. "
               "Reverify complete receipts and compute only missing ones. Elapsed selector time includes cleanup."))


def main(slot,group,workers):
    register()
    with patch.object(query,"mp",SimpleNamespace(get_context=context)):
        run(slot,group,workers)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("group",choices=("cpu","cuda","graph"))
    parser.add_argument("--slot",required=True)
    parser.add_argument("--workers",type=int,default=1)
    main(**vars(parser.parse_args()))
