"""Serialization-only addendum for the reactive handoff on Windows workers."""
from pathlib import Path
import argparse

import numpy as np

from experiments.storage import freeze,sha256_file,read_json
from . import confirmation_screen as screen
from .highway_conflicts import DOUBLE,execute

ADDENDUM = screen.DEST/"reactive_storage.json"
BASE = screen.SCREEN/DOUBLE/"base"
LOG = screen.OUT/"confirm_hw_stderr.log"


def normalize(row):
    for frame in row["trace"]:
        state = frame["reactive"]
        if not isinstance(state,(bool,np.bool_)):
            raise TypeError("Unknown handoff state")
        frame["reactive"] = bool(state)
    return row


def serializable(kind,a,x):
    data = execute(kind,a,x)
    return normalize(data) if kind==DOUBLE else data


def initialize(hw):
    original_init(hw)
    if hw:
        screen.execute = serializable


def install():
    if not ADDENDUM.exists():
        if any((BASE/"native").glob("*/*.json.gz")) or (BASE/"gate.json").exists():
            raise ValueError("An interrupted native file exists")
    receipt = freeze(ADDENDUM,dict(code=sha256_file(Path(__file__)),parent=sha256_file(screen.DEST/"registration.json"),
        tier=sha256_file(BASE/"registration.json"),stderr=sha256_file(LOG),completed_receipts=0,
        error="JSON TypeError for numpy.bool_ after the first call to record. No individual results returned. "
              "The pool cancelled pending calls. Exact number of interrupted or unpersisted calls unknown.",
        resolution="Repeat the original registered tier on the original coordinates. Only convert the reactive "
                   "field of saved HW-S4 frames from NumPy bool to Python bool after the episode. "
                   "Preserve the original state transitions, RSS, participants, masks, order and selection. "
                   "Apply the same conversion to all subsequent HW-S4 tiers and splits."))
    if receipt!=read_json(ADDENDUM):
        raise ValueError("Changed serialization addendum")
    # collect dispatches this initializer inside each spawned worker.
    screen.init_worker = initialize
    return sha256_file(ADDENDUM)


original_init = screen.init_worker


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=16)
    args = parser.parse_args()
    screen.registration()
    install()
    screen.run("highway",args.workers)
