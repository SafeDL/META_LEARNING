"""Rebuild the same two-stage historical model with only native collision labels."""

import argparse
import hashlib
import math
from dataclasses import replace

import numpy as np
import torch

from experiments.metadrive_transfer.evaluate import histories
from experiments.metadrive_transfer.physical import DESIGN
from experiments.metadrive_transfer.qualification import ROOT
from experiments.metadrive_transfer.scene_design import validate_design
from experiments.metadrive_transfer.scenes import MAPS
from experiments.parallel import prepare_processes
from experiments.storage import read_json
from testing_methods.history_transfer.shared_private import SharedPrivateKernel
from testing_methods.history_transfer.training import DEFAULT, train

CONFIG = replace(DEFAULT, historical_rss=False)


class CollisionOnlyKernel(SharedPrivateKernel):
    source_path = "experiments/metadrive_transfer/collision_only.py"

    def __init__(self, dimension, *, deep=True):
        super().__init__(dimension, deep=deep)
        with torch.no_grad():
            self.raw_correlation.zero_()

    @property
    def shared_loading(self):
        # Keep the registered six-scalar optimizer interface and make its
        # coupling scalar identically zero in both training and adaptation.
        return self.raw_correlation * 0.0


def collision_histories(archives):
    return [
        replace(archive, safety=np.full_like(archive.safety, math.inf),
                rss_margin=np.zeros_like(archive.continuous_margin))
        for archive in archives
    ]


def model_directory(scene):
    return ROOT / "models/collision_only" / scene


def construct(scene):
    prepare_processes()
    design = read_json(DESIGN)
    validate_design(design)
    fingerprint = hashlib.sha256(DESIGN.read_bytes()).hexdigest()
    archives = collision_histories(histories(scene, design, fingerprint))
    train(archives, model_directory(scene), kernel_type=CollisionOnlyKernel, config=CONFIG)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=MAPS)
    construct(parser.parse_args().scene)
