"""Small native bank fixtures for the trajectory quality audit."""

from dataclasses import replace

import pytest

from driving_envs.highway.collision_env import execute
from experiments.scenarios import DOMAINS, sample
from tests.fixtures.executions import Coast, execution_fingerprint


class NativeBank:
    def __init__(self):
        self.candidates = sample("car_following", 8, "new", replicate=991)
        bounds = DOMAINS["car_following"].bounds
        self.candidates[0] = replace(
            self.candidates[0],
            parameters={
                "ego_speed_mps": bounds["ego_speed_mps"][1],
                "lead_speed_mps": bounds["lead_speed_mps"][0],
                "gap_m": bounds["gap_m"][0],
            },
        )
        self.executions = {
            s.scenario_id: execute(Coast(), s, duration_s=0.4) for s in self.candidates
        }
        self.manifest = {
            "sut_id": "executor_fixture",
            "environment_seed": 81001,
            "contract": {"episode_duration_s": 0.4},
            "attempted_calls": 8,
            "successful_calls": 8,
            "failed_or_interrupted_calls": 0,
        }
        self.domain = None
        self.touched = []

    def __call__(self, scene):
        self.touched.append(scene.scenario_id)
        return self.executions[scene.scenario_id]

    def read_paid(self, index):
        return self.executions[self.candidates[index].scenario_id]

    @property
    def snapshot_fingerprint(self):
        return execution_fingerprint(self.executions)


@pytest.fixture(scope="module")
def native_bank():
    return NativeBank()
