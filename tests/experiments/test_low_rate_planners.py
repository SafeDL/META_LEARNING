
import numpy as np
import pytest

from controllers.highway.low_rate_planners import PLANNERS, create
from driving_envs.highway.observation import VehicleState, VisibleWorld
from experiments.low_rate.evidence import gp_bridge
from experiments.low_rate.stratified_ramp import LEVELS, MD, QUOTAS, SCENES, native_key, sample


@pytest.mark.parametrize("name",PLANNERS)
def test_controller_replay_and_order(name):
    ego = VehicleState("ego",100.,4.,25.,0.)
    a = VehicleState("a",129.,4.,14.,0.)
    b = VehicleState("b",95.,0.,38.,0.)
    trials = [VisibleWorld(0.,ego,cars,(0.,4.)) for cars in [(a,b),(b,a)]]
    commands = [create(name).act(world) for world in trials]
    assert commands[0] == commands[1]
    assert -8. <= commands[0].acceleration <= 0
    assert commands[0].steering == 0.


def test_stratified_design():
    blocked = set()
    for j,s in enumerate(SCENES):
        for i,level in enumerate(LEVELS):
            sample_set = sample(s,level,200,74100+100*j+i,blocked)
            np.testing.assert_array_equal(np.bincount(sample_set["strata"])[:2],QUOTAS[s][i])
            assert all(native_key(MD,row) in blocked for row in sample_set["coordinates"])
    assert len(blocked)==2000


def test_gp_recorder_digest():
    assert len(set(gp_bridge().values()))==4
