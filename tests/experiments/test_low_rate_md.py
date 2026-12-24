import importlib.util

import numpy as np
import pytest

from driving_envs.metadrive.scenario.route_geometry import RoutePolyline
from experiments.collection.metadrive.audit_feedback import recompute
from experiments.low_rate.metadrive import (
    ADAPTED,
    COPO,
    ROLES,
    NeighborsMPC,
    actor_path,
    adapted,
    classify,
    role_margins,
)


def test_contacts():
    a, b = ROLES
    assert classify([(a,b)]) == ([], [tuple(sorted(ROLES))])
    assert classify([("ego",a),(b,"ego"),(a,"ego")]) == (sorted(ROLES), [])
    with pytest.raises(ValueError):
        classify([("ego","unknown")])


def test_dual_projection():
    route = RoutePolyline((), np.array([[0.,0.],[50.,0.],[50.,50.]]), np.array([0.,50.,100.]), ())
    ego = [50.,10.,0.,7.,np.pi/2,4.5,1.8]
    a = [50.,24.,0.,-9.,-np.pi/2,4.5,1.8]
    b = [54.,12.,-6.,0.,np.pi,4.5,1.8]
    first, second = ROLES
    trace = [{"ego":ego,first:a,second:b}]
    margins = role_margins(trace,route)
    assert margins == role_margins([dict(reversed(list(trace[0].items())))],route)
    for role, car in zip(ROLES,(a,b)):
        assert abs(margins[role]-recompute([[ego,car]], route)) < 1e-12
    assert role_margins([{"ego":ego}],route) == dict.fromkeys(ROLES,10.)


def test_planner_slots():
    class Ego:
        config = {"lidar":{"distance":50}}
        max_speed_km_h = 108
        position = np.array([20.,0.])
        velocity = np.array([10.,0.])
        LENGTH, WIDTH = 4.5, 1.8

        @staticmethod
        def convert_to_world_coordinates(local, origin):
            return local+origin
    driver = object.__new__(NeighborsMPC)
    driver.route = RoutePolyline((),np.array([[0.,0.],[50.,0.]]),np.array([0.,50.]),())
    def read(*slots):
        return driver.visible_neighbor(Ego(),np.concatenate((np.zeros(19), *slots, np.ones(240))))
    a, b, blank = np.array([.6,.5,.5,.5]), np.array([.4,.53,.5,.5]), np.zeros(4)
    assert read(a,b) == read(b,a)
    assert read(a) == read(a,blank) == read(blank,a)
    assert read() == read(blank,blank) == ()


@pytest.mark.parametrize("name", ADAPTED)
def test_upstream_actions(name):
    path = COPO/"eval/get_policy_function.py"
    if not path.exists():
        pytest.skip("Local CoPO checkout required")
    spec = importlib.util.spec_from_file_location("reference",path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    policy = adapted(name)
    rng = np.random.default_rng(382)
    previous = np.array([.5,.5],dtype=np.float32)
    with np.load(actor_path(name)) as weights:
        for tick in range(16):
            obs = rng.random(259,dtype=np.float32)
            state = obs[:19].copy()
            state[5:7] = previous
            previous = obs[5:7].copy()
            state[[10,15]] = 1-state[[10,15]]
            rays = np.array([obs[19+(-round(k*240/72))%240] for k in range(72)])
            inputs = np.r_[state,np.minimum(1,rays*50/40)]
            expected = module._compute_actions_for_tf_policy(
                weights,inputs[None],deterministic=True,policy_name="default")[0]
            np.testing.assert_array_equal(policy(obs,tick),np.clip(expected,-1,1))
