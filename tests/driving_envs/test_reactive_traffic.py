import numpy as np

from controllers.highway.control import Control
from driving_envs.highway.collision_env import CollisionWorld
from driving_envs.highway.reactive_traffic import ReactiveCollisionWorld
from experiments.schema import Scenario


def cut_in():
    return Scenario("reactive-unit", "cut_in_onset",
                    {"ego_speed_mps": 25, "closing_speed_mps": 3, "gap_m": 43,
                     "lateral_duration_s": 1}, {"side": "left"})


def test_disabled_reactive_world_preserves_registered_native_trace():
    original = CollisionWorld(cut_in())
    opt_in = ReactiveCollisionWorld(cut_in())
    try:
        for _ in range(10):
            original.advance(Control(0.0, 0.0))
            opt_in.advance(Control(0.0, 0.0))
        assert opt_in.trace == original.trace
    finally:
        original.close()
        opt_in.close()


def test_opt_in_guards_follow_and_cut_in_reacts_after_physical_completion():
    world = ReactiveCollisionWorld(cut_in(), reactive_traffic=True)
    try:
        actors = world.actors
        assert actors["guard_front"].reactive and actors["guard_rear"].reactive
        assert not actors["cut_in"].reactive
        states = world.states()
        assert all(not a.polygon().intersects(b.polygon())
                   for i, a in enumerate(states) for b in states[i + 1:])
        world.advance(Control(0.0, 0.0))
        assert actors["guard_rear"].longitudinal_acceleration < 0
        assert not actors["cut_in"].reactive
        for _ in range(15):
            world.advance(Control(0.0, 0.0))
        assert actors["cut_in"].reactive
        assert not any(frame["native_background_collisions"] for frame in world.trace)
        np.testing.assert_allclose(np.diff([row["time_s"] for row in world.trace]), 0.05)
    finally:
        world.close()
