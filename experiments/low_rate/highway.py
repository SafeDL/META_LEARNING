"""Native three-lane merge with continuous control and 20 Hz contact records."""

import time

from highway_env.envs.common.abstract import AbstractEnv
from experiments.collection.interactive.highway_scenes import (
    ENVIRONMENT_SEED, LANES, InteractiveCollisionWorld, load_highway_ads,
)
from experiments.rss import trajectory_margin
from experiments.schema import Scenario
from .design import HW, HW_ALT, HW_FIELDS, feasible


class MergeWorld(InteractiveCollisionWorld):
    def __init__(self, scene, row):
        if scene not in (HW, HW_ALT) or not feasible(scene, row):
            raise ValueError(row)
        self.scenario = Scenario("merge", scene, dict(zip(HW_FIELDS, row[1:], strict=True)),
                                 {"side": row[0]})
        self.environment_seed = ENVIRONMENT_SEED
        self.duration_s = 10.
        self.lane_centers = LANES
        AbstractEnv.__init__(self, config=None, render_mode=None)

    def _create_traffic(self):
        v, lead, closing, gap, delay, rear, gain = (self.scenario.parameters[k] for k in HW_FIELDS)
        y = 0. if self.scenario.categories["side"] == "left" else 8.
        alternate = self.scenario.kind == HW_ALT
        self.add("lead", 105.+lead, 4., v-closing)
        self.add("merge_competitor", 105.+gap, y, v if alternate else v-closing,
                 lane_change_time=delay, destination_y=4., duration=2.,
                 brake_time=delay+1. if alternate else float("inf"), deceleration=4. if alternate else 0.)
        self.add("overtake_rear", 95.-rear, 8.-y, v+gain)


def execute(scene, ads, row):
    start = time.perf_counter()
    policy = load_highway_ads(ads)
    world = MergeWorld(scene, row)
    try:
        world.reset(seed=ENVIRONMENT_SEED)
        while not world.terminal:
            world.advance(policy.act(world.visible_world()))
        trace = world.trace
        if len(trace) != 4*world.decisions+1 or any(
                f["time_s"] != i/20 for i, f in enumerate(trace)):
            raise ValueError("Highway clock drift")
        first = next((f["time_s"] for f in trace if f["collision"]), None)
        collision = bool(world.ego.crashed)
        if collision != (first is not None) or (collision and world.collision_partner not in list(world.actors)[1:]):
            raise ValueError("Native event and role mismatch")
        contacts = {name: getattr(actor, "_crash_partner", None)
                    for name, actor in world.actors.items() if actor.crashed}
        merged = any(abs(f["actors"][2]["y"]-4.) < 2 for f in trace)
        return dict(coordinate=row, ads=ads, collision=collision, first_collision_s=first,
                    partner=world.collision_partner, contacts=contacts,
                    background_contact=any(a != "ego" and b != "ego" for a,b in contacts.items()),
                    noncollision_offroad="road_departure" in world.violations and not collision,
                    steps=world.decisions, seconds=world.tick/20,
                    constant_closure=row[2]/row[3] <= 10., merged=merged,
                    rss=trajectory_margin(trace)["minimum_margin"],
                    wall_s=time.perf_counter()-start, trace=trace)
    finally:
        world.close()
