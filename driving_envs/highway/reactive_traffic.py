"""Opt-in native HighwayEnv traffic response for the cut-in sensitivity cohort."""

from time import perf_counter

import gymnasium as gym

from experiments.query import PaidExecution
from experiments.schema import QueryFeedback, SafetyMeasurements

from .collision_env import CollisionWorld, ScheduledVehicle

ENV_ID = "response-highway-reactive-v0"


class ReactiveCutInVehicle(ScheduledVehicle):
    def __init__(self, *args, settle_time_s, **kwargs):
        super().__init__(*args, **kwargs)
        self.settle_time_s = settle_time_s
        self.merge_complete = False

    def act(self, action=None):
        self.merge_complete |= (
            self.elapsed >= self.event_time + self.duration + self.settle_time_s
            and abs(self.position[1] - self.destination_y) < 0.2
            and abs(self.heading) < 0.05
        )
        self.reactive = self.merge_complete
        super().act(action)


class ReactiveCollisionWorld(CollisionWorld):
    """The regular native world with optional IDM for three cut-in background actors."""

    def __init__(self, *args, reactive_traffic: bool = False, settle_time_s=0.0,
                 guard_gap_scale=1.0, **kwargs):
        if settle_time_s < 0 or guard_gap_scale < 1:
            raise ValueError("The reaction delay and original guard clearance must be nonnegative")
        self.reactive_traffic = reactive_traffic
        self.settle_time_s = settle_time_s
        self.guard_gap_scale = guard_gap_scale
        super().__init__(*args, **kwargs)

    def add(self, role, x, y, speed, **schedule):
        if not self.reactive_traffic or self.scenario.kind != "cut_in_onset":
            super().add(role, x, y, speed, **schedule)
            return
        if role in ("guard_front", "guard_rear"):
            guard_center = 100
            super().add(role, guard_center + self.guard_gap_scale * (x - guard_center),
                        y, speed, **schedule, reactive=True)
        elif role == "cut_in":
            actor = ReactiveCutInVehicle(self.road, x, y, speed, **schedule,
                                         settle_time_s=self.settle_time_s)
            actor.actor_id = role
            self.actors[role] = actor
        else:
            super().add(role, x, y, speed, **schedule)

    def _record(self):
        super()._record()
        if self.reactive_traffic:
            pairs = set()
            for role, actor in self.actors.items():
                partner = getattr(actor, "_crash_partner", None)
                if role != "ego" and partner not in (None, "ego") and actor.crashed:
                    pairs.add(tuple(sorted((role, partner))))
            self.trace[-1]["native_background_collisions"] = sorted(pairs)


if ENV_ID not in gym.envs.registry:
    gym.register(ENV_ID, entry_point="driving_envs.highway.reactive_traffic:ReactiveCollisionWorld")


def execute(policy, scenario, *, environment_seed, duration_s, settle_time_s, guard_gap_scale):
    started = perf_counter()
    env = gym.make(ENV_ID, scenario=scenario, duration_s=duration_s, environment_seed=environment_seed,
                   reactive_traffic=True, settle_time_s=settle_time_s, guard_gap_scale=guard_gap_scale)
    world = env.unwrapped
    try:
        env.reset(seed=environment_seed)
        while not world.terminal:
            world.advance(policy.act(world.visible_world()))
        feedback = QueryFeedback(
            scenario.scenario_id, bool(world.ego.crashed),
            SafetyMeasurements(world.min_clearance, world.min_ttc, tuple(sorted(world.violations))),
            perf_counter() - started,
        )
        return PaidExecution(feedback, world.trace)
    finally:
        env.close()
