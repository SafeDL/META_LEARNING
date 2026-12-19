"""Native reaction rules for the Stage 3A HighwayEnv cohort."""

import gymnasium as gym

from .reactive_traffic import ReactiveCollisionWorld


ENV_ID = "response-highway-reactive-study-v0"
SCENES = ("cut_in_onset", "cut_out_rear_gap")


class ReactiveStudyWorld(ReactiveCollisionWorld):
    """Use the scripted initial geometry and enable native longitudinal reactions."""

    def __init__(self, scenario, *, reactive_traffic=True, **kwargs):
        if scenario.kind not in SCENES:
            raise ValueError(f"Unsupported reactive study scenario: {scenario.kind}")
        super().__init__(scenario, reactive_traffic=reactive_traffic, settle_time_s=0.0, guard_gap_scale=1.0,
                         **kwargs)

    def add(self, role, x, y, speed, **schedule):
        if self.reactive_traffic and self.scenario.kind == "cut_out_rear_gap" and role == "guard_rear":
            schedule["reactive"] = True
        super().add(role, x, y, speed, **schedule)

    def _record(self):
        super()._record()
        if not self.reactive_traffic:
            # Keep the native collision instrumentation in the scripted control arm.
            pairs = set()
            for role, actor in self.actors.items():
                partner = getattr(actor, "_crash_partner", None)
                if role != "ego" and partner not in (None, "ego") and actor.crashed:
                    pairs.add(tuple(sorted((role, partner))))
            self.trace[-1]["native_background_collisions"] = sorted(pairs)


if ENV_ID not in gym.envs.registry:
    gym.register(ENV_ID, entry_point="simulator.highway.reactive_study:ReactiveStudyWorld")
