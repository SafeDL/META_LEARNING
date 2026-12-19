"""Execute the published ASAP-RL roundabout skill actor through native Bullet controls."""

import importlib.util
import math

import numpy as np
import torch
from torch.nn import functional as F

from .published import CACHE, checked_file

ASAP_COMMIT = "0a7b3b41d8bb09f7b670c9e4481970e485c32fec"
ASAP_REPO = "https://github.com/Letian-Wang/asaprl"
ASAP_WEIGHT = {
    "path": "weight_audit/ASAP-RL/iteration_70000.pth.tar",
    "sha256": "3ed6f3169d1863adba1a03667ba4e88106d336441510f75644f2aca6aba1c0f7",
    "archive_url": "https://drive.usercontent.google.com/download?export=download&confirm=t&id=10GXOnn4ti8Dd9T4tUC0Ty-aTZ8LrxkTK",
    "member": "saved_model/ASPA_PretrainActor_PretrainCritic_fixed10_RV27_lat5_roundabout_seed1/ckpt/iteration_70000.pth.tar",
}


class PhysicalSkillPolicy:
    def __init__(self):
        model = torch.load(checked_file(ASAP_WEIGHT), map_location="cpu", weights_only=True)[
            "model"
        ]
        self.weights = {
            k.removeprefix("actor."): v for k, v in model.items() if k.startswith("actor.")
        }
        source = CACHE / "asaprl/asaprl/policy/planning_model.py"
        spec = importlib.util.spec_from_file_location("asap_planning", source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.plan = module.motion_skill_model
        self.index = 10
        self.skills = 0

    @torch.inference_mode()
    def skill_parameters(self, image):
        if image.shape != (200, 200, 5):
            raise ValueError(f"Unexpected skill observation {image.shape}")
        x = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).float()[None]
        # In the published ConvQAC the actor encoder uses activation=None.
        for layer in ("0.main.0", "0.main.1", "0.main.2"):
            x = F.conv2d(
                x, self.weights[layer + ".weight"], self.weights[layer + ".bias"], stride=2
            )
        x = x.flatten(1)
        for layer in ("0.mid", "2.main.0"):
            x = F.relu(F.linear(x, self.weights[layer + ".weight"], self.weights[layer + ".bias"]))
        return F.linear(x, self.weights["2.mu.weight"], self.weights["2.mu.bias"]).tanh()[0].numpy()

    def act(self, image, ego):
        if self.index == 10:
            lateral, yaw, speed = self.skill_parameters(image)
            trajectory, *_ = self.plan(
                float(lateral) * 5, float(yaw) * 30, ego.speed, 0, (float(speed) + 1) * 5, 10
            )
            # The author's 0.2.4 world uses the opposite lateral axis to 0.4.3.
            c, s = math.cos(ego.heading_theta), math.sin(ego.heading_theta)
            self.points = trajectory[:, :2] @ np.array([[c, s], [s, -c]]) + ego.position
            self.speeds = trajectory[:, 2]
            self.index = 0
            self.skills += 1
        # Pure pursuit follows only the actor's current skill; it never consults the road.
        goal = self.points[min(self.index + 4, 10)] - ego.position
        lateral = -math.sin(ego.heading_theta) * goal[0] + math.cos(ego.heading_theta) * goal[1]
        wheelbase = ego.FRONT_WHEELBASE + ego.REAR_WHEELBASE
        angle = math.atan2(2 * wheelbase * lateral, max(float(goal @ goal), 0.25))
        throttle = (self.speeds[self.index + 1] - ego.speed) / 2
        self.index += 1
        return np.clip([angle / math.radians(ego.max_steering), throttle], -1, 1)
