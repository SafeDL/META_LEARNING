"""DI-drive's published BEV DQN and its macro-action lane/speed commands."""

from functools import lru_cache

import numpy as np

from .published import checked_file

WEIGHT = {
    "path": "weight_audit/di_drive/macro_iter_40k.pth.tar",
    "sha256": "865f9cd7eacfc5371aa183768bc4d10b5914c50f2e3867320142a801cfe7f6ef",
    "url": "https://huggingface.co/OpenDILabCommunity/DI-drive/resolve/main/macro_iter_40k.pth.tar",
}
SOURCE = {
    "url": "https://github.com/opendilab/DI-drive",
    "commit": "660343c2bd4a9ad4f2165e4d4120bcc1be170367",
}
DI_ENGINE_SOURCE = {
    "url": "https://github.com/opendilab/DI-engine",
    "commit": "efbb35ddaf184d1009291e6842fbbae09f193492",
}
MACRO_TICKS = 6  # 30 Bullet steps at 5 steps per controller tick


@lru_cache(maxsize=1)
def weights():
    import torch

    checkpoint = torch.load(checked_file(WEIGHT), map_location="cpu", weights_only=True)
    return checkpoint["model"]


def q_values(bev):
    import torch
    from torch.nn.functional import conv2d, linear

    state = weights()

    def layer(fn, x, name, **options):
        return fn(x, state[f"{name}.weight"], state[f"{name}.bias"], **options)

    with torch.inference_mode():
        x = torch.from_numpy(bev.transpose(2, 0, 1).copy())[None]
        for i, stride in zip((0, 2, 4), (4, 2, 1)):
            x = layer(conv2d, x, f"encoder.main.{i}", stride=stride).relu()
        # DI-engine v0.3.1 ConvEncoder returns the linear projection directly.
        x = layer(linear, x.flatten(1), "encoder.mid")
        advantage = layer(linear, layer(linear, x, "head.A.0.0").relu(), "head.A.1.0")
        value = layer(linear, layer(linear, x, "head.V.0.0").relu(), "head.V.1.0")
        return (advantage - advantage.mean(dim=-1, keepdim=True) + value)[0].numpy()


class MacroDQN:
    def __init__(self, env):
        from metadrive.component.vehicle.PID_controller import PIDController
        from metadrive.obs.top_down_obs_multi_channel import TopDownMultiChannel

        self.ego = env.agent
        self.bev = TopDownMultiChannel(
            self.ego.config, False, True, frame_stack=3, post_stack=10,
            frame_skip=1, resolution=(200, 200), max_distance=50,
        )
        self.bev.reset(env, self.ego)
        self.target_lane = self.ego.lane
        self.target_speed = 65.0
        self.heading = PIDController(1.7, 0.01, 3.5)
        self.lateral = PIDController(0.2, 0.002, 0.3)
        self.commands = []

    def act(self, tick):
        from driving_envs.metadrive.scenario.route_geometry import wrap_to_pi

        ego = self.ego
        lanes = ego.navigation.current_ref_lanes
        if self.target_lane not in lanes:
            current_id = min(self.target_lane.index[-1], len(lanes) - 1)
            self.target_lane = lanes[current_id]
        if tick % MACRO_TICKS == 0:
            image = self.bev.observe(ego)
            command = int(np.argmax(q_values(image)))
            self.commands.append(command)
            current_id = min(ego.lane.index[-1], len(lanes) - 1)
            if command in (0, 2):
                target_id = current_id + (1 if command == 2 else -1)
                if 0 <= target_id < len(lanes):
                    self.target_lane = lanes[target_id]
            elif command == 1:
                self.target_lane = lanes[current_id]
                self.target_speed = 65.0
            else:
                self.target_speed += 10.0 if command == 3 else -10.0
        lane = self.target_lane
        s, lateral = lane.local_coordinates(ego.position)
        error = wrap_to_pi(lane.heading_theta_at(s + 1.0) - ego.heading_theta)
        # MetaDrive 0.4.3's heading convention reverses the legacy PID input.
        steering = self.heading.get_result(-error) * 1.5 + self.lateral.get_result(-lateral)
        speed = ego.speed_km_h / max(abs(self.target_speed), 0.001)
        return np.clip([steering, 1.0 - speed ** 10], -1, 1)
