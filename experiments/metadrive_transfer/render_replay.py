"""Export the PPO and BC traffic-free roundabout demonstrations."""

import argparse
import json

from PIL import Image, ImageDraw, ImageFont

from experiments.metadrive_transfer.gate_zero import REPORT, SEED, episode, independent_run

NAMES = {"md_ppo_expert": "MetaDrive PPO", "ts2c_bc_teacher": "TS2C BC teacher"}
MODULE = "experiments.metadrive_transfer.render_replay"
OUTPUT = REPORT.parents[3] / "figures/metadrive_transfer/qualification"


def render_replay(profile):
    records = json.loads(REPORT.with_name("retained_full_route_replays.json").read_text())
    references = [run["O"] for run in records["policies"][profile]["runs"]]
    frames = []
    size = 640
    font = ImageFont.load_default(size=18)

    def capture(env, step, info):
        network = env.current_map.road_network
        xmin, xmax, ymin, ymax = network.get_bounding_box()
        pixels = env.render(
            mode="topdown",
            window=False,
            film_size=(size, size),
            screen_size=(size, size),
            camera_position=network.get_center_point(),
            scaling=(size - 52) / max(xmax - xmin, ymax - ymin),
            semantic_map=True,
            num_stack=6,
        )
        frame = Image.new("RGB", (size, size + 38), "white")
        frame.paste(Image.fromarray(pixels), (0, 0))
        label = f"{NAMES[profile]}  |  Roundabout  |  Seed {SEED}"
        status = "  |  Arrived" if info.get("arrive_dest") else ""
        draw = ImageDraw.Draw(frame)
        draw.text((12, size + 9), label, fill="#202a33", font=font)
        draw.text((size - 12, size + 9), f"{step / 10:.1f} s{status}", fill="#202a33", font=font, anchor="rt")
        frames.append(frame.convert("P", palette=Image.Palette.ADAPTIVE, colors=128))

    replay = episode(profile, map_spec="O", horizon=records["horizon"], on_frame=capture)
    if not all(replay == reference for reference in references):
        raise ValueError(f"Rendered trajectory disagrees with the archived roundabout run for {profile}")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / f"roundabout_{profile}.gif"
    temp = path.with_suffix(".tmp")
    frames[0].save(
        temp, format="GIF", save_all=True, append_images=frames[1:], duration=100, loop=0,
    )
    with Image.open(temp) as gif:
        if gif.n_frames != replay["steps"] + 1:
            raise ValueError(f"Encoded GIF frame count differs from replay for {profile}")
    temp.replace(path)
    return {"file": str(path), "frames": len(frames), **replay}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", choices=NAMES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.episode:
        print(json.dumps(render_replay(args.episode)))
    else:
        for profile in NAMES:
            print(independent_run(profile, MODULE))
