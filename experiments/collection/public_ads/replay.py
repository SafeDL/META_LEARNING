"""Draw a native HighwayEnv qualification frame at the recorded physical time."""

import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from experiments.plotting.animation import body_vertices

COLORS = (
    "#FFFFFF",
    "#243746",
    "#E8EDF0",
    "#AFBCC4",
    "#2674B8",
    "#E28A27",
    "#647B8E",
    "#A3649D",
    "#CC4747",
    "#1C865B",
)
ACTORS = {
    "ego": (4, "E"),
    "lead": (5, "L"),
    "cut_in": (5, "C"),
    "intruder": (5, "I"),
    "guard_front": (6, "F"),
    "guard_rear": (7, "R"),
    "obstacle": (8, "O"),
}
PALETTE = [v for color in COLORS for v in bytes.fromhex(color[1:])] + [0] * (
    768 - 3 * len(COLORS)
)
FONT = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 15)
SMALL = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 12)
WIDTH, HEIGHT = 1120, 430


def road_bounds(scene):
    kind = scene["kind"]
    if kind == "car_following_braking_onset":
        return 2, 6
    if kind.startswith("cut_out") or (
        kind == "side_encroachment" and scene["categories"]["side"] == "left"
    ):
        return -2, 6
    return (2, 10) if kind == "side_encroachment" else (-2, 10)


def draw_frame(payload, sut_id, index, inspection, extent):
    frame = payload["trajectory"][index]
    states = {a["actor_id"]: a for a in frame["actors"]}
    origin = states["ego"]["x"]
    lower, upper = road_bounds(payload["scenario"])
    image = Image.new("P", (WIDTH, HEIGHT), 0)
    image.putpalette(PALETTE)
    draw = ImageDraw.Draw(image)
    status = (
        f"COLLISION: {frame['collision_partner']}"
        if frame["collision"]
        else "Before collision" if payload["feedback"]["collision"] else "Safe"
    )
    draw.text(
        (12, 9),
        f"{sut_id}   |   record {payload['scenario']['scenario_id'].rsplit(':', 1)[-1]}   |   t = {frame['time_s']:.2f} / {payload['trajectory'][-1]['time_s']:g} s   |   {status}",
        fill=8 if frame["collision"] else 1,
        font=FONT,
    )
    control = frame["control"]
    draw.text(
        (12, 34),
        f"ego speed {states['ego']['speed']:.2f} m/s   |   acceleration {control['acceleration']:+.2f} m/s2   |   steering {control['steering']:+.3f} rad   |   clearance {inspection['clearance_series_m'][index]:.3f} m",
        fill=1,
        font=SMALL,
    )

    def panel(left, right, top, bottom, *, overview):
        xscale = (WIDTH - 60) / (right - left)
        yscale = 5 if overview else xscale
        middle = (top + bottom) / 2

        def project(x, y):
            return 30 + (x - left) * xscale, middle + (y - (lower + upper) / 2) * yscale

        road_top, road_bottom = project(0, lower)[1], project(0, upper)[1]
        draw.rectangle((30, road_top, WIDTH - 30, road_bottom), fill=2)
        for y in range(lower, upper + 1, 4):
            py = project(0, y)[1]
            if y in (lower, upper):
                draw.line((30, py, WIDTH - 30, py), fill=1, width=2)
            else:
                for x in range(30, WIDTH - 30, 20):
                    draw.line((x, py, x + 10, py), fill=0, width=2)
        for dx in np.arange(math.ceil(left / 20) * 20, right, 20):
            px = project(dx, 0)[0]
            draw.line((px, road_bottom + 2, px, road_bottom + 6), fill=3)
            draw.text((px - 9, road_bottom + 8), f"{dx:.0f}", fill=1, font=SMALL)
        for name, actor in states.items():
            color, short = ACTORS[name]
            visible = name == "ego" or name in frame["visible_ids"]
            dx = actor["x"] - origin
            if left + actor["length"] / 2 <= dx <= right - actor["length"] / 2:
                points = [project(x, y) for x, y in body_vertices(actor, origin)]
                draw.polygon(
                    points, fill=color if visible else 0, outline=color, width=2
                )
                if overview:
                    label_y = road_top - 15 - list(states).index(name) % 2 * 14
                    draw.line(
                        (
                            project(dx, actor["y"])[0],
                            label_y + 13,
                            *project(dx, actor["y"]),
                        ),
                        fill=color,
                    )
                else:
                    label_y = (
                        project(dx, actor["y"])[1] - actor["width"] * yscale / 2 - 16
                    )
                draw.text(
                    (project(dx, actor["y"])[0] - 4, label_y),
                    short + ("*" if not visible else ""),
                    fill=color,
                    font=SMALL,
                )
                if not overview:
                    front = project(
                        dx + math.cos(actor["heading"]) * actor["length"] * 0.38,
                        actor["y"]
                        + math.sin(actor["heading"]) * actor["length"] * 0.38,
                    )
                    draw.ellipse(
                        (front[0] - 2, front[1] - 2, front[0] + 2, front[1] + 2), fill=0
                    )
            elif not overview:
                x = 32 if dx < left else WIDTH - 195
                y = 73 + list(states).index(name) * 15
                draw.text(
                    (x, y),
                    f"{'<' if dx < left else '>'} {short}{'' if visible else '*'} {dx:+.1f} m",
                    fill=color,
                    font=SMALL,
                )
        draw.text((WIDTH - 100, road_bottom + 8), "travel  --->", fill=1, font=SMALL)

    panel(-30, 90, 68, 224, overview=False)
    draw.text(
        (12, 237),
        "All actors, relative x (m); overview has a separate longitudinal scale",
        fill=1,
        font=SMALL,
    )
    panel(*extent, 278, 342, overview=True)
    legend = "   ".join(
        f"{short}={name.replace('_', ' ')}"
        for name, (_, short) in ACTORS.items()
        if name in states
    )
    draw.text((12, 383), legend, fill=1, font=SMALL)
    draw.text(
        (12, 405),
        "* not visible to ADS; outlined actor is still physically present.  Main view uses equal x/y scale.  Every saved 0.05 s frame is retained.",
        fill=1,
        font=SMALL,
    )
    if frame["collision"]:
        draw.rectangle((1, 1, WIDTH - 2, HEIGHT - 2), outline=8, width=3)
    return image
